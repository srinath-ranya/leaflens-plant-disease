#!/usr/bin/env python3
"""Build the unified, deduplicated manifest from the public datasets in configs/datasets.yaml.

Steps: scan class folders -> map labels via configs/taxonomy.csv -> hash (MD5 + pHash) ->
group near-duplicates -> keep one per group (highest-priority source) -> stratified split ->
optional resized, EXIF-free image cache.

Usage (Kaggle notebook):
    python scripts/build_dataset.py --out data/ --crops tomato potato rice maize cotton --resize 256
    python scripts/build_dataset.py --out data/ --report          # mapping + counts only, no hashing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ROOT = Path(__file__).resolve().parents[1]


def norm(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def load_taxonomy(path: Path) -> dict[tuple[str, str], tuple[str, str]]:
    tax = pd.read_csv(path, comment="#", dtype=str).dropna()
    return {(r.source, norm(r.source_label)): (r.crop, r.disease) for r in tax.itertuples()}


def resolve_root(root: Path) -> Path:
    """Kaggle mounts a dataset either at /kaggle/input/<slug>/ or /kaggle/input/datasets/<owner>/<slug>/ (both seen
    on 4 Dec 2026, in the same job). Accept a root written in either form and return the one that exists."""
    if root.exists() or not root.as_posix().startswith("/kaggle/input/"):
        return root
    parts = root.as_posix().split("/")[3:]                     # after /kaggle/input/
    slug, rest = (parts[2], parts[3:]) if parts[0] == "datasets" and len(parts) > 2 else (parts[0], parts[1:])
    bases = [Path("/kaggle/input", slug), *Path("/kaggle/input/datasets").glob(f"*/{slug}")]
    for base in bases:
        cand = base.joinpath(*rest)
        if cand.exists():
            print(f"  [path] {root} -> {cand}")
            return cand
    return root


def scan_source(sid: str, cfg: dict) -> list[dict]:
    root = resolve_root(Path(cfg["root"]))
    if not root.exists():
        print(f"  [skip] {sid}: {root} not found")
        return []
    rows = []
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXT and p.is_file():
            depth = cfg.get("class_depth")
            cls = p.relative_to(root).parts[depth] if depth is not None else p.parent.name
            rows.append({"path": str(p), "relpath": f"{sid}/{p.relative_to(root).as_posix()}",  # same on every machine
                         "source": sid, "source_label": cls,
                         "domain": cfg["domain"], "licence": cfg.get("licence", "VERIFY"),
                         "priority": cfg.get("priority", 0)})
    print(f"  {sid}: {len(rows)} images")
    return rows


def map_labels(df: pd.DataFrame, tax: dict, raw: bool = False) -> pd.DataFrame:
    if raw:  # keep the dataset's own classes (e.g. the 15- or 38-class PlantVillage study)
        n = df.source_label.map(norm)
        df = df.assign(crop=n.str.split("_").str[0], disease=n, label=n)
        return df
    crops, diseases = [], []
    for s, l in zip(df.source, df.source_label):
        hit = tax.get((s, norm(l))) or tax.get(("*", norm(l)))
        crops.append(hit[0] if hit else None)
        diseases.append(hit[1] if hit else None)
    df = df.assign(crop=crops, disease=diseases)
    df["label"] = df.crop + "__" + df.disease
    return df


def hash_one(path: str) -> tuple[str, str]:
    import imagehash
    try:
        with open(path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        with Image.open(path) as im:
            ph = str(imagehash.phash(ImageOps.exif_transpose(im).convert("RGB")))
        return md5, ph
    except Exception as e:  # corrupt image
        print(f"  [bad image] {path}: {e}")
        return "", ""


def group_duplicates(phashes: list[str], md5s: list[str], max_dist: int) -> np.ndarray:
    """Union-find over images whose pHash differs by <= max_dist bits (or identical MD5).

    Pigeonhole banding: split the 64-bit hash into max_dist+1 bands; two hashes within max_dist bits
    must agree exactly on at least one band, so only same-band candidates are compared.
    """
    n = len(phashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    by_md5: dict[str, int] = {}
    for i, m in enumerate(md5s):
        if m:
            if m in by_md5:
                union(i, by_md5[m])
            else:
                by_md5[m] = i

    vals = np.array([int(h, 16) if h else 0 for h in phashes], dtype=np.uint64)
    valid = np.array([bool(h) for h in phashes])
    nb = max_dist + 1
    edges = np.linspace(0, 64, nb + 1).astype(int)
    for b in range(nb):
        lo, hi = edges[b], edges[b + 1]
        mask = np.uint64((1 << (hi - lo)) - 1)
        keys = (vals >> np.uint64(lo)) & mask
        buckets: dict[int, list[int]] = {}
        for i in np.nonzero(valid)[0]:
            buckets.setdefault(int(keys[i]), []).append(i)
        for idx in buckets.values():
            if len(idx) < 2:
                continue
            idx = np.array(idx)
            sub = vals[idx]
            for a in range(len(idx)):
                x = sub[a] ^ sub[a + 1:]
                d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
                for k in np.nonzero(d <= max_dist)[0]:
                    union(int(idx[a]), int(idx[a + 1 + k]))
    return np.array([find(i) for i in range(n)])


def split(df: pd.DataFrame, val: float, test: float, seed: int) -> pd.Series:
    """Deterministic, stable split: each duplicate group gets a pseudo-random number from (seed, its first file path),
    so the same image lands in the same split in every dedupe condition (as is / exact / near / group). That makes
    paired comparisons between conditions possible (compare_runs.py). Whole groups go to one split, so near-copies
    never straddle train/test. Stratification by label holds approximately (exactly in expectation)."""
    # Key = path relative to the dataset root (relpath), not the absolute path: absolute paths differ between this PC
    # and on Kaggle (/kaggle/input/...), which gave different splits. Not MD5: exact copies must split
    # independently in the "as is" condition.
    key = df.groupby("dup_group").relpath.transform("min")
    u = key.map(lambda k: int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()[:15], 16) / 16 ** 15)
    out = pd.Series("train", index=df.index)
    out[u < test] = "test"
    out[(u >= test) & (u < test + val)] = "val"
    return out


def resize_one(args):
    src, dst, size = args
    dst = Path(dst)
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((10_000, 10_000))
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        im.save(dst, "JPEG", quality=92)  # re-saved without EXIF (strips GPS etc.)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=ROOT / "configs/datasets.yaml", type=Path)
    ap.add_argument("--taxonomy", default=ROOT / "configs/taxonomy.csv", type=Path)
    ap.add_argument("--out", default=ROOT / "data", type=Path)
    ap.add_argument("--crops", nargs="*", default=["tomato", "potato", "rice", "maize", "cotton"])
    ap.add_argument("--dedupe", choices=["none", "exact", "near", "group"], default="near",
                    help="none = dataset as is, random split; exact = drop identical files (MD5); "
                         "near = drop near-duplicates (MD5 + pHash within --max-dist), keep one per group; "
                         "group = keep ALL images but put each near-duplicate group in a single split")
    ap.add_argument("--max-dist", type=int, default=6, help="pHash Hamming distance for near-duplicates")
    ap.add_argument("--only", nargs="*", help="use only these source ids (ignores 'enabled')")
    ap.add_argument("--raw-labels", action="store_true",
                    help="use each source's own class names (no taxonomy, no crop filter)")
    ap.add_argument("--min-per-class", type=int, default=30)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resize", type=int, default=0, help="if >0, write an EXIF-free cache with short side = N px")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true", help="only show label mapping and counts")
    ap.add_argument("--split-file", type=Path,
                    help="CSV with relpath, split (train/val/test) and optionally group: use this split and grouping "
                         "instead of the hash split (e.g. splits/pv38_leafgroup.csv from analyse_datasets.py). "
                         "All listed images are kept; images not listed are dropped (or see --split-default).")
    ap.add_argument("--split-default", default="",
                    help="split for images NOT in --split-file (e.g. 'train', so a file listing only val/test images "
                         "defines the whole split; keeps Kaggle job scripts under the push size limit)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(a.sources.read_text())["sources"]
    print("Scanning sources...")
    use = (lambda sid, c: sid in a.only) if a.only else (lambda sid, c: c.get("enabled", True))
    rows = [r for sid, c in cfg.items() if use(sid, c) for r in scan_source(sid, c)]
    if not rows:
        raise SystemExit("No images found. Check the 'root' paths in configs/datasets.yaml.")
    df = map_labels(pd.DataFrame(rows), load_taxonomy(a.taxonomy), a.raw_labels)

    unmapped = df[df.crop.isna()].groupby(["source", "source_label"]).size()
    if len(unmapped):
        print("\nUNMAPPED labels (add to configs/taxonomy.csv if you want them):")
        print(unmapped.to_string())
    if not a.raw_labels:
        df = df[df.crop.isin(a.crops)].reset_index(drop=True)
    print(f"\nMapped to {'own labels' if a.raw_labels else a.crops}: {len(df)} images, {df.label.nunique()} classes")
    print(df.groupby(["crop", "domain"]).size().unstack(fill_value=0).to_string())
    if a.report:
        return

    print("\nHashing (MD5 + pHash)...")
    with ProcessPoolExecutor(a.workers) as ex:
        hashes = list(ex.map(hash_one, df.path, chunksize=64))
    df["md5"], df["phash"] = zip(*hashes)
    df = df[df.md5 != ""].reset_index(drop=True)

    print(f"Grouping duplicates (mode: {a.dedupe})...")
    if a.dedupe == "none":
        df["dup_group"] = np.arange(len(df))
    elif a.dedupe == "exact":
        df["dup_group"] = df.groupby("md5").ngroup()
    else:  # near, group
        df["dup_group"] = group_duplicates(df.phash.tolist(), df.md5.tolist(), a.max_dist)
    df["domain_rank"] = (df.domain == "field").astype(int)
    order = df.sort_values(["dup_group", "domain_rank", "priority"], ascending=[True, False, False])
    df["keep"] = 0
    df.loc[order.drop_duplicates("dup_group").index, "keep"] = 1
    if a.dedupe == "group":
        df["keep"] = 1  # keep everything; leakage is prevented by the grouped split instead

    # Duplicate report: which sources share images (paper material)
    grp_sources = df.groupby("dup_group").source.agg(lambda s: tuple(sorted(set(s))))
    cross = grp_sources[grp_sources.map(len) > 1].value_counts()
    conflicts = df.groupby("dup_group").label.nunique()
    report = {
        "dedupe_mode": a.dedupe, "max_dist": a.max_dist if a.dedupe in ("near", "group") else None,
        "near_duplicate_pairs_approx": int((df.groupby("dup_group").size().pipe(lambda s: s * (s - 1) // 2)).sum()),
        "images_scanned": int(len(df)),
        "unique_after_dedupe": int(df.keep.sum()),
        "duplicates_removed": int(len(df) - df.keep.sum()),
        "cross_source_duplicate_groups": {" + ".join(k): int(v) for k, v in cross.items()},
        "groups_with_conflicting_labels": int((conflicts > 1).sum()),
        "per_source": {s: {"scanned": int(len(g)), "kept": int(g.keep.sum())} for s, g in df.groupby("source")},
    }

    if a.split_file:  # fixed, externally built split (e.g. leaf groups from DINOv2 embeddings)
        sf = pd.read_csv(a.split_file)
        sp, grp = dict(zip(sf.relpath, sf.split)), dict(zip(sf.relpath, sf["group"])) if "group" in sf else {}
        df["split"] = df.relpath.map(sp).fillna(a.split_default)
        df["keep"] = (df.split != "").astype(int)
        if grp:
            g = df.relpath.map(grp)
            df["dup_group"] = np.where(g.notna(), g.fillna(-1).astype("int64"), -1 - np.arange(len(df)))
        missing = len(set(sf.relpath) - set(df.relpath))
        report.update({"split_file": str(a.split_file), "split_file_rows": int(len(sf)),
                       "split_file_rows_not_found": int(missing), "images_not_in_split_file": int((df.keep == 0).sum())})
        print(f"Split from {a.split_file}: {int(df.keep.sum())} images kept, {missing} listed images not found, "
              f"{int((df.keep == 0).sum())} scanned images not listed (dropped)")
        if missing:
            raise SystemExit("Split file lists images that are not in the dataset: wrong source root or dataset version?")
    else:
        kept = df[df.keep == 1].copy()
        counts = kept.label.value_counts()
        small = counts[counts < a.min_per_class]
        if len(small):
            print(f"Dropping {len(small)} classes with < {a.min_per_class} images: {list(small.index)}")
            report["dropped_small_classes"] = {k: int(v) for k, v in small.items()}
        kept = kept[~kept.label.isin(small.index)]
        df["split"] = ""
        df.loc[kept.index, "split"] = split(kept, a.val, a.test, a.seed)
        df.loc[~df.index.isin(kept.index), "keep"] = 0

    if a.resize:
        cache = a.out.resolve() / f"images_{a.resize}"
        df["orig_path"] = df.path
        new_paths = [str(cache / s / f"{i:07d}.jpg") for i, s in zip(df.index, df.source)]
        jobs = [(p, n, a.resize) for p, n, k in zip(df.path, new_paths, df.keep) if k]
        print(f"Writing {len(jobs)} resized images to {cache} ...")
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(resize_one, jobs, chunksize=64))
        df.loc[df.keep == 1, "path"] = [n for n, k in zip(new_paths, df.keep) if k]

    cols = ["path", "relpath", "crop", "disease", "label", "source", "domain", "licence", "phash", "dup_group", "keep", "split"]
    cols += [c for c in ["orig_path", "source_label"] if c in df]
    df[cols].to_csv(a.out / "manifest.csv", index=False)
    report["classes"] = {k: int(v) for k, v in df[df.keep == 1].label.value_counts().items()}
    report["split_counts"] = {f"{s}/{d}": int(n) for (s, d), n in
                              df[df.keep == 1].groupby(["split", "domain"]).size().items()}
    (a.out / "dataset_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ["images_scanned", "unique_after_dedupe", "duplicates_removed",
                                             "cross_source_duplicate_groups", "split_counts"]}, indent=2))
    print(f"\nWrote {a.out / 'manifest.csv'} and dataset_report.json")


if __name__ == "__main__":
    main()
