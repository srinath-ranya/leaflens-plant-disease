#!/usr/bin/env python3
"""Thorough analysis of image-classification datasets: each dataset on its own, its train/val/test split, and across datasets.

    python scripts/analyse_datasets.py --sources configs/datasets.yaml --only pv15 pv38 plantdoc cotton paddy_doctor \
        --out <E: folder>/analysis/datasets --embed \
        --extra-split pv15:study_a_none:<E:>/data/pv15_none/manifest.csv

Per dataset (<out>/<source>/):
  images.csv          one row per image: MD5, pHash, size, format, mode, EXIF/GPS, brightness, contrast, saturation,
                      sharpness (variance of the Laplacian), green share, border colour (background proxy), metadata
  emb.npy             DINOv2 ViT-S/14 image embeddings (with --embed), cached
  inventory.csv, class_stats.csv, dup_pairs.csv, split_<name>.csv, split_<name>_classes.csv
  report.json, REPORT.md, fig_*.png, sheet_*.jpg
Splits analysed per dataset:
  official      the dataset's own train/val/test folders, if any (test labels must exist)
  official_val  official test kept, validation carved out of official train (if the official split has no validation)
  proposed      exactly stratified, group-aware 70/10/20 split, deterministic (seed + relpath). Groups = pHash <= --near-d
                copies + embedding same-leaf groups (sim >= --embed-group), or + capture sessions (config split_groups)
  proposed_phash_only   the same with pHash groups only (what the stronger grouping adds)
  random        plain per-image random 70/10/20 split, for contrast (how much does grouping matter here?)
  <extra>       any manifest given with --extra-split (e.g. the Study A splits), joined on relpath
Checks per split: sizes, per-class counts, 95% CI widths, stratification (chi-square), exact/near-duplicate leakage
(pHash) and same-leaf candidates (embedding similarity), train-vs-test distribution shift (KS + classifier),
metadata balance and metadata-label association (Cramer's V).
Across datasets (<out>/_cross/): crop x disease matrix (lab/field), cross-source duplicates, source/domain separability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import group_duplicates, load_taxonomy, map_labels, scan_source  # noqa: E402  same as training

ROOT = Path(__file__).resolve().parents[1]
FEATS = ["brightness", "contrast", "saturation", "sharpness", "green_frac",
         "border_r", "border_g", "border_b", "border_std", "width", "height", "file_kb"]
SIM_T = [0.98, 0.95, 0.90, 0.85]          # embedding cosine-similarity levels reported (calibrate by eye on the sheets)
TEST_LIKE = {"test", "val"}


# ----------------------------------------------------------------------------------------------- per-image features
def features(path: str) -> dict:
    import imagehash
    out = {"path": path, "readable": False}
    try:
        raw = Path(path).read_bytes()
        out["md5"] = hashlib.md5(raw).hexdigest()
        out["file_kb"] = len(raw) / 1024
        with Image.open(path) as im:
            out["format"], out["mode"] = im.format, im.mode
            exif = im.getexif()
            out["has_exif"] = len(exif) > 0
            out["has_gps"] = 0x8825 in exif
            im = ImageOps.exif_transpose(im)
            out["width"], out["height"] = im.size
            rgb = im.convert("RGB")
            out["phash"] = str(imagehash.phash(rgb))
        small = rgb.resize((256, 256))
        arr = np.asarray(small, dtype=np.float32)
        gray = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
        lap = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        border = np.concatenate([arr[:8].reshape(-1, 3), arr[-8:].reshape(-1, 3),
                                 arr[8:-8, :8].reshape(-1, 3), arr[8:-8, -8:].reshape(-1, 3)])
        h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
        out.update(brightness=float(gray.mean()), contrast=float(gray.std()), saturation=float(s.mean()),
                   sharpness=float(lap.var()), green_frac=float(((h > 60) & (h < 170) & (s > 0.2) & (v > 0.15)).mean()),
                   border_r=float(border[:, 0].mean()), border_g=float(border[:, 1].mean()),
                   border_b=float(border[:, 2].mean()), border_std=float(border.std()), readable=True)
    except Exception as e:  # noqa: BLE001  record unreadable files instead of stopping
        out["error"] = str(e)[:200]
    return out


def pv_tag(fname: str) -> str:
    """PlantVillage filename collection tag (text after '___' minus the trailing number); same rule as session-1 script 01."""
    stem = Path(fname).stem
    if "___" not in stem:
        return "<no-tag>"
    tag = stem.split("___", 1)[1]
    return tag.rsplit(" ", 1)[0] if " " in tag else tag.rstrip("0123456789").rstrip("_ ")


def add_metadata(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    cols = []
    for name, idx in (cfg.get("path_meta") or {}).items():   # e.g. cotton severity = folder at depth 1 under the root
        parts = df.relpath.str.split("/").map(lambda p: p[1:])
        df[name] = parts.map(lambda p: p[idx] if idx < len(p) - 1 else "<none>")
        cols.append(name)
    if cfg.get("name_tag"):
        df["name_tag"] = df.relpath.map(lambda p: pv_tag(p.rsplit("/", 1)[-1]))
        cols.append("name_tag")
    meta = cfg.get("metadata")
    if meta:                                                  # e.g. Paddy Doctor train.csv: variety, age
        m = pd.read_csv(meta["csv"], dtype={meta["key"]: str})
        df["_key"] = df.relpath.str.rsplit("/", n=1).str[-1]
        df = df.merge(m[[meta["key"], *meta["columns"]]].rename(columns={meta["key"]: "_key"}), on="_key",
                      how="left").drop(columns="_key")
        cols += meta["columns"]
    return df, cols


def split_folder(relpath: str) -> str:
    for p in (x.lower() for x in relpath.split("/")[1:-1]):
        if p in {"train", "training", "train_images"}:
            return "train"
        if p in {"test", "testing"}:
            return "test"
        if p in {"val", "valid", "validation"}:
            return "val"
    return ""


# ------------------------------------------------------------------------------------------------------ embeddings
class ImgDS:
    """Image list for the embedding DataLoader (module level so Windows worker processes can pickle it)."""
    def __init__(self, p, tf):
        self.p, self.tf = p, tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        try:
            with Image.open(self.p[i]) as im:
                return self.tf(ImageOps.exif_transpose(im).convert("RGB"))
        except Exception:  # noqa: BLE001
            return self.tf(Image.new("RGB", (224, 224)))


def embed(paths: list[str], cache: Path, batch: int, workers: int) -> np.ndarray:
    if cache.exists():
        e = np.load(cache)
        if len(e) == len(paths):
            return e
    import timm
    import torch
    from torch.utils.data import DataLoader

    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    cfg = timm.data.resolve_data_config({}, model=model)
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    out = []
    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        for x in DataLoader(ImgDS(paths, tf), batch_size=batch, num_workers=workers):
            f = model(x.to(dev)).float()
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy().astype(np.float16))
    e = np.concatenate(out)
    np.save(cache, e)
    return e


def nn_sim(q: np.ndarray, ref: np.ndarray, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Max cosine similarity (and index) of each query row to the reference rows (embeddings are L2-normalised)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = torch.from_numpy(ref).to(dev).half() if dev == "cuda" else torch.from_numpy(ref).float()
    sims, idx = [], []
    for s in range(0, len(q), 4096):
        Q = torch.from_numpy(q[s:s + 4096]).to(R.device).to(R.dtype)
        S = Q @ R.T
        if exclude_self:
            S[torch.arange(len(Q)), torch.arange(s, s + len(Q))] = -1
        v, i = S.max(dim=1)
        sims.append(v.float().cpu().numpy()), idx.append(i.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idx)


# ---------------------------------------------------------------------------------------------------- duplicates
def near_pairs(phashes: list[str], max_d: int) -> pd.DataFrame:
    """All pairs within max_d bits. Pigeonhole: split into max_d+1 bands; a pair within max_d agrees on >= 1 band."""
    vals = np.array([int(h, 16) if isinstance(h, str) and h else 0 for h in phashes], dtype=np.uint64)
    valid = np.array([isinstance(h, str) and bool(h) for h in phashes])
    edges = np.linspace(0, 64, max_d + 2).astype(int)
    seen: dict[tuple[int, int], int] = {}
    for b in range(max_d + 1):
        lo, hi = edges[b], edges[b + 1]
        keys = (vals >> np.uint64(lo)) & np.uint64((1 << (hi - lo)) - 1)
        order = np.argsort(keys, kind="stable")
        order = order[valid[order]]
        for grp in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
            if len(grp) < 2:
                continue
            sub = vals[grp]
            for a in range(len(grp) - 1):
                d = np.array([int(v).bit_count() for v in sub[a] ^ sub[a + 1:]])
                for j in np.flatnonzero(d <= max_d):
                    seen[tuple(sorted((int(grp[a]), int(grp[a + 1 + j]))))] = int(d[j])
    if not seen:
        return pd.DataFrame({"i": pd.Series(dtype=int), "j": pd.Series(dtype=int), "d": pd.Series(dtype=int)})
    ij = np.array(list(seen.keys()))
    return pd.DataFrame({"i": ij[:, 0], "j": ij[:, 1], "d": list(seen.values())})


# ------------------------------------------------------------------------------------------------------- splits
def u01(keys: pd.Series, seed: int) -> pd.Series:
    return keys.map(lambda k: int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()[:15], 16) / 16 ** 15)


def stratified_group_split(df: pd.DataFrame, val: float, test: float, seed: int, groups: pd.Series,
                           fixed: pd.Series | None = None) -> pd.Series:
    """Exactly stratified (to within one group per class), group-aware, deterministic. Whole groups go to one split.
    A group's class = its most common label. fixed: rows whose split is already decided (e.g. an official test set);
    groups touching a fixed row follow it, the remaining rows are split to hit the overall val/test shares."""
    out = pd.Series("", index=df.index, dtype=object)
    if fixed is not None:
        out[fixed.notna()] = fixed[fixed.notna()]
        g_fixed = pd.Series(out.values, index=groups.values)
        g_fixed = g_fixed[g_fixed != ""].groupby(level=0).first()
        follow = groups.map(g_fixed)
        out[(out == "") & follow.notna()] = follow[(out == "") & follow.notna()]
    free = out == ""
    g = pd.DataFrame({"g": groups[free], "label": df.label[free], "key": df.relpath[free]})
    gi = g.groupby("g").agg(label=("label", lambda s: s.mode().iat[0]), n=("label", "size"), key=("key", "min"))
    gi["u"] = u01(gi.key, seed)
    assign = {}
    for lab, gg in gi.groupby("label"):
        total = int((df.label == lab).sum())                 # target shares are of the whole class, incl. fixed rows
        have_test = int(((out == "test") & (df.label == lab)).sum())
        have_val = int(((out == "val") & (df.label == lab)).sum())
        need_test, need_val = max(0, round(test * total) - have_test), max(0, round(val * total) - have_val)
        # greedy fill in random (hash) order: a group goes to test/val only if it fits the quota (+10% tolerance), so one
        # big group (e.g. 1,599 same-leaf images in Orange HLB) cannot overshoot; if no group fits, the smallest is taken
        tol_t, tol_v = max(1, 0.1 * need_test), max(1, 0.1 * need_val)
        ct = cv = 0
        order = gg.sort_values("u")
        for gid, r in order.iterrows():
            if ct < need_test and ct + r.n <= need_test + tol_t:
                assign[gid], ct = "test", ct + r.n
            elif cv < need_val and cv + r.n <= need_val + tol_v:
                assign[gid], cv = "val", cv + r.n
            else:
                assign[gid] = "train"
        for want, have, name in ((need_test, ct, "test"), (need_val, cv, "val")):
            if want > 0 and have == 0:                       # every group too big: take the smallest train group
                cand = order[[assign[x] == "train" for x in order.index]]
                if len(cand) > 1:
                    assign[cand.n.idxmin()] = name
    out[free] = g.g.map(assign)
    return out


def merge_groups(*labelings: pd.Series) -> pd.Series:
    """Union of several groupings (connected components): rows that share a group in ANY labeling end up together."""
    n = len(labelings[0])
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for lab in labelings:
        first = {}
        for i, g in enumerate(lab.values):
            if g in first:
                ra, rb = find(i), find(first[g])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                first[g] = i
    return pd.Series([find(i) for i in range(n)], index=labelings[0].index)


def embed_groups(emb: np.ndarray, t: float, k: int = 20, labels: np.ndarray | None = None) -> pd.Series:
    """Same-leaf groups: connected components of the top-k neighbour graph with cosine similarity >= t.
    labels: link only images with the same label. A re-photographed leaf keeps its label; without this, uniform
    healthy leaves of different species chained into one 1,626-image group on pv38 (soybean + raspberry + cherry), and
    grape black rot + esca into 1,603 (found 4 Dec 2026)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.from_numpy(emb).to(dev)
    X = X.half() if dev == "cuda" else X.float()
    src, dst = [], []
    for s in range(0, len(X), 4096):
        S = X[s:s + 4096] @ X.T
        S[torch.arange(len(S)), torch.arange(s, s + len(S))] = -1
        v, i = S.topk(min(k, len(X) - 1), dim=1)
        i = i.cpu().numpy()
        a, b = np.nonzero(v.float().cpu().numpy() >= t)
        if labels is not None:
            keep = labels[a + s] == labels[i[a, b]]
            a, b = a[keep], b[keep]
        src.append(a + s), dst.append(i[a, b])
    return _pair_labeling(len(X), np.concatenate(src), np.concatenate(dst))


def _pair_labeling(n: int, src: np.ndarray, dst: np.ndarray) -> pd.Series:
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(src, dst):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return pd.Series([find(i) for i in range(n)])


def wilson_half(p: float, n: int) -> float:
    if n == 0:
        return float("nan")
    z = 1.96
    return z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    from scipy.stats import chi2_contingency
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return float("nan")
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))


def check_split(df: pd.DataFrame, sp: pd.Series, pairs: pd.DataFrame, emb: np.ndarray | None, meta_cols: list[str],
                near_d: int, out: Path, name: str, groups: pd.Series | None = None) -> dict:
    from scipy.stats import chi2_contingency, ks_2samp
    sp = sp.fillna("")
    res = {"name": name}
    sizes = sp.value_counts()
    res["sizes"] = {k: int(v) for k, v in sizes.items()}
    res["shares"] = {k: round(v / sizes.sum(), 4) for k, v in sizes.items()}
    present = [s for s in ["train", "val", "test"] if s in sizes]
    ct = pd.crosstab(df.source_label, sp)[present]
    ct.to_csv(out / f"split_{name}_classes.csv")
    res["missing_val"] = "val" not in present
    if "test" in present:
        res["test_per_class"] = {"min": int(ct["test"].min()), "median": int(ct["test"].median()),
                                 "classes_lt_30": int((ct["test"] < 30).sum()),
                                 "classes_zero": int((ct["test"] == 0).sum())}
        n_test = int(sizes["test"])
        res["ci95_half_width_pp"] = {"overall_at_95pct_acc": round(100 * wilson_half(0.95, n_test), 2),
                                     "smallest_class_at_90pct_recall": round(100 * wilson_half(0.9, int(ct["test"].min())), 1)}
    if len(present) >= 2:
        chi2, p, *_ = chi2_contingency(ct.values + 1e-9)
        shares = ct / ct.sum(axis=0)
        res["stratification"] = {"chi2_p": float(p),
                                 "max_class_share_gap_pp": round(100 * float((shares.max(axis=1) - shares.min(axis=1)).max()), 2)}
    # leakage: pHash pairs across train vs (val/test)
    lk = {}
    if not pairs.empty and "train" in present:
        a, b = sp.values[pairs.i.values], sp.values[pairs.j.values]
        for d in sorted({0, near_d, max(pairs.d.max(), near_d)}):
            sel = pairs.d.values <= d
            for s in [x for x in ("test", "val") if x in present]:
                hit = set(pairs.i.values[sel & (a == s) & (b == "train")]) | set(pairs.j.values[sel & (b == s) & (a == "train")])
                lk[f"{s}_with_train_copy_d<={d}"] = round(len(hit) / int(sizes[s]), 4)
        exact = pairs[(pairs.d == 0)]
        lk["exact_md5_cross_split_pairs"] = int(sum(1 for i, j in zip(exact.i, exact.j)
                                                    if sp.iat[i] != sp.iat[j] and df.md5.iat[i] == df.md5.iat[j]))
    res["leakage_phash"] = lk
    # same-leaf candidates: embedding nearest neighbour of each test/val image in train, vs train->train baseline
    if emb is not None and "train" in present:
        tr = np.flatnonzero(sp.values == "train")
        es = {}
        for s in [x for x in ("test", "val") if x in present]:
            q = np.flatnonzero(sp.values == s)
            sim, idx = nn_sim(emb[q], emb[tr])
            es[s] = {"median_nn_sim": round(float(np.median(sim)), 4),
                     **{f"share_ge_{t}": round(float((sim >= t).mean()), 4) for t in SIM_T}}
            if s == "test":
                nn = pd.DataFrame({"q": q, "r": tr[idx], "sim": sim})
                nn.to_csv(out / f"split_{name}_test_nn.csv", index=False)
                sim_sheet(df, nn, out / f"sheet_split_{name}_test_vs_train_nn.jpg")
                # label agreement of the nearest train image: if near-identical neighbours mostly share the label, a
                # 1-NN "classifier" on the leak alone would score this well
                nn["agree"] = df.source_label.values[nn.q] == df.source_label.values[nn.r]
                es["test"]["nn_label_agreement"] = round(float(nn.agree.mean()), 4)
                es["test"]["nn_label_agreement_sim_ge_0.95"] = (round(float(nn.agree[nn.sim >= 0.95].mean()), 4)
                                                                if (nn.sim >= 0.95).any() else None)
        res["leakage_embedding"] = es
    # distribution shift train vs test
    if {"train", "test"} <= set(present):
        tr, te = df[sp == "train"], df[sp == "test"]
        ks = {f: round(float(ks_2samp(tr[f].dropna(), te[f].dropna()).statistic), 4) for f in FEATS}
        res["shift_ks"] = {"max": max(ks.values()), "feature": max(ks, key=ks.get), "all": ks}
        res["shift_classifier_bal_acc"] = split_classifier(df, sp)
    # metadata: balance across splits and association with the label (confound)
    mb = {}
    for c in meta_cols:
        col = df[c].astype(str)
        entry = {"v_with_label": round(cramers_v(col, df.source_label), 3)}
        if len(present) >= 2:
            entry["v_with_split"] = round(cramers_v(col, sp), 3)
        mb[c] = entry
    res["metadata"] = mb
    sf = pd.DataFrame({"relpath": df.relpath, "label": df.source_label, "split": sp})
    if groups is not None:                 # build_dataset.py --split-file uses this as dup_group
        sf["group"] = pd.factorize(groups)[0]
    sf.to_csv(out / f"split_{name}.csv", index=False)
    return res


def split_classifier(df: pd.DataFrame, sp: pd.Series) -> float:
    """Can image statistics tell train from test? ~0.5 = no shift. Same-size samples, 5-fold CV, balanced accuracy."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    d = df.assign(_s=sp)[lambda x: x._s.isin(["train", "test"])].dropna(subset=FEATS)
    n = min(3000, d._s.value_counts().min())
    if n < 20:
        return float("nan")
    d = d.groupby("_s", group_keys=False).apply(lambda g: g.sample(n, random_state=0))
    acc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), d[FEATS], d._s, cv=5,
                          scoring="balanced_accuracy")
    return round(float(acc.mean()), 4)


# ------------------------------------------------------------------------------------------------- sheets/figures
def thumb(path: str, size: int = 128) -> Image.Image:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            c = Image.new("RGB", (size, size), "white")
            c.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
            return c
    except Exception:  # noqa: BLE001
        return Image.new("RGB", (size, size), "red")


def class_sheet(df: pd.DataFrame, out: Path, per_class: int = 8, size: int = 112):
    labels = sorted(df.source_label.unique())
    pad = 240
    sheet = Image.new("RGB", (pad + per_class * size, len(labels) * size), "white")
    draw = ImageDraw.Draw(sheet)
    rng = random.Random(0)
    for r, lab in enumerate(labels):
        paths = df[df.source_label == lab].path.tolist()
        rng.shuffle(paths)
        draw.text((4, r * size + size // 2 - 12), f"{lab[:36]}\n(n={len(paths)})", fill="black")
        for c, p in enumerate(paths[:per_class]):
            sheet.paste(thumb(p, size), (pad + c * size, r * size))
    sheet.save(out, quality=85)


def pair_grid(items: list[tuple[str, str, str, bool]], out: Path, size: int = 128):
    """items: (path_a, path_b, caption, same_label). Red caption = labels differ."""
    if not items:
        return
    sheet = Image.new("RGB", (4 * (2 * size + 8), ((len(items) + 3) // 4) * (size + 30)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (pa, pb, cap, same) in enumerate(items):
        x, y = (k % 4) * (2 * size + 8), (k // 4) * (size + 30)
        sheet.paste(thumb(pa, size), (x, y))
        sheet.paste(thumb(pb, size), (x + size, y))
        draw.text((x, y + size + 2), cap, fill="black" if same else "red")
    sheet.save(out, quality=85)


def phash_sheet(df: pd.DataFrame, pairs: pd.DataFrame, out: Path, n: int = 24):
    if pairs.empty:
        return
    p = pairs.sample(min(n, len(pairs)), random_state=0)
    pair_grid([(df.path.iat[r.i], df.path.iat[r.j],
                f"d={r.d} {df.source_label.iat[r.i][:14]}\n     {df.source_label.iat[r.j][:14]}",
                df.source_label.iat[r.i] == df.source_label.iat[r.j]) for r in p.itertuples()], out)


def sim_sheet(df: pd.DataFrame, nn: pd.DataFrame, out: Path, per_bin: int = 6):
    """Test image + its nearest train image, 6 random pairs per similarity bin: for calibrating 'same leaf' by eye."""
    items = []
    bins = [(0.98, 1.01), (0.95, 0.98), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85)]
    for lo, hi in bins:
        b = nn[(nn.sim >= lo) & (nn.sim < hi)]
        for r in b.sample(min(per_bin, len(b)), random_state=0).itertuples():
            items.append((df.path.iat[r.q], df.path.iat[r.r], f"sim={r.sim:.3f} test|train\n{df.source_label.iat[r.q][:16]}",
                          df.source_label.iat[r.q] == df.source_label.iat[r.r]))
    pair_grid(items, out)


def figures(df: pd.DataFrame, out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = df.source_label.value_counts()
    fig, ax = plt.subplots(figsize=(max(6, 0.3 * len(c)), 4))
    ax.bar(range(len(c)), c.values, color="#4C78A8")
    ax.set_xticks(range(len(c)), [x[:26] for x in c.index], rotation=75, fontsize=6)
    ax.set_title(f"{title}: {len(c)} classes, {c.sum():,} images, imbalance {c.max() / c.min():.1f}x", fontsize=9)
    fig.tight_layout(), fig.savefig(out / "fig_class_counts.png", dpi=130), plt.close(fig)
    feats = ["brightness", "contrast", "saturation", "sharpness", "green_frac", "border_std"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, f in zip(axes.flat, feats):
        v = df[f].dropna()
        ax.hist(np.log10(v + 1) if f == "sharpness" else v, bins=60, color="#4C78A8")
        ax.set_title("log10 sharpness" if f == "sharpness" else f, fontsize=9)
    fig.suptitle(title), fig.tight_layout(), fig.savefig(out / "fig_image_stats.png", dpi=130), plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(df.width, df.height, s=3, alpha=0.3)
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("width px"), ax.set_ylabel("height px"), ax.set_title(title)
    fig.tight_layout(), fig.savefig(out / "fig_resolution.png", dpi=130), plt.close(fig)


def shortcut_label_acc(df: pd.DataFrame) -> dict:
    """Can 12 image statistics (no leaf content) predict the class? Far above chance = capture/background shortcut."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    d = df.dropna(subset=FEATS)
    if d.source_label.nunique() < 2:
        return {}
    d = d.groupby("source_label", group_keys=False).apply(lambda g: g.sample(min(len(g), 500), random_state=0))
    acc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), d[FEATS], d.source_label, cv=5,
                          scoring="balanced_accuracy")
    return {"balanced_acc": round(float(acc.mean()), 4), "chance": round(1 / d.source_label.nunique(), 4)}


# ----------------------------------------------------------------------------------------------------- reporting
def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines)


def verdict(s: dict, near_d: int) -> list[str]:
    """Plain-language flags for one split."""
    flags = []
    lk = s.get("leakage_phash", {})
    t = lk.get(f"test_with_train_copy_d<={near_d}")
    if t is not None and t > 0.01:
        flags.append(f"LEAKY: {t:.1%} of test images have a near-copy (pHash d<={near_d}) in train")
    e = s.get("leakage_embedding", {}).get("test", {})
    if e.get("share_ge_0.95", 0) > 0.05:
        flags.append(f"SAME-LEAF RISK: {e['share_ge_0.95']:.1%} of test images have a train image with embedding "
                     f"similarity >= 0.95 (check the sheet)")
    tp = s.get("test_per_class", {})
    if tp.get("classes_zero"):
        flags.append(f"BROKEN: {tp['classes_zero']} classes have no test images")
    elif tp.get("classes_lt_30"):
        flags.append(f"THIN: {tp['classes_lt_30']} classes have < 30 test images "
                     f"(smallest class CI +/-{s['ci95_half_width_pp']['smallest_class_at_90pct_recall']} pp)")
    st = s.get("stratification", {})
    if st and st["max_class_share_gap_pp"] > 2:
        flags.append(f"UNEVEN: class shares differ by up to {st['max_class_share_gap_pp']} pp between splits")
    if s.get("missing_val"):
        flags.append("NO VALIDATION SET: model selection would have to use the test set")
    if s.get("shift_classifier_bal_acc", 0.5) > 0.6:
        flags.append(f"SHIFT: image statistics separate train from test (balanced acc {s['shift_classifier_bal_acc']})")
    for c, m in s.get("metadata", {}).items():
        if m.get("v_with_split", 0) > 0.2:
            flags.append(f"METADATA IMBALANCE: '{c}' is unevenly spread over splits (Cramer's V {m['v_with_split']})")
    return flags or ["OK: no problems found by these checks"]


def write_report(sid: str, cfg: dict, rep: dict, out: Path):
    L = [f"# Dataset analysis: {sid}", "", f"Root: `{cfg['root']}`  |  domain: {cfg['domain']}  |  licence: {cfg.get('licence')}", ""]
    o = rep["overview"]
    L += ["## 1. Overview", "", md_table(pd.DataFrame([o])), ""]
    L += ["## 2. Classes", "", f"Imbalance {o['imbalance']}x. Unmapped to the 5-crop taxonomy: "
          f"{rep['unmapped_images']} images ({', '.join(rep['unmapped_labels']) or 'none'}).", "",
          md_table(pd.read_csv(out / "inventory.csv")), ""]
    L += ["## 3. Image properties", "", md_table(pd.DataFrame([rep["image_props"]])), "",
          "Per-class medians of the image statistics: `class_stats.csv`. Figures: `fig_image_stats.png`, `fig_resolution.png`.", ""]
    sc = rep["shortcut"]
    if sc:
        L += [f"**Shortcut check:** 12 image statistics (no leaf content) predict the class with balanced accuracy "
              f"{sc['balanced_acc']} (chance {sc['chance']}).", ""]
    d = rep["duplicates"]
    L += ["## 4. Duplicates within the dataset", "", md_table(pd.DataFrame([{k: v for k, v in d.items() if k != 'pairs_by_d'}])),
          "", f"Pairs by pHash distance: {d['pairs_by_d']}", ""]
    if rep["metadata"]:
        L += ["## 5. Metadata", ""]
        for c, m in rep["metadata"].items():
            L += [f"- **{c}**: {m['levels']} levels; top: {m['top']}; Cramer's V with label = {m['v_with_label']}"]
        L += [""]
    g = rep.get("grouping", {})
    L += ["## 6. Splits", "", f"Official split folders found: {rep['official_split'] or 'none'}.", "",
          f"Grouping for `proposed`: {g.get('rule')}: {g.get('groups', 0):,} groups, {g.get('share_in_multi_groups', 0):.1%} of images "
          f"in multi-image groups, largest {g.get('largest')}, {g.get('groups_with_mixed_labels')} groups with mixed labels.", ""]
    rows = []
    for s in rep["splits"]:
        lk, e = s.get("leakage_phash", {}), s.get("leakage_embedding", {}).get("test", {})
        rows.append({"split": s["name"], "train/val/test": "/".join(str(s["sizes"].get(k, 0)) for k in ("train", "val", "test")),
                     "min test/class": s.get("test_per_class", {}).get("min"),
                     "acc CI ±pp": s.get("ci95_half_width_pp", {}).get("overall_at_95pct_acc"),
                     "strat gap pp": s.get("stratification", {}).get("max_class_share_gap_pp"),
                     f"test w/ copy d<={rep['near_d']}": lk.get(f"test_with_train_copy_d<={rep['near_d']}"),
                     "test NN sim>=0.95": e.get("share_ge_0.95"), "shift clf": s.get("shift_classifier_bal_acc")})
    L += [md_table(pd.DataFrame(rows)), ""]
    for s in rep["splits"]:
        L += [f"**{s['name']}**", ""] + [f"- {f}" for f in verdict(s, rep["near_d"])] + [""]
    L += ["## 7. Recommendation", "", rep["recommendation"], ""]
    L += ["## Files", "", "images.csv, inventory.csv, class_stats.csv, dup_pairs.csv, split_*.csv, report.json, fig_*.png, "
          "sheet_classes.jpg, sheet_dup_pairs.jpg, sheet_quality_outliers.jpg, sheet_split_*_test_vs_train_nn.jpg", ""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


# -------------------------------------------------------------------------------------------- one dataset, end to end
def analyse_source(sid: str, cfg: dict, tax, a, extra: list[tuple[str, str]]) -> pd.DataFrame:
    out = a.out / sid
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "images.csv"
    if cache.exists() and not a.refresh:
        df = pd.read_csv(cache, low_memory=False)
        df = map_labels(df.drop(columns=["crop", "disease", "label"], errors="ignore"), tax)  # taxonomy may have changed
    else:
        rows = scan_source(sid, cfg)
        skipped = [r["relpath"] for r in rows if r["relpath"].count("/") < 2]   # files outside any class folder
        rows = [r for r in rows if r["relpath"].count("/") >= 2]
        if skipped:
            print(f"  {sid}: skipped {len(skipped)} file(s) outside any class folder: {skipped[:5]}")
        df = map_labels(pd.DataFrame(rows), tax)
        df["split_folder"] = df.relpath.map(split_folder)
        print(f"  {sid}: extracting features from {len(df):,} images ...", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            df = df.merge(pd.DataFrame(list(ex.map(features, df.path, chunksize=64))), on="path", how="left")
        df.to_csv(cache, index=False)
    df, meta_cols = add_metadata(df, cfg)
    df = df.reset_index(drop=True)
    df["split_folder"] = df.split_folder.fillna("")
    ok = df[df.readable == True]  # noqa: E712
    rep = {"source": sid, "near_d": a.near_d}

    # overview, classes, image properties
    c = df.source_label.value_counts()
    rep["overview"] = {"images": len(df), "classes": len(c), "largest_class": int(c.max()), "smallest_class": int(c.min()),
                       "imbalance": round(c.max() / c.min(), 1), "unreadable": int((df.readable != True).sum())}  # noqa: E712
    inv = (df.groupby("source_label").agg(n=("path", "size"), crop=("crop", "first"), disease=("disease", "first"))
             .reset_index().sort_values("n", ascending=False))
    inv["share_%"] = (100 * inv.n / inv.n.sum()).round(2)
    inv.to_csv(out / "inventory.csv", index=False)
    rep["unmapped_labels"] = inv[inv.crop.isna()].source_label.tolist()
    rep["unmapped_images"] = int(inv[inv.crop.isna()].n.sum())
    sides = ok[["width", "height"]].min(axis=1)
    rep["image_props"] = {"formats": dict(Counter(ok["format"])), "modes": dict(Counter(ok["mode"])),
                          "median_wxh": f"{int(ok.width.median())}x{int(ok.height.median())}",
                          "distinct_sizes": int(ok.groupby(["width", "height"]).ngroups),
                          "min_side_lt_224": int((sides < 224).sum()), "median_kb": round(float(ok.file_kb.median()), 1),
                          "with_exif": int(ok.has_exif.sum()), "with_gps": int(ok.has_gps.sum())}
    ok.groupby("source_label")[FEATS].median().round(2).to_csv(out / "class_stats.csv")
    rep["shortcut"] = shortcut_label_acc(ok)

    # duplicates
    pairs = near_pairs(df.phash.tolist(), a.max_d)
    if not pairs.empty:
        pairs["same_label"] = df.source_label.values[pairs.i] == df.source_label.values[pairs.j]
        pairs["exact"] = df.md5.values[pairs.i] == df.md5.values[pairs.j]
    pairs.assign(path_i=df.relpath.values[pairs.i], path_j=df.relpath.values[pairs.j]).to_csv(out / "dup_pairs.csv", index=False)
    pn = pairs[pairs.d <= a.near_d] if not pairs.empty else pairs
    groups = pd.Series(group_duplicates(df.phash.fillna("").tolist(), df.md5.fillna("").tolist(), a.near_d), index=df.index)
    gsz = groups.value_counts()
    rep["duplicates"] = {"exact_extra_copies": int(len(df) - df.md5.nunique()), f"near_pairs_d<={a.near_d}": int(len(pn)),
                         "images_in_near_groups": int(gsz[gsz > 1].sum()), "largest_group": int(gsz.max()),
                         "label_conflict_pairs": int((~pn.same_label).sum()) if not pn.empty else 0,
                         "pairs_by_d": {int(k): int(v) for k, v in pairs.d.value_counts().sort_index().items()}}

    # metadata
    rep["metadata"] = {}
    for col in meta_cols:
        s = df[col].astype(str)
        rep["metadata"][col] = {"levels": int(s.nunique()), "top": dict(Counter(s).most_common(5)),
                                "v_with_label": round(cramers_v(s, df.source_label), 3)}
        pd.crosstab(df.source_label, s).to_csv(out / f"meta_{col}_by_class.csv")

    # embeddings
    emb = None
    if a.embed:
        print(f"  {sid}: embeddings ...", flush=True)
        emb = embed(df.path.tolist(), out / "emb.npy", a.batch, min(a.workers, 8))
        rep["embedding_within"] = {}
        sim, _ = nn_sim(emb, emb, exclude_self=True)
        rep["embedding_within"] = {"median_nn_sim": round(float(np.median(sim)), 4),
                                   **{f"share_ge_{t}": round(float((sim >= t).mean()), 4) for t in SIM_T}}
        np.save(out / "nn_sim_within.npy", sim.astype(np.float16))

    # grouping for the proposed split: pHash copies + (session metadata if configured, else embedding same-leaf groups).
    # pHash links between DIFFERENT labels count only for exact copies (same MD5): on pv38 a d<=2 match between two plain
    # healthy leaves (soybean ~ raspberry) chained two classes into one 1,626-image group (4 Dec 2026).
    md5g = pd.Series(pd.factorize(df.md5.fillna(pd.Series(df.index.astype(str), index=df.index)))[0], index=df.index)
    ph_same = pd.Series(pd.factorize(groups.astype(str) + "|" + df.source_label.astype(str))[0], index=df.index)
    lead = merge_groups(ph_same, md5g)
    gname = f"pHash d<={a.near_d} (same label, or exact copy)"
    if cfg.get("split_groups"):          # e.g. Paddy Doctor: variety + age = capture session (98% of nearest neighbours)
        sess = df[cfg["split_groups"] + ["source_label"]].astype(str).agg("|".join, axis=1)
        lead = merge_groups(lead, sess)
        gname += " + session (" + ", ".join(cfg["split_groups"]) + ", per label)"
    elif emb is not None and a.embed_group:
        lead = merge_groups(lead, embed_groups(emb, a.embed_group, labels=df.source_label.values))
        gname += f" + embedding same-leaf (sim >= {a.embed_group}, same label only)"
    lsz = lead.value_counts()
    rep["grouping"] = {"rule": gname, "groups": int(len(lsz)), "images_in_multi_groups": int(lsz[lsz > 1].sum()),
                       "share_in_multi_groups": round(float(lsz[lsz > 1].sum() / len(df)), 4), "largest": int(lsz.max()),
                       "groups_with_mixed_labels": int((pd.DataFrame({"g": lead, "l": df.source_label}).groupby("g").l
                                                        .nunique() > 1).sum())}

    # splits
    off = sorted(set(df.split_folder) - {""})
    rep["official_split"] = off
    splits = []
    lab_df = df.assign(label=df.source_label)
    if "test" in off:
        splits.append(check_split(df, df.split_folder.replace("", np.nan), pairs, emb, meta_cols, a.near_d, out, "official"))
        if "val" not in off:
            fixed = df.split_folder.where(df.split_folder == "test")
            sp = stratified_group_split(lab_df, a.val, a.test, a.seed, lead, fixed=fixed)
            splits.append(check_split(df, sp, pairs, emb, meta_cols, a.near_d, out, "official_val"))
    sp = stratified_group_split(lab_df, a.val, a.test, a.seed, lead)
    splits.append(check_split(df, sp, pairs, emb, meta_cols, a.near_d, out, "proposed", groups=lead))
    if cfg.get("split_groups") or (emb is not None and a.embed_group):   # pHash-only version: what the stronger grouping adds
        sp = stratified_group_split(lab_df, a.val, a.test, a.seed, groups)
        splits.append(check_split(df, sp, pairs, emb, meta_cols, a.near_d, out, "proposed_phash_only"))
    u = u01(df.relpath, a.seed)
    rnd = pd.Series(np.where(u < a.test, "test", np.where(u < a.test + a.val, "val", "train")), index=df.index)
    splits.append(check_split(df, rnd, pairs, emb, meta_cols, a.near_d, out, "random"))
    for name, path in extra:
        m = pd.read_csv(path, usecols=lambda c: c in {"relpath", "split"})
        sp = df.relpath.map(dict(zip(m.relpath, m.split)))
        splits.append(check_split(df, sp, pairs, emb, meta_cols, a.near_d, out, name))
    rep["splits"] = splits
    rep["recommendation"] = recommend(rep)

    # sheets and figures
    figures(ok, out, sid)
    class_sheet(ok, out / "sheet_classes.jpg")
    phash_sheet(df, pn, out / "sheet_dup_pairs.jpg")
    if not pn.empty:
        phash_sheet(df, pn[~pn.same_label], out / "sheet_dup_pairs_label_conflict.jpg")
    q = pd.concat([ok.nsmallest(16, "sharpness"), ok.nsmallest(16, "brightness")])
    sheet = Image.new("RGB", (16 * 112, 2 * 112), "white")
    for k, p in enumerate(q.path):
        sheet.paste(thumb(p, 112), ((k % 16) * 112, (k // 16) * 112))
    sheet.save(out / "sheet_quality_outliers.jpg", quality=85)

    (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    write_report(sid, cfg, rep, out)
    print(f"  {sid}: done -> {out / 'REPORT.md'}", flush=True)
    return df.assign(source=sid, domain=cfg["domain"], family=cfg.get("family", sid), _emb_row=np.arange(len(df)))


def recommend(rep: dict) -> str:
    by = {s["name"]: s for s in rep["splits"]}
    nd = rep["near_d"]
    leak = lambda s: s.get("leakage_phash", {}).get(f"test_with_train_copy_d<={nd}", 0) or 0  # noqa: E731
    lines = []
    if "official" in by:
        o = by["official"]
        lines.append(f"The dataset ships a split (train/test: {o['sizes']}). pHash leakage into its test set: {leak(o):.2%}.")
        if leak(o) > 0.01:
            lines.append("It leaks: report results on it only for comparability with published work, and use `proposed` "
                         "as the main split.")
        else:
            lines.append("Use the official test set for comparability with published work; take validation from train "
                         "(`official_val`, group-aware), never from test.")
    else:
        lines.append(f"No usable official split: use `proposed` (exactly stratified 70/10/20, grouped by "
                     f"{rep.get('grouping', {}).get('rule')}).")
    if "random" in by and "proposed" in by:
        lines.append(f"Grouping matters here by {leak(by['random']) - leak(by['proposed']):.2%} of test images "
                     f"(near-copy leakage random {leak(by['random']):.2%} vs proposed {leak(by['proposed']):.2%}).")
    emb = lambda s: s.get("leakage_embedding", {}).get("test", {}).get("share_ge_0.95")  # noqa: E731
    if "proposed" in by and emb(by["proposed"]) is not None:
        parts = [f"{n} {emb(by[n]):.1%}" for n in ("random", "proposed_phash_only", "proposed") if n in by and emb(by[n]) is not None]
        lines.append("Test images whose nearest train image has embedding similarity >= 0.95 (same leaf/scene): " + ", ".join(parts) + ".")
    return " ".join(lines)


# ------------------------------------------------------------------------------------------------- across datasets
def analyse_cross(all_df: pd.DataFrame, embs: dict, srcs: dict, a):
    out = a.out / "_cross"
    out.mkdir(parents=True, exist_ok=True)
    df = all_df.reset_index(drop=True)
    cm = df[df.crop.notna()].pivot_table(index=["crop", "disease"], columns="source", values="path", aggfunc="size", fill_value=0)
    lab = [s for s in cm.columns if srcs[s]["domain"] == "lab"]
    fld = [s for s in cm.columns if srcs[s]["domain"] != "lab"]
    fam = lambda cols: {f: [s for s in cols if srcs[s].get("family", s) == f] for f in {srcs[s].get("family", s) for s in cols}}  # noqa: E731
    # a family (e.g. pv15 inside pv38) counts once: take its largest member per row, not the sum
    tot = lambda cols: sum(cm[m].max(axis=1) for m in fam(cols).values()) if cols else 0  # noqa: E731
    cm["lab_total"], cm["field_total"] = tot(lab), tot(fld)
    cm["has"] = np.where((cm.lab_total > 0) & (cm.field_total > 0), "lab+field", np.where(cm.lab_total > 0, "lab only", "field only"))
    cm.to_csv(out / "crop_matrix.csv")
    pairs = near_pairs(df.phash.tolist(), a.near_d)
    fam = df.family.values
    x = pairs[fam[pairs.i] != fam[pairs.j]] if not pairs.empty else pairs
    cross = {}
    for r in x.itertuples():
        k = "~".join(sorted((df.source.iat[r.i], df.source.iat[r.j])))
        cross.setdefault(k, {"near_pairs": 0, "label_conflict": 0})
        cross[k]["near_pairs"] += 1
        cross[k]["label_conflict"] += int(df.label.iat[r.i] != df.label.iat[r.j])
    if not x.empty:
        phash_sheet(df, x, out / "sheet_cross_source_pairs.jpg")
    emb_cross = {}
    if embs:  # each field source vs each lab source: is any field image a copy of a lab image (e.g. web-scraped PlantVillage)?
        for f in [s for s in embs if srcs[s]["domain"] != "lab"]:
            for l in [s for s in embs if srcs[s]["domain"] == "lab" and srcs[s].get("family", s) != srcs[f].get("family", f)]:
                sim, idx = nn_sim(embs[f], embs[l])
                emb_cross[f"{f}->{l}"] = {f"share_ge_{t}": round(float((sim >= t).mean()), 4) for t in SIM_T}
                fd, ld = df[df.source == f].reset_index(drop=True), df[df.source == l].reset_index(drop=True)
                top = np.argsort(-sim)[:24]
                pair_grid([(fd.path.iat[i], ld.path.iat[idx[i]], f"sim={sim[i]:.3f}\n{fd.source_label.iat[i][:16]}",
                            fd.label.iat[i] == ld.label.iat[idx[i]]) for i in top], out / f"sheet_emb_{f}_vs_{l}.jpg")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    d = df[df.readable == True].dropna(subset=FEATS)  # noqa: E712
    sep = {}
    for target in ["source", "domain"]:
        if d[target].nunique() < 2:
            continue
        s = d.groupby(target, group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=0))
        acc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), s[FEATS], s[target], cv=5,
                              scoring="balanced_accuracy")
        sep[target] = {"balanced_acc": round(float(acc.mean()), 4), "chance": round(1 / d[target].nunique(), 4)}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, f in zip(axes.flat, ["brightness", "contrast", "saturation", "sharpness", "green_frac", "border_std"]):
        for s in sorted(d.source.unique()):
            v = d.loc[d.source == s, f]
            ax.hist(np.log10(v + 1) if f == "sharpness" else v, bins=50, histtype="step", density=True, label=s)
        ax.set_title("log10 sharpness" if f == "sharpness" else f, fontsize=9)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout(), fig.savefig(out / "fig_feature_distributions_by_source.png", dpi=130), plt.close(fig)
    rep = {"crop_classes": cm.has.value_counts().to_dict(), "cross_source_near_pairs": cross,
           "cross_source_embedding": emb_cross, "separability": sep}
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    L = ["# Across datasets", "", "## Crop x disease (images per source)", "", md_table(cm.reset_index()), "",
         f"## Cross-source near-duplicates (pHash d<={a.near_d}; same-family pairs such as pv15~pv38 excluded)", "",
         json.dumps(cross, indent=1) if cross else "None.", "", "## Field images that look like lab images (embedding similarity)",
         "", json.dumps(emb_cross, indent=1) if emb_cross else "Not computed (run with --embed).", "",
         "## Separability from 12 image statistics (no leaf content)", "", json.dumps(sep, indent=1), ""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"  cross-source: done -> {out / 'REPORT.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, default=ROOT / "configs/datasets.yaml")
    ap.add_argument("--only", nargs="*", help="source ids (default: all enabled)")
    ap.add_argument("--taxonomy", type=Path, default=ROOT / "configs/taxonomy.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-d", type=int, default=4, help="largest pHash distance listed in dup_pairs.csv")
    ap.add_argument("--near-d", type=int, default=2, help="near-duplicate threshold for groups and leakage")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embed", action="store_true", help="DINOv2 embeddings for same-leaf leakage checks (GPU recommended)")
    ap.add_argument("--embed-group", type=float, default=0.95,
                    help="group images whose embedding similarity >= this for the proposed split (0 = off; calibrated by eye "
                         "on 4 Dec 2026: >= 0.95 = same leaf re-photographed on PlantVillage); sources with split_groups use those")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--refresh", action="store_true", help="recompute images.csv even if cached")
    ap.add_argument("--extra-split", nargs="*", default=[], help="source:name:manifest.csv (manifest needs relpath, split)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    srcs = yaml.safe_load(a.sources.read_text())["sources"]
    ids = a.only or [k for k, v in srcs.items() if v.get("enabled")]
    tax = load_taxonomy(a.taxonomy)
    extra = {}
    for e in a.extra_split:
        sid, name, path = e.split(":", 2)
        extra.setdefault(sid, []).append((name, path))
    frames, embs = [], {}
    for sid in ids:
        d = analyse_source(sid, srcs[sid], tax, a, extra.get(sid, []))
        frames.append(d)
        if a.embed and (a.out / sid / "emb.npy").exists():
            embs[sid] = np.load(a.out / sid / "emb.npy")
    if len(frames) > 1:
        analyse_cross(pd.concat(frames, ignore_index=True), embs, srcs, a)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
