#!/usr/bin/env python3
"""Build the per-leaf detection set from the PlantDoc object-detection release (leaf boxes + disease labels).

Source: github.com/pratikkayal/PlantDoc-Object-Detection-Dataset (CC BY 4.0; Singh et al., CoDS-COMAD 2020).
183 file names there contain characters Windows forbids ('?', ':', ...); extract with safe names first
(name_map.csv keeps the originals). Each image is paired with the VOC XML of the same stem.

Leakage control: every photo inherits the split (train/val/test) of the same photo in the combined
classification manifest, matched by pHash (<= --max-dist bits). So a leaf from a photo the classifiers trained on
never lands in the leaf test set. Unmatched photos get a seeded random split. Duplicate photos inside the
detection release (pHash) are grouped and kept in one split.

Writes to --out:
  images/{train,val,test}/<id>.jpg   longest side <= --max-side (boxes rescaled)
  labels/{train,val,test}/<id>.txt   normalised cx cy w h per box, one class: leaf (kept for any detector)
  boxes.csv                          one row per box: image id, split, box in pixels of the written image,
                                     PlantDoc class, mapped crop / disease / label (our 52-class taxonomy)
  images.csv, data.yaml, report.json

    python scripts/build_leaf_detection.py \
        --od-root path/to/datasets/plantdoc_od \
        --manifest path/to/data/pv38lg_pd_paddy_cotton/manifest.csv \
        --out path/to/data/leaf_od
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import group_duplicates, hash_one, load_taxonomy, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_voc(xml: Path) -> tuple[tuple[int, int], list[dict]]:
    r = ET.parse(xml).getroot()
    size = r.find("size")
    wh = (int(float(size.findtext("width") or 0)), int(float(size.findtext("height") or 0))) if size is not None else (0, 0)
    boxes = []
    for o in r.iter("object"):
        b = o.find("bndbox")
        if b is None:
            continue
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append({"cls": (o.findtext("name") or "").strip(), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return wh, boxes


def pairs(od_root: Path) -> list[tuple[str, Path, Path]]:
    out = []
    for folder in ("TRAIN", "TEST"):
        d = od_root / folder
        xmls = {p.stem: p for p in d.glob("*.xml")}
        for p in sorted(d.iterdir()):
            # some images have no usable extension (URL-style names), so take every non-XML file
            if not p.is_file() or p.suffix.lower() == ".xml":
                continue
            x = xmls.get(p.stem) or xmls.get(p.name)
            if x is not None:
                out.append((folder.lower(), p, x))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--od-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="combined classification manifest (has phash, split)")
    ap.add_argument("--taxonomy", type=Path, default=ROOT / "configs/taxonomy.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-dist", type=int, default=6, help="pHash bits for 'same photo'")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    tax = load_taxonomy(a.taxonomy)
    found = pairs(a.od_root)
    print(f"{len(found)} image/xml pairs")

    # --- hash every detection photo ---
    hashes = [hash_one(str(p)) for _, p, _ in found]
    keep = [i for i, (m, h) in enumerate(hashes) if h]
    found = [found[i] for i in keep]
    hashes = [hashes[i] for i in keep]
    md5s, phs = [h[0] for h in hashes], [h[1] for h in hashes]
    groups = group_duplicates(phs, md5s, a.max_dist)

    # --- match to the classification manifest (PlantDoc rows) ---
    man = pd.read_csv(a.manifest, usecols=["phash", "split", "source"], dtype=str)
    man = man[man.source == "plantdoc"].dropna(subset=["phash"])
    mvals = np.array([int(h, 16) for h in man.phash], dtype=np.uint64)
    msplit = man.split.to_numpy()

    def popcount(x: np.ndarray) -> np.ndarray:
        x = x.copy()
        c = np.zeros(x.shape, dtype=np.int64)
        while x.any():
            c += (x & np.uint64(1)).astype(np.int64)
            x >>= np.uint64(1)
        return c

    matched_split, match_dist = [], []
    for h in phs:
        d = popcount(mvals ^ np.uint64(int(h, 16)))
        j = int(d.argmin())
        if d[j] <= a.max_dist:
            # several manifest rows can match (duplicates); the strictest split wins: test > val > train
            hits = set(msplit[d <= a.max_dist])
            matched_split.append("test" if "test" in hits else "val" if "val" in hits else "train")
        else:
            matched_split.append(None)
        match_dist.append(int(d[j]))

    # --- one split per duplicate group: matched photos decide; otherwise seeded random ---
    rng = random.Random(a.seed)
    split_of_group: dict[int, str] = {}
    order = {"test": 2, "val": 1, "train": 0}
    for g, s in zip(groups, matched_split):
        if s and (g not in split_of_group or order[s] > order[split_of_group[g]]):
            split_of_group[g] = s
    for g in sorted(set(groups)):
        if g not in split_of_group:
            r = rng.random()
            split_of_group[g] = "test" if r < a.test else "val" if r < a.test + a.val else "train"

    # --- write images + labels ---
    img_rows, box_rows = [], []
    for k in ("images", "labels"):
        for s in ("train", "val", "test"):
            (a.out / k / s).mkdir(parents=True, exist_ok=True)
    unmapped: dict[str, int] = {}
    for i, ((folder, ip, xp), g) in enumerate(zip(found, groups)):
        s = split_of_group[g]
        iid = f"{i:05d}"
        (xw, xh), boxes = read_voc(xp)
        with Image.open(ip) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            W, H = im.size
            # boxes are in the XML's own size frame; it occasionally disagrees with the real image size
            sx, sy = (W / xw if xw else 1.0), (H / xh if xh else 1.0)
            f = min(1.0, a.max_side / max(W, H))
            if f < 1:
                im = im.resize((round(W * f), round(H * f)), Image.BICUBIC)
            w, h = im.size
            im.save(a.out / "images" / s / f"{iid}.jpg", quality=92)
        lines = []
        for b in boxes:
            x1 = max(0.0, min(w, b["x1"] * sx * f)); x2 = max(0.0, min(w, b["x2"] * sx * f))
            y1 = max(0.0, min(h, b["y1"] * sy * f)); y2 = max(0.0, min(h, b["y2"] * sy * f))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            hit = tax.get(("plantdoc", norm(b["cls"]))) or tax.get(("*", norm(b["cls"])))
            if not hit:
                unmapped[b["cls"]] = unmapped.get(b["cls"], 0) + 1
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            box_rows.append({"image_id": iid, "split": s, "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1),
                             "y2": round(y2, 1), "source_class": b["cls"],
                             "crop": hit[0] if hit else None, "disease": hit[1] if hit else None,
                             "label": f"{hit[0]}__{hit[1]}" if hit else None})
        (a.out / "labels" / s / f"{iid}.txt").write_text("\n".join(lines))
        img_rows.append({"image_id": iid, "split": s, "path": str(a.out / "images" / s / f"{iid}.jpg"),
                         "orig_folder": folder, "orig_file": ip.name, "width": w, "height": h,
                         "n_boxes": len(lines), "phash": phs[i], "dup_group": int(g),
                         "manifest_split": matched_split[i], "manifest_dist": match_dist[i]})

    imgs, boxes = pd.DataFrame(img_rows), pd.DataFrame(box_rows)
    imgs.to_csv(a.out / "images.csv", index=False)
    boxes.to_csv(a.out / "boxes.csv", index=False)
    (a.out / "data.yaml").write_text(
        f"path: {a.out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: leaf\n")
    rep = {
        "pairs": len(found), "images": len(imgs), "boxes": len(boxes),
        "images_per_split": imgs.split.value_counts().to_dict(),
        "boxes_per_split": boxes.split.value_counts().to_dict(),
        "matched_to_manifest": int(imgs.manifest_split.notna().sum()),
        "matched_split_counts": imgs.manifest_split.value_counts().to_dict(),
        "official_folder_vs_split": pd.crosstab(imgs.orig_folder, imgs.split).to_dict(),
        "dup_groups_with_2plus": int((imgs.dup_group.value_counts() > 1).sum()),
        "unmapped_classes": unmapped,
        "boxes_per_label": boxes.label.value_counts().to_dict(),
    }
    (a.out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "boxes_per_label"}, indent=2))


if __name__ == "__main__":
    main()
