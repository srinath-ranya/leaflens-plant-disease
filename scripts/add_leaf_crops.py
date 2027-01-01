#!/usr/bin/env python3
"""Leaf crops from the PlantDoc detection boxes, as an extra training source for the classifiers.

1. --leaf-dir given: cut every labelled box (square, --pad context each side, longest side --size px) into
   --crops-dir/<split>/<image_id>_<k>.jpg and write --crops-dir/leaf_crops.csv. Splits come from
   build_leaf_detection.py, i.e. the photo's split in the combined manifest, so no leaf of a test photo is trained on.
2. --manifest-in given: append the crops to that manifest as source 'plantdoc_leaf' (domain field) and write
   --manifest-out. train.py then reports test scores for 'plantdoc_leaf' separately (by_source).

    python scripts/add_leaf_crops.py --leaf-dir path/to/data/leaf_od --crops-dir path/to/data/leaf_crops
    python scripts/add_leaf_crops.py --crops-dir /kaggle/input/.../leaf_crops \
        --manifest-in data/pv38lg_pd_paddy_cotton/manifest.csv --manifest-out data/pvall_leaf/manifest.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

LICENCE = "CC BY 4.0 (PlantDoc detection release, Singh et al. 2020)"


def cut(leaf_dir: Path, crops_dir: Path, pad: float, size: int) -> pd.DataFrame:
    imgs = pd.read_csv(leaf_dir / "images.csv", dtype={"image_id": str}).set_index("image_id")
    boxes = pd.read_csv(leaf_dir / "boxes.csv", dtype={"image_id": str}).dropna(subset=["label"])
    rows = []
    for iid, bx in boxes.groupby("image_id"):
        im = Image.open(imgs.loc[iid, "path"]).convert("RGB")
        for k, b in enumerate(bx.itertuples()):
            cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
            side = max(b.x2 - b.x1, b.y2 - b.y1) * (1 + 2 * pad)
            l, t = round(cx - side / 2), round(cy - side / 2)
            c = im.crop((l, t, l + round(side), t + round(side)))
            if max(c.size) > size:
                c = c.resize((size, size), Image.BICUBIC)
            rel = f"{b.split}/{iid}_{k}.jpg"
            (crops_dir / b.split).mkdir(parents=True, exist_ok=True)
            c.save(crops_dir / rel, quality=92)
            rows.append({"relpath": rel, "image_id": iid, "box": k, "split": b.split, "crop": b.crop,
                         "disease": b.disease, "label": b.label, "source_class": b.source_class,
                         "box_px": round(max(b.x2 - b.x1, b.y2 - b.y1))})
    df = pd.DataFrame(rows)
    df.to_csv(crops_dir / "leaf_crops.csv", index=False)
    print(f"{len(df)} crops -> {crops_dir}\n{df.split.value_counts().to_string()}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-dir", type=Path, required=True)
    ap.add_argument("--leaf-dir", type=Path, help="build the crops from this build_leaf_detection.py output")
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--manifest-in", type=Path)
    ap.add_argument("--manifest-out", type=Path)
    ap.add_argument("--min-box", type=int, default=0, help="drop crops whose box was smaller than this (px)")
    a = ap.parse_args()

    if a.leaf_dir:
        cut(a.leaf_dir, a.crops_dir, a.pad, a.size)
    if a.manifest_in:
        lc = pd.read_csv(a.crops_dir / "leaf_crops.csv")
        lc = lc[lc.box_px >= a.min_box]
        man = pd.read_csv(a.manifest_in)
        start = int(man.dup_group.min()) - 1 if "dup_group" in man else -1
        add = pd.DataFrame({
            "path": [str((a.crops_dir / r).resolve()) for r in lc.relpath],
            "relpath": "plantdoc_leaf/" + lc.relpath, "crop": lc.crop, "disease": lc.disease, "label": lc.label,
            "source": "plantdoc_leaf", "domain": "field", "licence": LICENCE, "phash": "",
            # leaves of one photo share a group (they are near-duplicates in context)
            "dup_group": start - lc.image_id.astype("category").cat.codes.to_numpy().astype("int64"),
            "keep": 1, "split": lc.split, "source_label": lc.source_class})
        unknown = set(add.label) - set(man.label)
        if unknown:
            raise SystemExit(f"labels not in the manifest: {sorted(unknown)}")
        out = pd.concat([man, add], ignore_index=True)
        a.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.manifest_out, index=False)
        print(f"manifest: {len(man)} + {len(add)} leaf crops -> {a.manifest_out}")
        print(add.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
