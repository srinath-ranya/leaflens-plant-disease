#!/usr/bin/env python3
"""SYNTHETIC test: mosaics of real test-split leaf crops, k diseased among n leaves of one crop.

PlantDoc photos almost never mix healthy and diseased leaves (2 of 514 test photos), so they cannot show whether a
few diseased leaves get picked out among healthy ones. These mosaics can, with an exact answer per leaf. They are
artificial (tiles on a plain background, no occlusion), so report them only as a controlled check, never as
field accuracy.

Only test-split crops are used (add_leaf_crops.py output), so no classifier or detector has trained on them.
Writes the same layout as build_leaf_detection.py (images/test/*.jpg, images.csv, boxes.csv), so
eval_leaf_pipeline.py --leaf-dir <out> scores it directly.

    python scripts/build_leaf_mosaics.py --crops-dir path/to/data/leaf_crops --out path/to/data/leaf_mosaics
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-crop", type=int, default=60, help="mosaics per crop")
    ap.add_argument("--grid", type=int, nargs=2, default=[3, 3], help="rows cols")
    ap.add_argument("--k", type=int, nargs="+", default=[0, 1, 2, 3], help="diseased leaves per mosaic (cycled)")
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--pad", type=float, default=0.15, help="context the crops were cut with (add_leaf_crops --pad)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    lc = pd.read_csv(a.crops_dir / "leaf_crops.csv")
    lc = lc[lc.split == "test"]
    rows_n, cols_n = a.grid
    n = rows_n * cols_n
    gap = a.tile // 8
    W, H = cols_n * (a.tile + gap) + gap, rows_n * (a.tile + gap) + gap
    inner = a.pad / (1 + 2 * a.pad)                    # leaf box inside a crop tile
    (a.out / "images/test").mkdir(parents=True, exist_ok=True)
    img_rows, box_rows, idx = [], [], 0
    for crop, g in lc.groupby("crop"):
        sick, healthy = g[g.disease != "healthy"], g[g.disease == "healthy"]
        if sick.empty or healthy.empty:
            continue
        for t in range(a.per_crop):
            k = a.k[t % len(a.k)]
            if k > len(sick) or n - k > len(healthy):
                continue
            pick = pd.concat([sick.sample(k, random_state=rng.randrange(1 << 30)),
                              healthy.sample(n - k, random_state=rng.randrange(1 << 30))])
            pick = pick.sample(frac=1, random_state=rng.randrange(1 << 30))
            canvas = Image.new("RGB", (W, H), (96, 104, 88))
            iid = f"m{idx:05d}"
            for j, r in enumerate(pick.itertuples()):
                s = int(a.tile * rng.uniform(0.8, 1.0))      # a little size jitter
                x0 = gap + (j % cols_n) * (a.tile + gap) + rng.randint(0, a.tile - s)
                y0 = gap + (j // cols_n) * (a.tile + gap) + rng.randint(0, a.tile - s)
                canvas.paste(Image.open(a.crops_dir / r.relpath).convert("RGB").resize((s, s), Image.BICUBIC), (x0, y0))
                box_rows.append({"image_id": iid, "split": "test", "x1": x0 + inner * s, "y1": y0 + inner * s,
                                 "x2": x0 + (1 - inner) * s, "y2": y0 + (1 - inner) * s,
                                 "source_class": r.source_class, "crop": r.crop, "disease": r.disease,
                                 "label": r.label, "crop_file": r.relpath})
            p = a.out / "images/test" / f"{iid}.jpg"
            canvas.save(p, quality=92)
            img_rows.append({"image_id": iid, "split": "test", "path": str(p), "width": W, "height": H,
                             "n_boxes": n, "crop": crop, "k_diseased": k})
            idx += 1
    pd.DataFrame(img_rows).to_csv(a.out / "images.csv", index=False)
    pd.DataFrame(box_rows).to_csv(a.out / "boxes.csv", index=False)
    print(f"{idx} mosaics, {len(box_rows)} leaves -> {a.out}")
    print(pd.DataFrame(img_rows).groupby(["crop", "k_diseased"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
