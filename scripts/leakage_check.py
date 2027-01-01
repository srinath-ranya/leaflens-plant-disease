#!/usr/bin/env python3
"""Measure train→test leakage in a manifest: for every test image, how close is the nearest training image?

    python scripts/leakage_check.py --manifest data/pv38_none/manifest.csv
    python scripts/leakage_check.py --manifest data/pv38_none/manifest.csv --view   # also saves 24 example pairs

Writes next to the manifest:
  leakage.json       share of test images with a training image within pHash distance d (d = 0..max), overall and per class
  leakage_pairs.csv  each test image, its nearest training image and the distance
This is the key number for the duplicate study: if many test images have a near-copy in training,
the reported test accuracy is partly memorisation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--max-d", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--view", action="store_true", help="save side-by-side examples of the closest pairs")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    df = df[df.keep == 1]
    tr, te = df[df.split == "train"], df[df.split == a.test_split]
    trh = np.array([int(h, 16) for h in tr.phash], dtype=np.uint64)
    teh = np.array([int(h, 16) for h in te.phash], dtype=np.uint64)
    best_d = np.empty(len(te), dtype=np.int64)
    best_i = np.empty(len(te), dtype=np.int64)
    for s in range(0, len(te), a.chunk):
        d = popcount(teh[s:s + a.chunk, None] ^ trh[None, :])
        best_i[s:s + a.chunk] = d.argmin(1)
        best_d[s:s + a.chunk] = d.min(1)

    pairs = pd.DataFrame({"test_path": te.path.values, "test_label": te.label.values,
                          "train_path": tr.path.values[best_i], "train_label": tr.label.values[best_i],
                          "distance": best_d})
    pairs["same_label"] = pairs.test_label == pairs.train_label
    out = a.manifest.parent
    pairs.sort_values("distance").to_csv(out / "leakage_pairs.csv", index=False)

    curve = {d: float((best_d <= d).mean()) for d in range(a.max_d + 1)}
    per_class = (pairs.assign(leak=pairs.distance <= 3).groupby("test_label").leak.mean().round(4).to_dict())
    res = {"manifest": str(a.manifest), "n_train": int(len(tr)), "n_test": int(len(te)),
           "share_test_with_train_within_d": curve,
           "share_within_3_with_different_label": float(((best_d <= 3) & ~pairs.same_label.values).mean()),
           "per_class_share_within_3": per_class}
    (out / "leakage.json").write_text(json.dumps(res, indent=2))
    print(f"test={len(te)} train={len(tr)}")
    for d in (0, 1, 2, 3, 6, 10):
        if d <= a.max_d:
            print(f"  test images with a training image within distance {d:2d}: {curve[d]*100:6.2f}%")
    print(f"  near-copies (d<=3) whose labels disagree (label noise): {res['share_within_3_with_different_label']*100:.2f}%")

    if a.view:
        from PIL import Image
        v = out / "leakage_examples"; v.mkdir(exist_ok=True)
        for k, r in enumerate(pairs.sort_values("distance").head(24).itertuples()):
            a_, b_ = Image.open(r.test_path).convert("RGB"), Image.open(r.train_path).convert("RGB")
            a_.thumbnail((256, 256)); b_.thumbnail((256, 256))
            canvas = Image.new("RGB", (a_.width + b_.width + 8, max(a_.height, b_.height)), "white")
            canvas.paste(a_, (0, 0)); canvas.paste(b_, (a_.width + 8, 0))
            canvas.save(v / f"{k:02d}_d{r.distance}_{r.test_label}.jpg")
        print(f"  examples saved to {v}")


if __name__ == "__main__":
    main()
