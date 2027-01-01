#!/usr/bin/env python3
"""Does classifying each leaf separately beat classifying the whole field photo? (no training)

Uses the hand-drawn leaf boxes of the PlantDoc detection set (build_leaf_detection.py) and the exported app models
(registry/<id>/model.onnx, exactly the app's preprocessing via backend/inference.py).

For every photo in --split:
  whole : one prediction for the whole photo, given to every leaf in it (what the app does today)
  leaf  : one prediction per leaf crop (box grown to a square with --pad context on each side)
Scored per leaf against the box's own label:
  acc           exact 52-class label
  crop_acc      crop right
  diseased_*    healthy vs diseased: precision / recall / F1 for "diseased" (is the right leaf flagged?)
  photo-level   does the photo contain any diseased leaf (any-leaf rule vs whole-photo prediction)
Outputs --out/<model>/leaves.csv (one row per leaf and variant) and --out/summary.json.

    python scripts/eval_leaf_crops.py --leaf-dir path/to/data/leaf_od --registry path/to/registry \
        --models effb0-combined convnext-combined --out path/to/analysis/leaf_crops
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from inference import Model  # noqa: E402


def square_crop(im: Image.Image, box, pad: float) -> Image.Image:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    l, t = round(cx - side / 2), round(cy - side / 2)
    return im.crop((l, t, l + round(side), t + round(side)))   # outside the photo -> black, like letterboxing


def probs(m: Model, im: Image.Image) -> tuple[np.ndarray, float]:
    """calibrated probabilities, as in the app (temperature for predicted crop x lab/field)."""
    _, logits, _, p_field, _, _ = m._forward(im)
    T = m.temperature(m.crops[int(logits.argmax())], p_field > 0.5)
    z = logits / T
    p = np.exp(z - z.max())
    return p / p.sum(), p_field


def prf(pred: np.ndarray, true: np.ndarray) -> dict:
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaf-dir", type=Path, required=True)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["effb0-combined", "convnext-combined"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--pads", nargs="+", type=float, default=[0.0, 0.15, 0.35])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    imgs = pd.read_csv(a.leaf_dir / "images.csv", dtype={"image_id": str})
    boxes = pd.read_csv(a.leaf_dir / "boxes.csv", dtype={"image_id": str})
    imgs, boxes = imgs[imgs.split == a.split], boxes[boxes.split == a.split].dropna(subset=["label"])
    print(f"{a.split}: {len(imgs)} photos, {len(boxes)} leaves")
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mid in a.models:
        m = Model(a.registry / mid)
        lab = {l: i for i, l in enumerate(m.labels)}
        rows, t0 = [], time.time()
        for r in imgs.itertuples():
            bx = boxes[boxes.image_id == r.image_id]
            if bx.empty:
                continue
            im = Image.open(r.path).convert("RGB")
            pw, fw = probs(m, im)
            for b in bx.itertuples():
                base = {"image_id": r.image_id, "true": b.label, "true_crop": b.crop,
                        "true_diseased": b.disease != "healthy", "known": b.label in lab}
                rows.append(base | {"variant": "whole", "pred": m.labels[int(pw.argmax())], "conf": float(pw.max()),
                                    "field_prob": fw})
                for pad in a.pads:
                    pl, fl = probs(m, square_crop(im, (b.x1, b.y1, b.x2, b.y2), pad))
                    rows.append(base | {"variant": f"leaf_pad{pad:g}", "pred": m.labels[int(pl.argmax())],
                                        "conf": float(pl.max()), "field_prob": fl})
        df = pd.DataFrame(rows)
        df["pred_crop"] = df.pred.str.split("__").str[0]
        df["pred_diseased"] = ~df.pred.str.endswith("__healthy")
        (a.out / mid).mkdir(exist_ok=True)
        df.to_csv(a.out / mid / "leaves.csv", index=False)
        res = {"seconds": round(time.time() - t0)}
        for v, g in df.groupby("variant"):
            k = g[g.known]
            per_photo = g.groupby("image_id").agg(t=("true_diseased", "any"), p=("pred_diseased", "any"))
            res[v] = {"n_leaves": len(k), "acc": round(float((k.pred == k.true).mean()), 4),
                      "crop_acc": round(float((k.pred_crop == k.true_crop).mean()), 4),
                      "diseased": prf(k.pred_diseased.to_numpy(), k.true_diseased.to_numpy()),
                      "photo_any_diseased": prf(per_photo.p.to_numpy(), per_photo.t.to_numpy()),
                      "mean_conf": round(float(g.conf.mean()), 4)}
        summary[mid] = res
        print(mid, json.dumps(res, indent=1), flush=True)
        m.unload()
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
