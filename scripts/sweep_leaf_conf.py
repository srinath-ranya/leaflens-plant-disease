#!/usr/bin/env python3
"""Leaf detector: recall / precision / leaves per photo at each confidence threshold (no classifier).

Runs the served ONNX detector (backend/leaves.py) once per photo at the lowest threshold, then filters.
--match iou: IoU >= 0.5 with a true leaf box; --match center: detection centre inside the true box grown by
--center-grow (mosaics, whose leaf boxes are approximate).

    python scripts/sweep_leaf_conf.py --leaf-dir path/to/data/leaf_od --detector path/to/runs/leafdet-frcnn-mnv3 \
        --out path/to/analysis/leaf_conf/real.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_leaf_pipeline import iou  # noqa: E402
from leaves import LeafFinder  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaf-dir", type=Path, required=True)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--confs", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--match", choices=["iou", "center"], default="iou")
    ap.add_argument("--center-grow", type=float, default=0.15)
    ap.add_argument("--max-leaves", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    det = LeafFinder(a.detector)
    imgs = pd.read_csv(a.leaf_dir / "images.csv", dtype={"image_id": str})
    boxes = pd.read_csv(a.leaf_dir / "boxes.csv", dtype={"image_id": str})
    imgs, boxes = imgs[imgs.split == a.split], boxes[boxes.split == a.split]
    imgs = imgs[imgs.image_id.isin(boxes.image_id)]
    lo = min(a.confs)
    found = {r.image_id: det.find(Image.open(r.path).convert("RGB"), conf=lo, max_leaves=a.max_leaves)
             for r in imgs.itertuples()}
    rows = []
    for c in a.confs:
        tp = fp = 0
        for k, dets in found.items():
            dets = [d for d in dets if d[4] >= c]
            used = set()
            for g in boxes[boxes.image_id == k].itertuples():
                gb = (g.x1, g.y1, g.x2, g.y2)
                gw, gh = g.x2 - g.x1, g.y2 - g.y1
                best, bi = 0.0, None
                for j, d in enumerate(dets):
                    if j in used:
                        continue
                    v = iou(gb, d[:4])
                    if a.match == "center":
                        cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
                        ok = (g.x1 - a.center_grow * gw <= cx <= g.x2 + a.center_grow * gw and
                              g.y1 - a.center_grow * gh <= cy <= g.y2 + a.center_grow * gh)
                        v = v + 1 if ok else 0.0
                    if v > best:
                        best, bi = v, j
                if bi is not None and best >= (0.5 if a.match == "iou" else 1.0):
                    used.add(bi)
                    tp += 1
            fp += len(dets) - len(used)
        n = len(boxes)
        rows.append({"conf": c, "recall": round(tp / n, 4), "precision": round(tp / (tp + fp), 4) if tp + fp else 0,
                     "f1": round(2 * tp / (n + tp + fp), 4), "dets_per_photo": round((tp + fp) / len(found), 2),
                     "true_per_photo": round(n / len(found), 2)})
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
