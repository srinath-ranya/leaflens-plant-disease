#!/usr/bin/env python3
"""End-to-end per-leaf diagnosis: leaf detector -> square crop per detected leaf -> classifier. Scored per true leaf.

A true leaf counts as found when a detection overlaps it with IoU >= --iou (greedy, highest confidence first).
  det_recall / det_precision   leaves found / detections that are real leaves
  e2e_acc                      true leaves found AND given the right 52-class label (missed leaves count as wrong)
  diseased flag                per true leaf: flagged = found and predicted diseased; false alarms = unmatched
                               detections predicted diseased (counted in precision)
  photo_any_diseased           does the photo contain a diseased leaf (any detected leaf predicted diseased)
Also scores the whole-photo prediction the same way, as the baseline.

The detector runs exactly as served: backend/leaves.py on the exported ONNX (folder with model.onnx + meta.json).
    python scripts/eval_leaf_pipeline.py --leaf-dir path/to/data/leaf_od \
        --detector path/to/runs/leafdet-frcnn-mnv3 --registry path/to/registry \
        --models effb0-combined --out path/to/analysis/leaf_pipeline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_leaf_crops import prf, probs, square_crop  # noqa: E402
from inference import Model  # noqa: E402
from leaves import LeafFinder  # noqa: E402


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaf-dir", type=Path, required=True)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["effb0-combined"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=None, help="default: the detector's meta.json conf")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--match", choices=["iou", "center"], default="iou",
                    help="center: a detection finds a true leaf when its centre lies inside the leaf box grown by "
                         "--center-grow on each side (mosaics: the tile; their leaf boxes are only approximate)")
    ap.add_argument("--center-grow", type=float, default=0.15)
    ap.add_argument("--pad", type=float, default=0.35)
    ap.add_argument("--cover", type=float, default=None,
                    help="duplicate-box filter (backend/leaves.py dedup); default: meta dedup_cover or 0.6; 1 = off")
    ap.add_argument("--max-leaves", type=int, default=20, help="classify at most this many detections per photo")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    det = LeafFinder(a.detector)
    a.conf = det.meta.get("conf", 0.5) if a.conf is None else a.conf
    imgs = pd.read_csv(a.leaf_dir / "images.csv", dtype={"image_id": str})
    boxes = pd.read_csv(a.leaf_dir / "boxes.csv", dtype={"image_id": str}).dropna(subset=["label"])
    imgs, boxes = imgs[imgs.split == a.split], boxes[boxes.split == a.split]
    imgs = imgs[imgs.image_id.isin(boxes.image_id)]

    # detections once, shared by all classifiers
    dets = {}
    for r in imgs.itertuples():
        found = det.find(Image.open(r.path).convert("RGB"), conf=a.conf, max_leaves=a.max_leaves,
                         cover=a.cover)
        dets[r.image_id] = [(f[:4], f[4]) for f in found]
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"n_photos": len(imgs), "n_true_leaves": len(boxes), "conf": a.conf, "cover": a.cover, "pad": a.pad, "match": a.match}

    for mid in a.models:
        m = Model(a.registry / mid)
        rows, fa_rows = [], []
        for r in imgs.itertuples():
            im = Image.open(r.path).convert("RGB")
            pw, _ = probs(m, im)
            whole = m.labels[int(pw.argmax())]
            gts = list(boxes[boxes.image_id == r.image_id].itertuples())
            preds = []
            for bb, cf in dets[r.image_id]:
                p, _ = probs(m, square_crop(im, bb, a.pad))
                preds.append((bb, cf, m.labels[int(p.argmax())], float(p.max())))
            used = set()
            for g in gts:
                gb = (g.x1, g.y1, g.x2, g.y2)
                best, bi = 0.0, None
                gw, gh = g.x2 - g.x1, g.y2 - g.y1
                tile = (g.x1 - a.center_grow * gw, g.y1 - a.center_grow * gh,
                        g.x2 + a.center_grow * gw, g.y2 + a.center_grow * gh)
                for j, (bb, *_rest) in enumerate(preds):
                    if j in used:
                        continue
                    v = iou(gb, bb)
                    if a.match == "center":
                        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                        inside = tile[0] <= cx <= tile[2] and tile[1] <= cy <= tile[3]
                        v = v + 1.0 if inside else 0.0          # inside beats outside; IoU breaks ties
                    if v > best:
                        best, bi = v, j
                hit = bi is not None and (best >= a.iou if a.match == "iou" else best >= 1.0)
                if hit:
                    used.add(bi)
                rows.append({"image_id": r.image_id, "true": g.label, "true_diseased": g.disease != "healthy",
                             "found": hit, "iou": round(best, 3), "pred": preds[bi][2] if hit else None,
                             "whole": whole})
            for j, (bb, cf, lab, pc) in enumerate(preds):
                if j not in used:
                    fa_rows.append({"image_id": r.image_id, "pred": lab, "det_conf": cf,
                                    "pred_diseased": not lab.endswith("__healthy")})
        df, fa = pd.DataFrame(rows), pd.DataFrame(fa_rows, columns=["image_id", "pred", "det_conf", "pred_diseased"])
        df["pred_diseased"] = df.pred.notna() & ~df.pred.fillna("x__healthy").str.endswith("__healthy")
        df["whole_diseased"] = ~df.whole.str.endswith("__healthy")
        (a.out / mid).mkdir(exist_ok=True)
        df.to_csv(a.out / mid / "true_leaves.csv", index=False)
        fa.to_csv(a.out / mid / "unmatched_detections.csv", index=False)
        n_det = int(df.found.sum()) + len(fa)
        # diseased flag with false alarms: append unmatched detections as (true healthy/background, predicted x)
        flag_p = np.r_[df.pred_diseased.to_numpy(), fa.pred_diseased.to_numpy().astype(bool)]
        flag_t = np.r_[df.true_diseased.to_numpy(), np.zeros(len(fa), bool)]
        photo = df.groupby("image_id").agg(t=("true_diseased", "any"), w=("whole_diseased", "first"))
        anyp = pd.concat([df[["image_id", "pred_diseased"]], fa[["image_id", "pred_diseased"]]]) \
            .groupby("image_id").pred_diseased.any()
        photo["l"] = anyp.reindex(photo.index).fillna(False).astype(bool)
        summary[mid] = {
            "det_recall": round(float(df.found.mean()), 4),
            "det_precision": round(int(df.found.sum()) / n_det, 4) if n_det else 0.0,
            "e2e_acc": round(float((df.pred == df.true).mean()), 4),
            "acc_on_found": round(float((df[df.found].pred == df[df.found].true).mean()), 4),
            "whole_acc": round(float((df.whole == df.true).mean()), 4),
            "diseased_leaf_flag": prf(flag_p, flag_t),
            "diseased_leaf_flag_whole": prf(df.whole_diseased.to_numpy(), df.true_diseased.to_numpy()),
            "photo_any_diseased_leaf": prf(photo.l.to_numpy(), photo.t.to_numpy()),
            "photo_any_diseased_whole": prf(photo.w.to_numpy(), photo.t.to_numpy()),
            "mean_detections_per_photo": round(n_det / len(imgs), 2),
        }
        print(mid, json.dumps(summary[mid], indent=1), flush=True)
        m.unload()
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
