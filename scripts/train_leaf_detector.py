#!/usr/bin/env python3
"""Train a class-agnostic leaf detector (one class: leaf) with torchvision (BSD-3; COCO-pretrained weights from
torchvision), on the set built by build_leaf_detection.py. Exports ONNX for the backend (backend/leaves.py).

Architectures:
  fasterrcnn_mobilenet_v3_large_fpn   ~19M params, ~75 MB fp32 (default: best accuracy per MB of the light ones)
  ssdlite320_mobilenet_v3_large       ~3.4M params, ~14 MB (smallest; head trained from scratch)
  fasterrcnn_resnet50_fpn_v2          ~43M params (accuracy reference, too big for the 512 MB server)

Writes runs/<run_id>/: config.json, metrics.json (AP50, AP50:95, recall at the serving threshold; val + test),
history.csv, best.pt, model.onnx (boxes, scores in input pixels; postprocessing + NMS inside), meta.json.

    set TORCH_HOME=path/to/weights/torch
    python scripts/train_leaf_detector.py --leaf-dir path/to/data/leaf_od --runs path/to/runs \
        --arch fasterrcnn_mobilenet_v3_large_fpn --epochs 24 --run-id leafdet-frcnn-mnv3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


class LeafSet(Dataset):
    def __init__(self, leaf_dir: Path, split: str, train: bool):
        imgs = pd.read_csv(leaf_dir / "images.csv", dtype={"image_id": str})
        boxes = pd.read_csv(leaf_dir / "boxes.csv", dtype={"image_id": str})
        self.imgs = imgs[imgs.split == split].reset_index(drop=True)
        self.boxes = {k: g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32) for k, g in boxes.groupby("image_id")}
        self.train = train

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        r = self.imgs.iloc[i]
        im = Image.open(r.path).convert("RGB")
        b = torch.tensor(self.boxes.get(r.image_id, np.zeros((0, 4), np.float32)))
        if self.train:
            if random.random() < 0.5:
                im = TF.hflip(im)
                w = im.width
                b = b[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
            im = TF.adjust_brightness(im, random.uniform(0.75, 1.25))
            im = TF.adjust_contrast(im, random.uniform(0.75, 1.25))
            im = TF.adjust_saturation(im, random.uniform(0.7, 1.3))
            im = TF.adjust_hue(im, random.uniform(-0.03, 0.03))
        t = {"boxes": b.reshape(-1, 4), "labels": torch.ones(len(b), dtype=torch.int64)}
        return TF.to_tensor(im), t, r.image_id


def collate(batch):
    return tuple(zip(*batch))


def build(arch: str, min_size: tuple[int, ...], max_size: int):
    from torchvision.models import detection as D
    if arch.startswith("fasterrcnn"):
        m = getattr(D, arch)(weights="DEFAULT", min_size=tuple(min_size), max_size=max_size,
                                             box_detections_per_img=50)
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
        return m
    if arch == "ssdlite320_mobilenet_v3_large":
        from torchvision.models import MobileNet_V3_Large_Weights
        return D.ssdlite320_mobilenet_v3_large(num_classes=2, weights_backbone=MobileNet_V3_Large_Weights.DEFAULT,
                                               detections_per_img=50, score_thresh=0.01)
    raise SystemExit(f"unknown arch {arch}")


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


def average_precision(preds: dict, gts: dict, thr: float) -> float:
    """one-class AP (all-point interpolation, as VOC2010+/COCO-style without the 101-point sampling)."""
    recs, n_gt = [], sum(len(g) for g in gts.values())
    for k, (b, s) in preds.items():
        g = gts.get(k, np.zeros((0, 4)))
        m = iou_matrix(b, g)
        used = set()
        for i in np.argsort(-s):
            j = int(m[i].argmax()) if m.shape[1] else -1
            ok = j >= 0 and m[i, j] >= thr and j not in used
            if ok:
                used.add(j)
            recs.append((s[i], ok))
    if not recs or not n_gt:
        return 0.0
    recs.sort(key=lambda x: -x[0])
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([not r[1] for r in recs])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.r_[0, rec]
    return float(np.sum((r[1:] - r[:-1]) * prec))


@torch.no_grad()
def evaluate(model, loader, device, serve_conf: float) -> dict:
    model.eval()
    preds, gts = {}, {}
    for ims, ts, ids in loader:
        out = model([i.to(device) for i in ims])
        for o, t, k in zip(out, ts, ids):
            preds[k] = (o["boxes"].cpu().numpy(), o["scores"].cpu().numpy())
            gts[k] = t["boxes"].numpy()
    ap50 = average_precision(preds, gts, 0.5)
    ap = np.mean([average_precision(preds, gts, t) for t in np.arange(0.5, 0.96, 0.05)])
    # recall / precision at the serving threshold (IoU 0.5)
    tp = fp = 0
    n_gt = sum(len(g) for g in gts.values())
    for k, (b, s) in preds.items():
        b = b[s >= serve_conf]
        m = iou_matrix(b, gts[k])
        used = set()
        for i in range(len(b)):
            j = int(m[i].argmax()) if m.shape[1] else -1
            if j >= 0 and m[i, j] >= 0.5 and j not in used:
                used.add(j); tp += 1
            else:
                fp += 1
    return {"AP50": round(ap50, 4), "AP50_95": round(float(ap), 4),
            f"recall@{serve_conf}": round(tp / n_gt, 4) if n_gt else 0.0,
            f"precision@{serve_conf}": round(tp / (tp + fp), 4) if tp + fp else 0.0}


class Export(torch.nn.Module):
    """ONNX wrapper: (3, H, W) float 0-1 -> boxes (N, 4), scores (N,)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m([x])[0]
        return o["boxes"], o["scores"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaf-dir", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arch", default="fasterrcnn_mobilenet_v3_large_fpn")
    ap.add_argument("--min-size", type=int, nargs="+", default=[640],
                    help="Faster R-CNN resize, shorter side; several = multi-scale training (one picked per batch), "
                         "evaluation and export use the LAST value")
    ap.add_argument("--max-size", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--serve-conf", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--export-only", action="store_true", help="only (re-)export ONNX from runs/<run_id>/best.pt")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = a.runs / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}
                                                | {"torchvision": torchvision.__version__}, indent=2))
    # workers only for training: on Windows every worker process loads its own torch (~0.5-1 GB commit each);
    # 9 Dec 2026, persistent workers on all three loaders exhausted memory ("bad allocation")
    dl = lambda s, tr: DataLoader(LeafSet(a.leaf_dir, s, tr), batch_size=a.batch if tr else 4, shuffle=tr,
                                  num_workers=a.workers if tr else 0, collate_fn=collate,
                                  persistent_workers=tr and a.workers > 0)
    if a.export_only:   # re-export a finished run (best.pt + metrics.json) without training
        model = build(a.arch, a.min_size, a.max_size)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
        res = json.loads((out / "metrics.json").read_text())
        export_onnx(model, out, a, res["test"], LeafSet(a.leaf_dir, "test", False))
        return
    tr, va, te = dl("train", True), dl("val", False), dl("test", False)
    model = build(a.arch, a.min_size, a.max_size).to(a.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    steps, warm = a.epochs * len(tr), min(500, len(tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=a.device == "cuda")
    hist, best, t0 = [], -1.0, time.time()
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for ims, ts, _ in tr:
            ims = [i.to(a.device) for i in ims]
            ts = [{k: v.to(a.device) for k, v in t.items()} for t in ts]
            with torch.autocast(a.device, enabled=a.device == "cuda"):
                loss = sum(model(ims, ts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss)
        v = evaluate(model, va, a.device, a.serve_conf)
        hist.append({"epoch": ep + 1, "loss": round(tot / len(tr), 4), **v, "min": round((time.time() - t0) / 60, 1)})
        print(json.dumps(hist[-1]), flush=True)
        if v["AP50"] > best:
            best = v["AP50"]
            torch.save(model.state_dict(), out / "best.pt")
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    model.load_state_dict(torch.load(out / "best.pt", map_location=a.device))
    res = {"val": evaluate(model, va, a.device, a.serve_conf), "test": evaluate(model, te, a.device, a.serve_conf),
           "train_minutes": round((time.time() - t0) / 60, 1), "best_val_AP50": best}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)

    export_onnx(model, out, a, res["test"], te.dataset)


def export_onnx(model, out: Path, a, test_metrics: dict, test_set: LeafSet):
    """ONNX export (CPU, dynamic H/W), then check it against torch on real test photos."""
    model = model.cpu().eval()
    wrap = Export(model).eval()
    x = torch.rand(3, 480, 640)
    torch.onnx.export(wrap, (x,), str(out / "model.onnx"), opset_version=17, input_names=["image"],
                      output_names=["boxes", "scores"], dynamic_axes={"image": {1: "h", 2: "w"}, "boxes": {0: "n"},
                                                                      "scores": {0: "n"}}, dynamo=False)
    wrap.eval()                                    # export restores the wrapper's (train) flag on some versions
    import onnxruntime as ort
    s = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    diffs, counts = [], []
    for i in range(min(5, len(test_set))):
        xb = test_set[i][0]
        ob, os_ = s.run(None, {"image": xb.numpy()})
        with torch.no_grad():
            tb, ts_ = wrap(xb)
        k_o, k_t = os_ >= a.serve_conf, (ts_ >= a.serve_conf).numpy()
        counts.append((int(k_o.sum()), int(k_t.sum())))
        if k_o.sum() == k_t.sum() and k_o.any():
            diffs.append(float(np.abs(ob[k_o] - tb.numpy()[k_t]).max()))
    meta = {"arch": a.arch, "input": "RGB float 0-1, CHW, any size (model resizes internally)",
            "min_size": a.min_size[-1], "train_min_sizes": a.min_size, "max_size": a.max_size, "conf": a.serve_conf, "iou": 0.5, "max_leaves": 12,
            "onnx_mb": round((out / "model.onnx").stat().st_size / 2**20, 1),
            "onnx_check": {"leaves_onnx_vs_torch": counts, "max_abs_box_diff_px": max(diffs) if diffs else None},
            "licence": "torchvision BSD-3-Clause; COCO-pretrained weights from torchvision; fine-tuned on PlantDoc "
                       "detection boxes (CC BY 4.0, Singh et al. 2020)", "test": test_metrics}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
