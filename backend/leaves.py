"""Leaf finder for field photos: a one-class torchvision detector (BSD-3) exported to ONNX by
scripts/train_leaf_detector.py, run with onnxruntime. The ONNX graph does its own resizing and NMS:
input (3, H, W) RGB 0-1 -> boxes (N, 4) in input pixels, scores (N,).

    finder = LeafFinder(Path("registry/leaf-detector"))     # folder with model.onnx + meta.json
    boxes = finder.find(pil_image)      # [(x1, y1, x2, y2, score), ...] in pixels of the original photo
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


class LeafFinder:
    def __init__(self, folder: Path):
        self.folder = folder
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self._sess: ort.InferenceSession | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._sess is not None

    def unload(self):
        self._sess = None

    def sess(self) -> ort.InferenceSession:
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    so.enable_cpu_mem_arena = False
                    if os.getenv("ORT_DISABLE_PREPACK", "1") == "1":
                        so.add_session_config_entry("session.disable_prepacking", "1")
                    self._sess = ort.InferenceSession(str(self.folder / "model.onnx"), so,
                                                      providers=["CPUExecutionProvider"])
        return self._sess

    def info(self) -> dict:
        t = self.meta.get("test", {})
        return {"arch": self.meta.get("arch"), "onnx_mb": self.meta.get("onnx_mb"), "conf": self.meta.get("conf"),
                "max_leaves": self.meta.get("max_leaves", 12), "test_recall": t.get(f"recall@{self.meta.get('conf')}"),
                "test_precision": t.get(f"precision@{self.meta.get('conf')}"), "test_ap50": t.get("AP50"),
                "loaded": self.loaded}

    def find(self, im: Image.Image, conf: float | None = None, max_leaves: int | None = None,
             cover: float | None = None) -> list[tuple[float, float, float, float, float]]:
        """`cover`: drop a box when this share of its area (or of the stronger box's) lies inside a stronger kept box.
        The graph's NMS uses IoU only, so a small box nested in a big one (two boxes on one leaf) survived it."""
        conf = self.meta.get("conf", 0.5) if conf is None else conf
        max_leaves = self.meta.get("max_leaves", 12) if max_leaves is None else max_leaves
        cover = self.meta.get("dedup_cover", 0.6) if cover is None else cover
        # shrink big photos before the graph sees them (the graph would resize anyway; this saves memory)
        W, H = im.size
        cap = int(self.meta.get("max_size", 960))
        f = min(1.0, cap / max(W, H))
        small = im.resize((round(W * f), round(H * f)), Image.BILINEAR) if f < 1 else im
        x = np.asarray(small.convert("RGB"), np.float32).transpose(2, 0, 1) / 255.0
        boxes, scores = self.sess().run(None, {"image": x})
        order = np.argsort(-scores)
        order = order[scores[order] >= conf]
        keep = dedup(boxes[order], cover) if cover < 1 else list(range(len(order)))
        keep = order[keep][:max_leaves]
        return [(float(b[0] / f), float(b[1] / f), float(b[2] / f), float(b[3] / f), float(scores[i]))
                for i, b in zip(keep, boxes[keep])]


def dedup(boxes: np.ndarray, cover: float) -> list[int]:
    """greedy, boxes sorted by score (best first): keep a box unless `cover` of the smaller of it and a kept box
    lies in their overlap. Returns indices into `boxes`."""
    area = np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)
    kept: list[int] = []
    for i, b in enumerate(boxes):
        dup = False
        for j in kept:
            k = boxes[j]
            iw = min(b[2], k[2]) - max(b[0], k[0])
            ih = min(b[3], k[3]) - max(b[1], k[1])
            if iw > 0 and ih > 0 and iw * ih >= cover * min(area[i], area[j]):
                dup = True
                break
        if not dup:
            kept.append(i)
    return kept


def square_crop(im: Image.Image, box, pad: float) -> Image.Image:
    """the leaf box grown to a square with `pad` context on each side (outside the photo -> black), as in
    training (scripts/add_leaf_crops.py) and evaluation (scripts/eval_leaf_crops.py)."""
    x1, y1, x2, y2 = box[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    l, t = round(cx - side / 2), round(cy - side / 2)
    return im.crop((l, t, l + round(side), t + round(side)))


def leaf_status(c: dict) -> str:
    """diseased / healthy only when the leaf's answer is at least 'likely'; otherwise unsure."""
    if c["verdict"] == "unsure":
        return "unsure"
    return "healthy" if c["prediction"]["healthy"] else "diseased"


def leaf_report(finder: LeafFinder, model, im: Image.Image, whole: dict, advice: dict | None = None,
                pad: float = 0.35, crop: str | None = None) -> dict:
    """find the leaves, classify each one, summarise. `whole` = the normal whole-photo prediction (it carries the
    out-of-scope check; an out-of-scope photo is not split into leaves)."""
    import time
    t0 = time.perf_counter()
    W, H = im.size
    res = {"whole": whole, "image": {"width": W, "height": H}, "leaves": [], "detector": finder.info()}
    if not whole["in_scope"]:
        res["summary"] = {"n_leaves": 0, "diseased": 0, "healthy": 0, "unsure": 0, "diseases": [],
                          "note": "out_of_scope"}
        return res
    found = finder.find(im)
    # number leaves in reading order (rows of a third of the photo, then left to right)
    found.sort(key=lambda b: (int(((b[1] + b[3]) / 2) / (H / 3)), (b[0] + b[2]) / 2))
    for i, (x1, y1, x2, y2, s) in enumerate(found):
        c = model.classify(square_crop(im, (x1, y1, x2, y2), pad), crop=crop)
        res["leaves"].append({"id": i + 1, "box": [x1 / W, y1 / H, x2 / W, y2 / H], "det_score": s,
                              "status": leaf_status(c), **c,
                              "advice": (advice or {}).get(c["prediction"]["label"])})
    counts = {k: sum(l["status"] == k for l in res["leaves"]) for k in ("diseased", "healthy", "unsure")}
    dis: dict[str, dict] = {}
    for l in res["leaves"]:
        if l["status"] == "diseased":
            d = dis.setdefault(l["prediction"]["label"], {**l["prediction"], "leaves": []})
            d["leaves"].append(l["id"])
    res["summary"] = {"n_leaves": len(res["leaves"]), **counts,
                      "diseases": sorted(dis.values(), key=lambda d: -len(d["leaves"])),
                      "note": "no_leaves" if not res["leaves"] else None}
    res["leaf_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return res
