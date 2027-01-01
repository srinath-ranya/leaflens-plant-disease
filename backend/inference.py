"""Model registry and inference for the LeafLens backend.

A registry is a folder with one sub-folder per model, written by scripts/export_registry.py:
    model.onnx  labels.json  meta.json  head.npz  bank.npy  [report.json]
Models load lazily (Registry keeps the pinned models, e.g. the out-of-scope gate and the default, plus at most
MAX_LOADED others in memory; least recently used goes first), so many models fit a 512 MB host.
Inference = the same preprocessing as training evaluation (resize short side to size/0.875, centre crop, ImageNet
normalisation), then calibration (temperature per predicted crop x lab/field), an out-of-scope check (kNN distance in
feature space) and an optional class-activation heatmap.
"""
from __future__ import annotations

import base64
import ctypes
import gc
import io
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

# perceptual colour map for the heatmap (dark purple -> red -> yellow), 5 anchors interpolated to 256
_ANCHORS = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], np.float32)
LUT = np.stack([np.interp(np.linspace(0, 4, 256), np.arange(5), _ANCHORS[:, c]) for c in range(3)], 1).astype(np.uint8)


# out-of-scope limit per (crop, lab/field) is at least this share of the limit for all photos of that type
GROUP_FLOOR = float(os.getenv("SCOPE_GROUP_FLOOR", "0.6"))
_LIBC = ctypes.CDLL("libc.so.6") if sys.platform.startswith("linux") else None


def release_memory():
    """give freed memory back to the OS. glibc keeps freed blocks in the process, so without this an unloaded model
    still counts against a 512 MB limit: Compare over 9 models reached 520 MB on Linux."""
    gc.collect()
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


def pretty(label: str) -> dict:
    crop, _, disease = label.partition("__")
    d = disease.replace("_", " ")
    return {"label": label, "crop": crop, "disease": disease,
            "crop_name": crop.replace("_", " ").title(),
            "disease_name": "Healthy" if disease == "healthy" else d[:1].upper() + d[1:],
            "healthy": disease == "healthy"}


_LOOKALIKES: dict | None = None
_SUPPORT: dict | None = None


def support_table() -> dict:
    """how often the model was right on field test photos, by how close the nearest training photo of its answer
    is (backend/data/support.json, scripts/explain_test_errors.py; thresholds chosen on validation photos)."""
    global _SUPPORT
    if _SUPPORT is None:
        f = Path(__file__).resolve().parent / "data" / "support.json"
        _SUPPORT = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"models": [], "levels": []}
    return _SUPPORT


def lookalike(top: list[dict]) -> dict | None:
    """when the two best answers are a known look-alike pair (backend/data/lookalikes.json), name the second one
    and what to look for on the leaf to tell them apart. On field photos without rice the right disease is one of the
    two shown for 89.9% of test photos (first answer alone: 83.9%, crop known)."""
    global _LOOKALIKES
    if _LOOKALIKES is None:
        f = Path(__file__).resolve().parent / "data" / "lookalikes.json"
        _LOOKALIKES = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"pairs": [], "look_for": {}}
    if len(top) < 2:
        return None
    a, b = top[0]["label"], top[1]["label"]
    if not any({a, b} == set(p) for p in _LOOKALIKES["pairs"]):
        return None
    tips = _LOOKALIKES["look_for"]
    return {"other": top[1], "look_for": {a: tips.get(a), b: tips.get(b)}}


def open_image(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im.load()
    return ImageOps.exif_transpose(im).convert("RGB")


@dataclass
class Handles:
    """the heavy part of a model: dropped on unload; a request in flight keeps its own reference."""
    sess: ort.InferenceSession
    outputs: list
    W: np.ndarray | None      # linear head (None: non-linear head, no heatmap)


@dataclass
class Model:
    folder: Path
    meta: dict = field(init=False)
    labels: list = field(init=False)

    def __post_init__(self):
        self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        self.labels = json.loads((self.folder / "labels.json").read_text(encoding="utf-8"))
        self._h: Handles | None = None
        self._bank: np.ndarray | None = None
        self._lock = threading.Lock()
        self._registry: "Registry | None" = None
        det = self.meta["domain_detector"]
        self.det_w, self.det_b = np.array(det["coef"], np.float32), det["intercept"]
        cal = self.meta["calibration"]["temperatures"]
        self.T_global, self.T_domain, self.T_group = cal["global"], cal["per_domain"], cal["per_crop_domain"]
        self.crops = [l.split("__")[0] for l in self.labels]
        rep = self.folder / "report.json"
        self.report = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else {}
        # label and lab/field flag of every bank row (optional; backend/data/bank_labels/<id>.json, written by
        # scripts/explain_test_errors.py from the same seeded sample as the bank)
        bl = Path(__file__).resolve().parent / "data" / "bank_labels" / f"{self.meta['id']}.json"
        self.bank_labels = json.loads(bl.read_text(encoding="utf-8")) if bl.exists() else None

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def loaded(self) -> bool:
        return self._h is not None

    def handles(self) -> Handles:
        h = self._h
        if h is None:
            with self._lock:
                if self._h is None:
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    so.enable_cpu_mem_arena = False     # return memory between requests (512 MB hosts)
                    if os.getenv("ORT_DISABLE_PREPACK", "1") == "1":   # no second, pre-packed copy of the weights
                        so.add_session_config_entry("session.disable_prepacking", "1")
                    sess = ort.InferenceSession(str(self.folder / "model.onnx"), so, providers=["CPUExecutionProvider"])
                    hp = self.folder / "head.npz"
                    W = np.load(hp)["W"].astype(np.float32) if hp.exists() else None
                    self._h = Handles(sess, [o.name for o in sess.get_outputs()], W)
                h = self._h
        if self._registry is not None:
            self._registry.touch(self)
        return h

    def bank(self) -> np.ndarray:
        b = self._bank
        if b is None:
            with self._lock:
                if self._bank is None:
                    self._bank = np.load(self.folder / "bank.npy").astype(np.float32)
                b = self._bank
        return b

    def unload(self):
        self._h, self._bank = None, None

    def card(self) -> dict:
        m = self.meta
        return {k: m.get(k) for k in ("id", "name", "description", "arch", "run_id", "trained_on", "n_classes", "crops",
                                      "heatmap", "onnx_mb", "test_metrics")} | {
            "loaded": self.loaded,
            "calibration_ece": {s: {"raw": v["ece_raw"], "calibrated": v["ece_calibrated"]}
                                for s, v in self.report.get("calibration", {}).items()},
            "out_of_scope_eval": self.report.get("ood", {}),
            "in_scope_test_flagged": self.report.get("in_scope_test_flagged"),
            "verdict_bands": self.report.get("verdict_bands", {}),
        }

    def preprocess(self, im: Image.Image) -> tuple[np.ndarray, Image.Image]:
        inp = self.meta["input"]
        size, resize = inp["size"], inp["resize"]
        w, h = im.size
        s = resize / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        crop = im.crop((left, top, left + size, top + size))
        x = (np.asarray(crop, np.float32) / 255.0 - np.array(inp["mean"], np.float32)) / np.array(inp["std"], np.float32)
        return x.transpose(2, 0, 1)[None].astype(np.float32), crop

    def temperature(self, crop: str, field_photo: bool) -> float:
        key = f"{crop}|{'field' if field_photo else 'lab'}"
        return float(self.T_group.get(key, self.T_domain.get("field" if field_photo else "lab", self.T_global)))

    def scope_threshold(self, crop: str, field_photo: bool) -> float:
        """kNN distance limit for the predicted (crop, lab/field) group, never below GROUP_FLOOR x the limit for all
        photos of that type. Small, uniform groups otherwise get limits that reject ordinary photos: cotton field
        photos were fitted on 100 near-duplicate val photos (limit 0.18 vs 0.53 for all field photos) and 7.7% of
        cotton test photos were rejected; with the floor 1.5%, objects caught 96.5% (same), mango 79.1% -> 77.8%
        (scripts/study_scope_gate.py)."""
        o = self.meta["ood"]
        dom = "field" if field_photo else "lab"
        thr_dom = float(o["threshold_per_domain"][dom])
        thr = float(o["threshold_per_crop_domain"].get(f"{crop}|{dom}", thr_dom))
        return max(thr, GROUP_FLOOR * thr_dom)

    def heatmap(self, W: np.ndarray, fmap: np.ndarray, cls: int, crop_img: Image.Image) -> str:
        if fmap.ndim == 3:                                             # ViT tokens (1, prefix + g*g, D)
            n = fmap.shape[1]
            g = math.isqrt(n)
            tokens = fmap[0, n - g * g:]                               # drop class / register tokens
            cam = (tokens @ W[cls]).reshape(g, g)
        else:
            cam = np.tensordot(W[cls], fmap[0], axes=(0, 0))           # h x w
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)
        size = crop_img.size
        cam_im = Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.BICUBIC)
        c = np.asarray(cam_im, np.float32) / 255.0
        col = LUT[(c * 255).astype(np.uint8)].astype(np.float32)
        base = np.asarray(crop_img, np.float32)
        alpha = (0.15 + 0.55 * c)[..., None]
        out = Image.fromarray((base * (1 - alpha) + col * alpha).clip(0, 255).astype(np.uint8))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def _forward(self, im: Image.Image):
        h = self.handles()
        x, crop_img = self.preprocess(im)
        outs = dict(zip(h.outputs, h.sess.run(None, {"input": x})))
        logits, feats = outs["logits"][0].astype(np.float64), outs["features"][0].astype(np.float32)
        nf = feats / (np.linalg.norm(feats) + 1e-8)
        p_field = float(1 / (1 + np.exp(-(nf @ self.det_w + self.det_b))))
        return outs, logits, nf, p_field, crop_img, h

    def _scope(self, nf: np.ndarray, top1: int, p_field: float) -> dict:
        """out of scope: cosine distance to the k-th nearest training feature, vs the threshold for the
        predicted (crop, lab/field) group."""
        sims = self.bank() @ nf
        k = min(self.meta["ood"]["k"], len(sims))
        score = float(1 - np.partition(sims, -k)[-k])
        thr = self.scope_threshold(self.crops[top1], p_field > 0.5)
        return {"score": score, "threshold": thr, "ratio": score / thr if thr else None, "in_scope": score <= thr,
                "checked_by": self.id}

    def scope_check(self, im: Image.Image) -> dict:
        _, logits, nf, p_field, _, _ = self._forward(im)
        return self._scope(nf, int(logits.argmax()), p_field)

    def support(self, nf: np.ndarray, answer: int, truth: str | None = None, k: int = 10) -> dict | None:
        """compare the photo with the training photos the model learned from (its kNN bank, in the model's own
        feature space): which diseases its 10 most similar training photos show, how similar the closest training photo
        of the answer is, and how often answers with that closeness were right on field test photos. truth (test images
        only): how similar the closest training photo of the true disease is."""
        tab = support_table()
        if self.bank_labels is None or self.id not in tab.get("models", []):
            return None
        y = np.asarray(self.bank_labels["labels"])
        fld = np.asarray(self.bank_labels["field"], dtype=bool)
        sims = self.bank() @ nf
        if len(sims) != len(y):   # labels written for another bank: say nothing rather than something wrong
            return None
        top = np.argsort(-sims)[:k]
        counts: dict[int, int] = {}
        for j in top:
            counts[int(y[j])] = counts.get(int(y[j]), 0) + 1
        near = float(sims[y == answer].max()) if (y == answer).any() else 0.0
        level = next((lv for lv in tab["levels"] if near >= lv["min_sim"]), tab["levels"][-1])
        res = {"neighbours": [pretty(self.labels[c]) | {"count": n} for c, n in sorted(counts.items(), key=lambda t: -t[1])],
               "k": k, "neighbours_field": int(fld[top].sum()), "closest_answer": near,
               "level": level["id"], "level_name": level["name"], "test_acc": level["test_acc"], "test_n": level["test_n"]}
        if truth and truth in self.labels:
            t = self.labels.index(truth)
            res["closest_truth"] = float(sims[y == t].max()) if (y == t).any() else None
        return res

    def crop_mask(self, crop: str | None) -> np.ndarray | None:
        """the user named the crop -> only that crop's classes compete (None: crop not given or not studied)."""
        if not crop:
            return None
        m = np.array([c == crop for c in self.crops])
        return m if m.any() else None

    def classify(self, im: Image.Image, top_k: int = 3, crop: str | None = None) -> dict:
        """calibrated prediction without the out-of-scope check or heatmap (per-leaf mode: the whole photo was
        already checked once)."""
        _, logits, _, p_field, _, _ = self._forward(im)
        mask = self.crop_mask(crop)
        if mask is not None:
            logits = np.where(mask, logits, -np.inf)
        top1 = int(logits.argmax())
        z = logits / self.temperature(self.crops[top1], p_field > 0.5)
        p = np.exp(z - z.max()); p /= p.sum()
        order = [i for i in np.argsort(-p) if mask is None or mask[i]][:top_k]
        conf = float(p[order[0]])
        v = self.meta["verdict"]
        top = [pretty(self.labels[i]) | {"prob": float(p[i])} for i in order]
        return {"prediction": top[0], "confidence": conf, "top": top, "lookalike": lookalike(top),
                "verdict": "confident" if conf >= v["confident"] else "likely" if conf >= v["likely"] else "unsure"}

    def predict(self, im: Image.Image, top_k: int = 5, want_heatmap: bool = True, advice: dict | None = None,
                gate: "Model | None" = None, crop: str | None = None, truth: str | None = None) -> dict:
        """truth: the true label of a test image (gallery), for the support check only.
        gate: another model whose out-of-scope check is used instead of this model's own (ConvNeXt catches
        unseen crops far better than EfficientNet-B0: 82% vs 49% of mango leaves).
        crop: the user's crop (optional): only that crop's classes compete; the out-of-scope check is unchanged."""
        t0 = time.perf_counter()
        outs, logits, nf, p_field, crop_img, h = self._forward(im)
        top1_free = int(logits.argmax())   # the out-of-scope check uses the unrestricted prediction
        mask = self.crop_mask(crop)
        if mask is not None:
            logits = np.where(mask, logits, -np.inf)
        # calibration: temperature for the predicted crop x domain
        top1 = int(logits.argmax())
        T = self.temperature(self.crops[top1], p_field > 0.5)
        z = logits / T
        p = np.exp(z - z.max()); p /= p.sum()
        order = [i for i in np.argsort(-p) if mask is None or mask[i]][:top_k]
        top = [pretty(self.labels[i]) | {"prob": float(p[i])} for i in order]
        scope = gate.scope_check(im) if gate is not None and gate is not self else self._scope(nf, top1_free, p_field)
        in_scope = scope["in_scope"]
        conf = float(p[order[0]])
        v = self.meta["verdict"]
        verdict = ("out_of_scope" if not in_scope else
                   "confident" if conf >= v["confident"] else "likely" if conf >= v["likely"] else "unsure")
        key = f"{top[0]['crop']}|{'field' if p_field > 0.5 else 'lab'}"
        rel = self.meta.get("reliability", {}).get(key)
        res = {
            "model": {"id": self.id, "name": self.meta["name"]},
            "verdict": verdict,
            "in_scope": in_scope,
            "scope": scope,
            "prediction": top[0],
            "confidence": conf,
            "top": top,
            "photo_type": {"field_prob": p_field, "label": "field" if p_field > 0.5 else "lab"},
            "temperature": T,
            "reliability": rel,
            "studied_crops": sorted(set(self.crops)),
            "advice": (advice or {}).get(top[0]["label"]),
            "lookalike": lookalike(top) if in_scope else None,
            "crop_given": crop if mask is not None else None,
            "crop_ignored": crop if crop and mask is None else None,
            "support": self.support(nf, int(order[0]), truth) if in_scope else None,
        }
        if want_heatmap and "fmap" in outs and self.meta.get("heatmap") != "none" and h.W is not None:
            res["heatmap"] = self.heatmap(h.W, outs["fmap"], int(order[0]), crop_img)
            res["heatmap_kind"] = self.meta.get("heatmap")
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return res


class Registry:
    """all models are listed; only the pinned ones plus at most max_loaded others are in memory (LRU)."""

    def __init__(self, root: Path, only: list[str] | None = None, max_loaded: int = 1, extra: list[Path] | None = None):
        self.root = Path(root)
        self.models: dict[str, Model] = {}
        # classifiers only: other folders (gallery/, leaf-detector/) have no labels.json; extra = single model folders
        # folders starting with "_" are private helpers (e.g. _leaf-classifier, used only by the per-leaf mode)
        found = sorted(p for p in self.root.iterdir() if (p / "meta.json").exists() and (p / "labels.json").exists()
                       and not p.name.startswith("_"))
        for d in found + [Path(e) for e in (extra or [])]:
            if only and d.name not in only:
                continue
            m = Model(d)
            m._registry = self
            self.models[m.id] = m
        if not self.models:
            raise RuntimeError(f"no models in registry {self.root}")
        self.max_loaded = max(0, max_loaded)
        self.pinned: set[str] = set()
        self._lru: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def pin(self, *ids: str):
        """keep these models loaded (and load them now, so the first request is not slow)."""
        for i in ids:
            if i in self.models:
                self.pinned.add(i)
                self.models[i].handles()

    def touch(self, m: Model):
        with self._lock:
            self._lru[m.id] = None
            self._lru.move_to_end(m.id)
            extra = [i for i in self._lru if i not in self.pinned]
            dropped = False
            while len(extra) > self.max_loaded:
                victim = extra.pop(0)
                self._lru.pop(victim, None)
                self.models[victim].unload()
                dropped = True
        if dropped:
            release_memory()

    def get(self, model_id: str | None) -> Model:
        if model_id is None:
            return next(iter(self.models.values()))
        return self.models[model_id]
