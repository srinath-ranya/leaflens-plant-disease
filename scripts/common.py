"""Shared helpers: dataset, transforms, model creation, metrics. Imported by train/evaluate/export/gradcam."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CROP_PCT = 0.875  # eval: resize short side to size/0.875, centre-crop size. The web app does the same.


class Orient:
    """phase 7 / E2: for a non-square input (H, W), turn the photo 90 degrees when its orientation differs."""

    def __init__(self, hw):
        self.portrait = hw[0] > hw[1]

    def __call__(self, im):
        return im.transpose(Image.Transpose.ROTATE_90) if (im.height > im.width) != self.portrait else im


def train_tf(size, strong: bool = True):
    """size: int (square, as before) or (H, W) for native-resolution inputs (E2)."""
    t = [Orient(size)] if isinstance(size, tuple) else []
    t += [T.RandomResizedCrop(size, scale=(0.35, 1.0) if strong else (0.7, 1.0)),
         T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
    if strong:  # simulates field conditions: light, blur, rotation, colour shifts
        t += [T.RandomApply([T.ColorJitter(0.4, 0.4, 0.3, 0.05)], p=0.8),
              T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3),
              T.RandomRotation(30),
              T.RandomGrayscale(0.05)]
    t += [T.ToTensor(), T.Normalize(MEAN, STD)]
    if strong:
        t += [T.RandomErasing(p=0.25)]
    return T.Compose(t)


def eval_tf(size):
    if isinstance(size, tuple):   # (H, W): whole photo resized, no centre crop (E2)
        return T.Compose([Orient(size), T.Resize(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize(int(round(size / CROP_PCT))), T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def load_image(path: str) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, labels: list[str], tf, col: str = "path"):
        """col: image column; 'orig_path' = the original photo instead of the 256 px copy (E2, native resolution)."""
        self.df = df.reset_index(drop=True)
        self.idx = {l: i for i, l in enumerate(labels)}
        self.tf = tf
        self.col = col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        f = r[self.col]
        if not isinstance(f, str):   # rows without an original (e.g. leaf crops): the stored image
            f = r.path
        return self.tf(load_image(f)), self.idx[r.label]


class MixedDataset(Dataset):
    """Phase 7 option 2: rows of --native-sources (e.g. rice) read from the original photo at (H, W), other rows from
    the 256 px copy at the square size. Batches must not mix the two: use BucketBatchSampler."""

    def __init__(self, df: pd.DataFrame, labels: list[str], tf_small, tf_native, native: np.ndarray):
        self.df, self.native = df.reset_index(drop=True), np.asarray(native, bool)
        self.idx = {l: i for i, l in enumerate(labels)}
        self.tf_small, self.tf_native = tf_small, tf_native

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        if self.native[i]:
            return self.tf_native(load_image(r.orig_path)), self.idx[r.label]
        return self.tf_small(load_image(r.path)), self.idx[r.label]


class BucketBatchSampler(torch.utils.data.Sampler):
    """batches from one size group only. train: each epoch draws n indices (weighted with replacement if weights are
    given, else a permutation), splits them by group, chunks (bs for small, native_bs for native), shuffles the batch
    order. eval (train=False): sequential chunks of each group, small group first (the caller orders the rows so)."""

    def __init__(self, native: np.ndarray, bs: int, native_bs: int, weights=None, n: int | None = None,
                 train: bool = True, seed: int = 0):
        self.native, self.bs, self.nbs, self.w, self.train = np.asarray(native, bool), bs, native_bs, weights, train
        self.n = n or len(self.native)
        self.rng = np.random.default_rng(seed)

    def _batches(self):
        if self.train:
            if self.w is not None:
                p = np.asarray(self.w, np.float64); p = p / p.sum()
                idx = self.rng.choice(len(self.native), self.n, replace=True, p=p)
            else:
                idx = self.rng.permutation(len(self.native))
        else:
            idx = np.arange(len(self.native))
        out = []
        for grp, size in ((~self.native, self.bs), (self.native, self.nbs)):
            g = idx[grp[idx]]
            stop = len(g) - len(g) % size if self.train else len(g)   # drop_last in training
            out += [g[k:k + size].tolist() for k in range(0, stop, size)]
        if self.train:
            order = self.rng.permutation(len(out))
            out = [out[k] for k in order]
        return out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        if self.train:   # expected count (weighted draws vary slightly; OneCycle total steps get a 5% margin)
            p = (np.asarray(self.w, np.float64) / np.sum(self.w)) if self.w is not None else None
            share = float(p[self.native].sum()) if p is not None else float(self.native.mean())
            return int(1.05 * (self.n * (1 - share) / self.bs + self.n * share / self.nbs)) + 1
        return int(np.ceil((~self.native).sum() / self.bs) + np.ceil(self.native.sum() / self.nbs))


class CompositeDataset(Dataset):
    """Phase 7, step 3 (Feng 2022 layout): a 2x2 input of size x size = whole photo (top left) + the k=3 lesion parts
    from scripts/build_parts.py, each tile size/2 px and augmented on its own (train) or resized (eval).
    `parts`: parts.csv indexed by relpath; a photo without parts gets its whole photo in every tile."""

    def __init__(self, df: pd.DataFrame, labels: list[str], parts: pd.DataFrame, size: int, train: bool,
                 strong: bool = True, k: int = 3):
        self.df = df.reset_index(drop=True)
        self.idx = {l: i for i, l in enumerate(labels)}
        self.parts, self.k, self.tile = parts, k, size // 2
        self.tf = train_tf(self.tile, strong) if train else eval_tf(self.tile)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        whole = load_image(r.path)
        tiles = [whole]
        if r.relpath in self.parts.index:
            p = self.parts.loc[r.relpath]
            tiles += [load_image(p[f"part_{j}"]) for j in range(1, self.k + 1)]
        else:
            tiles += [whole] * self.k
        t = [self.tf(im) for im in tiles]
        top, bottom = torch.cat([t[0], t[1]], 2), torch.cat([t[2], t[3]], 2)
        return torch.cat([top, bottom], 1), self.idx[r.label]


def read_parts(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path).set_index("relpath")


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df.keep == 1].copy()


def make_model(arch: str, num_classes: int, pretrained: bool = True, labels: list[str] | None = None):
    from wavelet_models import WAVELET_ARCHS, make_wavelet_model   # wavelet-paper reproductions (7 Dec 2026)
    from proposed_models import PROPOSED_ARCHS, make_proposed_model  # proposed networks W8-W10 (7 Dec 2026)
    from mil_models import MIL_ARCHS, make_mil_model                  # phase 7 E2 attention MIL (10 Dec 2026)
    if arch in MIL_ARCHS:
        return make_mil_model(arch, num_classes, pretrained)
    if arch in WAVELET_ARCHS:
        return make_wavelet_model(arch, num_classes, pretrained)
    if arch in PROPOSED_ARCHS:
        return make_proposed_model(arch, num_classes, pretrained, labels=labels)
    import timm
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)


def load_run_model(run_dir: str | Path, device="cpu"):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    labels = json.loads((run_dir / "labels.json").read_text())
    model = make_model(cfg["arch"], len(labels), pretrained=False, labels=labels)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    return model.to(device).eval(), labels, cfg


def metrics(y_true, y_pred, n_classes: int) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    if len(y_true) == 0:
        return {"acc": None, "macro_f1": None, "n": 0}
    present = sorted(set(y_true))  # macro-F1 over classes present in this subset
    return {"acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
            "n": int(len(y_true))}


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            p = model(x.to(device, non_blocking=True)).float().softmax(1)
        probs.append(p.cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def write_eval(out_dir: Path, df: pd.DataFrame, labels: list[str], probs: np.ndarray, y: np.ndarray, prefix: str = ""):
    """Writes metrics.json, predictions.csv, confusion.csv (INTERFACES.md §2)."""
    from sklearn.metrics import confusion_matrix
    pred = probs.argmax(1)
    df = df.reset_index(drop=True)
    res = {"overall": metrics(y, pred, len(labels)), "by_domain": {}, "by_source": {}, "by_crop": {}}
    for col, key in [("domain", "by_domain"), ("source", "by_source"), ("crop", "by_crop")]:
        for v, g in df.groupby(col):
            res[key][v] = metrics(y[g.index], pred[g.index], len(labels))
    (out_dir / f"{prefix}metrics.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"path": df.path, "label": df.label, "pred": [labels[i] for i in pred],
                  "confidence": probs.max(1).round(4), "domain": df.domain, "source": df.source}
                 ).to_csv(out_dir / f"{prefix}predictions.csv", index=False)
    cm = confusion_matrix(y, pred, labels=list(range(len(labels))))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"{prefix}confusion.csv")
    return res
