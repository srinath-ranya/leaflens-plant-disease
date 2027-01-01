#!/usr/bin/env python3
"""Grad-CAM heatmaps: check the model looks at lesions, not the background.

    python scripts/gradcam.py --run runs/<run_id> --images path/a.jpg path/b.jpg --out figures/gradcam
    python scripts/gradcam.py --run runs/<run_id> --from-errors 20     # worst errors from predictions.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import eval_tf, load_image, load_run_model


def last_conv(model):
    conv = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            conv = m
    return conv


def gradcam(model, x, target=None):
    """Returns (heatmap HxW in [0,1], predicted index, probabilities)."""
    layer = last_conv(model)
    acts, grads = {}, {}
    def fwd(m, i, o):  # tensor hook instead of module backward hook: safe with in-place activations
        acts["a"] = o
        o.register_hook(lambda g: grads.__setitem__("g", g))
    h1 = layer.register_forward_hook(fwd)
    model.zero_grad()
    x = x.clone().requires_grad_(True)
    logits = model(x)
    probs = logits.softmax(1)[0].detach()
    idx = int(probs.argmax()) if target is None else target
    logits[0, idx].backward()
    h1.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1))[0]
    cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear")[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy(), idx, probs.numpy()


def overlay(img: Image.Image, cam: np.ndarray, size: int) -> Image.Image:
    import matplotlib.cm as cm
    base = eval_view(img, size)
    heat = Image.fromarray((cm.jet(cam)[..., :3] * 255).astype(np.uint8))
    return Image.blend(base, heat, 0.45)


def eval_view(img: Image.Image, size: int) -> Image.Image:
    from torchvision import transforms as T
    from common import CROP_PCT
    return T.Compose([T.Resize(int(round(size / CROP_PCT))), T.CenterCrop(size)])(img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--from-errors", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    model, labels, cfg = load_run_model(a.run)
    out = a.out or a.run / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    paths = list(a.images)
    if a.from_errors:
        p = pd.read_csv(a.run / "predictions.csv")
        p = p[p.label != p.pred].sort_values("confidence", ascending=False)
        paths += list(p.path.head(a.from_errors))
    tf = eval_tf(cfg["size"])
    for i, path in enumerate(paths):
        img = load_image(path)
        cam, idx, probs = gradcam(model, tf(img).unsqueeze(0))
        name = f"{i:03d}_{labels[idx]}_{probs[idx]:.2f}.jpg"
        overlay(img, cam, cfg["size"]).save(out / name)
    print(f"wrote {len(paths)} overlays to {out}")


if __name__ == "__main__":
    main()
