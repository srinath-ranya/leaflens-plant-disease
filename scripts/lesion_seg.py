"""Leaf -> lesion -> classifier pipeline, steps 1-2 (phase 7; FIELD_ACCURACY_SURVEY.md §5a). Shared by
train_lesion_segmenter.py, build_parts.py and train.py --parts-csv.

    net = load_segmenter(run_dir, device)                       # LesionNet trained by train_lesion_segmenter.py
    prob = segment(net, pil_image, long_side=640, device=dev)  # lesion probability map (h, w), photo scaled to long_side
    parts = find_parts(pil_image, prob, leaf_boxes=[...])      # top-k lesion parts, boxes in photo pixels
    tile = compose([whole, part1, part2, part3])               # 2x2 composite (Feng 2022-style), for inspection

Step 1 (leaf) comes from backend/leaves.py (SSDLite leaf finder) and is passed in as `leaf_boxes`: lesions outside the
found leaves are ignored, so soil and debris are not picked as parts (Barbedo 2019: 11% of healthy windows flagged).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class LesionNet(nn.Module):
    """timm encoder (strides 4-32) + light FPN decoder -> one lesion logit per pixel (computed at stride 4, upsampled)."""

    def __init__(self, encoder: str = "efficientnet_b0", pretrained: bool = True, dim: int = 64):
        super().__init__()
        import timm
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained, out_indices=(1, 2, 3, 4))
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in chs)
        self.head = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
                                  nn.Conv2d(dim, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
                                  nn.Conv2d(dim, 1, 1))

    def forward(self, x):
        fs = self.enc(x)
        p = self.lat[-1](fs[-1])
        for i in range(len(fs) - 2, -1, -1):
            p = F.interpolate(p, size=fs[i].shape[-2:], mode="bilinear", align_corners=False) + self.lat[i](fs[i])
        return F.interpolate(self.head(p), size=x.shape[-2:], mode="bilinear", align_corners=False)


def load_segmenter(run_dir: str | Path, device="cpu") -> LesionNet:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    net = LesionNet(cfg.get("encoder", "efficientnet_b0"), pretrained=False)
    net.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    return net.to(device).eval()


def to_tensor(im: Image.Image) -> torch.Tensor:
    a = (np.asarray(im.convert("RGB"), np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1))


def fit_long_side(im: Image.Image, long_side: int) -> Image.Image:
    W, H = im.size
    f = long_side / max(W, H)
    # sizes divisible by 32 so the decoder's feature maps line up exactly
    w, h = max(32, round(W * f / 32) * 32), max(32, round(H * f / 32) * 32)
    return im.resize((w, h), Image.BILINEAR)


@torch.no_grad()
def segment(net: LesionNet, im: Image.Image, long_side: int = 640, device="cpu") -> np.ndarray:
    """lesion probability (h, w) for the photo scaled so its long side is ~long_side."""
    x = to_tensor(fit_long_side(im, long_side))[None].to(device)
    dev = torch.device(device) if isinstance(device, str) else device
    with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        logit = net(x)
    return torch.sigmoid(logit.float())[0, 0].cpu().numpy()


@dataclass
class Part:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in photo pixels (square, may extend past the photo)
    kind: str                                 # "lesion" (a connected lesion region) or "window" (filler: top-scoring window)
    score: float                              # lesion mass (sum of probabilities) for lesions; mean probability for windows
    area_frac: float = 0.0                    # lesion region area / photo area (lesions only)


@dataclass
class PartsResult:
    parts: list[Part] = field(default_factory=list)
    n_lesions: int = 0           # connected lesion regions inside the leaf region
    lesion_frac: float = 0.0     # lesion pixels / leaf-region pixels
    max_prob: float = 0.0
    region: str = "photo"        # "leaves" when step 1 found leaves, else "photo"


def _square(cx, cy, side):
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def vegetation_mask(im: Image.Image, shape: tuple[int, int], grow: float = 0.03, sat_min: float = 0.15) -> np.ndarray:
    """v2, for photos without a leaf step (rice): green-plant pixels, grown by `grow` x the short side so lesions on
    the plant (brown, yellow, grey) stay inside, while open water and soil further away are excluded."""
    from skimage.color import rgb2hsv
    h, w = shape
    hsv = rgb2hsv(np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR)))
    green = (hsv[..., 0] >= 0.17) & (hsv[..., 0] <= 0.5) & (hsv[..., 1] >= sat_min) & (hsv[..., 2] >= 0.15)
    green = ndi.binary_opening(green, iterations=1)
    r = max(1, int(grow * min(h, w)))
    return ndi.binary_dilation(green, structure=np.ones((3, 3), bool), iterations=r)


def find_parts(im_size: tuple[int, int], prob: np.ndarray, leaf_boxes=None, k: int = 3, thr: float = 0.5,
               pad: float = 0.5, min_side: float = 0.12, max_side: float = 0.6, window: float = 0.3,
               min_px: int = 6, allowed: np.ndarray | None = None) -> PartsResult:
    """Top-k lesion parts. Lesions = connected regions of prob >= thr inside the leaf boxes (whole photo if none),
    ranked by lesion mass. Each part is a square around the region, grown by `pad` on each side and clamped to
    [min_side, max_side] x the photo's short side. If fewer than k lesions are found, the remaining slots are filled
    with the highest-scoring windows (side `window` x short side) whose centres are not inside a chosen part.
    `allowed` (v2): optional boolean map of prob's shape (e.g. vegetation_mask); lesions outside it are ignored."""
    W, H = im_size
    h, w = prob.shape
    sx, sy = W / w, H / h
    short = min(W, H)
    region = np.ones_like(prob, bool)
    res = PartsResult()
    if leaf_boxes:
        region[:] = False
        for b in leaf_boxes:
            x1, y1, x2, y2 = b[:4]
            region[max(0, int(y1 / sy)):int(np.ceil(y2 / sy)), max(0, int(x1 / sx)):int(np.ceil(x2 / sx))] = True
        res.region = "leaves"
    if allowed is not None:
        region &= allowed
        res.region += "+vegetation"
    p = np.where(region, prob, 0.0)
    les = p >= thr
    res.lesion_frac = float(les.sum() / max(1, region.sum()))
    res.max_prob = float(p.max()) if p.size else 0.0
    lab, n = ndi.label(les)
    cands = []
    if n:
        idx = np.arange(1, n + 1)
        mass = ndi.sum(p, lab, idx)
        size = ndi.sum(les, lab, idx)
        for sl, m, s in zip(ndi.find_objects(lab), mass, size):
            if s < min_px:
                continue
            y0, y1_, x0, x1_ = sl[0].start * sy, sl[0].stop * sy, sl[1].start * sx, sl[1].stop * sx
            side = max(x1_ - x0, y1_ - y0) * (1 + 2 * pad)
            side = float(np.clip(side, min_side * short, max_side * short))
            cands.append(Part(_square((x0 + x1_) / 2, (y0 + y1_) / 2, side), "lesion", float(m),
                              float(s * sx * sy / (W * H))))
    res.n_lesions = len(cands)
    cands.sort(key=lambda c: -c.score)
    chosen: list[Part] = []
    for c in cands:   # skip a lesion whose centre already lies inside a chosen part (one part per lesion cluster)
        cx, cy = (c.box[0] + c.box[2]) / 2, (c.box[1] + c.box[3]) / 2
        if any(q.box[0] <= cx <= q.box[2] and q.box[1] <= cy <= q.box[3] for q in chosen):
            continue
        chosen.append(c)
        if len(chosen) == k:
            break
    if len(chosen) < k:   # filler windows, ranked by mean lesion probability inside the leaf region
        ws = max(1, int(window * min(h, w)))
        integ = np.pad(p, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        step = max(1, ws // 2)
        wins = []
        for y in range(0, max(1, h - ws + 1), step):
            for x in range(0, max(1, w - ws + 1), step):
                if not region[min(h - 1, y + ws // 2), min(w - 1, x + ws // 2)]:
                    continue
                s = (integ[y + ws, x + ws] - integ[y, x + ws] - integ[y + ws, x] + integ[y, x]) / (ws * ws)
                wins.append((float(s), x, y))
        wins.sort(key=lambda t: -t[0])
        for s, x, y in wins:
            cx, cy = (x + ws / 2) * sx, (y + ws / 2) * sy
            if any(q.box[0] <= cx <= q.box[2] and q.box[1] <= cy <= q.box[3] for q in chosen):
                continue
            chosen.append(Part(_square(cx, cy, ws * min(sx, sy)), "window", s))
            if len(chosen) == k:
                break
    while len(chosen) < k:   # tiny photo or empty region: fall back to the whole photo
        chosen.append(Part((0, 0, W, H), "window", 0.0))
    res.parts = chosen
    return res


def crop_part(im: Image.Image, box, size: int = 224) -> Image.Image:
    """the part's square box cut from the photo (outside the photo -> black), resized to size x size."""
    x1, y1, x2, y2 = (round(v) for v in box)
    return im.crop((x1, y1, x2, y2)).resize((size, size), Image.BICUBIC)


def compose(tiles: list[Image.Image], tile: int = 112) -> Image.Image:
    """2x2 composite: whole photo top-left, parts in reading order (Feng 2022 layout)."""
    out = Image.new("RGB", (2 * tile, 2 * tile))
    for i, t in enumerate(tiles[:4]):
        out.paste(t.resize((tile, tile), Image.BICUBIC), ((i % 2) * tile, (i // 2) * tile))
    return out
