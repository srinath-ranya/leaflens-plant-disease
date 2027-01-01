#!/usr/bin/env python3
"""Train the class-agnostic lesion segmenter (phase 7, step 2) on our own data only (FIELD_ACCURACY_SURVEY.md §5a).

Training samples (train split only, so no val/test photo is seen):
  1. PlantVillage leaves with lesion pseudo-masks (scripts/lesion_masks.py), pasted at a random scale and place onto a
     random crop of a *healthy* field photo (PlantDoc healthy, Paddy 'normal', cotton healthy). Pasted background
     pixels are labelled "not lesion": this teaches that soil, sky, stems and healthy field leaves are not lesions.
  2. Healthy field photos on their own, every pixel "not lesion" (--neg-share of each epoch).
Mask value 3 (unsure pixel on a diseased leaf) is ignored in the loss.

v2 options (10 Dec 2026, after the v1 contact sheets: large necrotic areas missed, soil read as "not lesion"):
  --scale-max 2.5    leaves pasted up to 2.5x the canvas, so a lesion can fill much of the view (late blight)
  --bg-max-brown 0.3 skip background crops with > 30% brown/soil pixels (up to 8 redraws), so "large brown area"
                     is not learnt as background; soil is excluded at inference by the leaf / vegetation masks
  --eval-thr 0.3     lesion share in the field check counted at this probability

Validation (checkpoint = best of  PV-val lesion IoU + mean field-val AUC):
  - PV val leaves pasted onto healthy *val* field photos (fixed seed): lesion IoU / precision / recall at 0.5.
  - Field val photos (PlantDoc, Paddy, cotton): does the lesion map tell diseased from healthy photos? AUC of the
    photo's lesion share (prob >= 0.5), per source. No pixel labels exist for field photos; this is the proxy.

    python scripts/train_lesion_segmenter.py --masks path/to/data/lesion_seg/masks.csv \
        --manifest path/to/data/pv38lg_pd_paddy_cotton/manifest.csv --runs path/to/runs --name lesionseg
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

from lesion_seg import LesionNet, segment, to_tensor

ROOT = Path(__file__).resolve().parents[1]


def load_rgb(path: str, short: int | None = None) -> Image.Image:
    im = Image.open(path)
    if short and im.format == "JPEG":   # fast JPEG decode at reduced size for big originals (cotton 2358x1768)
        im.draft("RGB", (short, short))
    return ImageOps.exif_transpose(im).convert("RGB")


def brown_share(im: Image.Image) -> float:
    """share of soil-like pixels: hue in brown/orange/yellow, some saturation, not bright."""
    from skimage.color import rgb2hsv
    hsv = rgb2hsv(np.asarray(im.resize((64, 64))))
    return float((((hsv[..., 0] < 0.16) | (hsv[..., 0] > 0.9)) & (hsv[..., 1] > 0.2) & (hsv[..., 2] < 0.8)).mean())


def random_bg(path: str, size: int, rng: random.Random) -> Image.Image:
    im = load_rgb(path, short=size * 2)
    W, H = im.size
    f = size / min(W, H) * rng.uniform(1.0, 2.0)
    im = im.resize((max(size, round(W * f)), max(size, round(H * f))), Image.BILINEAR)
    x, y = rng.randint(0, im.width - size), rng.randint(0, im.height - size)
    return im.crop((x, y, x + size, y + size))


def photometric(im: Image.Image, rng: random.Random) -> Image.Image:
    """light, lesion-safe jitter (no hue shift: the pseudo-labels are colour-defined)."""
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.25))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    return im


class PasteSet(Dataset):
    """PV leaf + pseudo-mask pasted onto a healthy field background; or (neg) a healthy field crop, all zeros."""

    def __init__(self, leaves: pd.DataFrame, bgs: list[str], n: int, neg_share: float, size: int, seed: int,
                 train: bool = True, scale=(0.45, 1.05), bg_max_brown: float = 1.0):
        self.leaves, self.bgs, self.n, self.neg, self.size, self.seed, self.train = (
            leaves.reset_index(drop=True), bgs, n, neg_share, size, seed, train)
        self.scale, self.bg_max_brown = scale, bg_max_brown
        self.epoch = 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, self.epoch if self.train else 0, i)))
        S = self.size
        for _ in range(8):   # v2: redraw soil-heavy backgrounds (bg_max_brown 1.0 = v1, never redraw)
            bg = random_bg(self.bgs[rng.randrange(len(self.bgs))], S, rng)
            if self.bg_max_brown >= 1 or brown_share(bg) <= self.bg_max_brown:
                break
        if self.train and rng.random() < self.neg:
            img, lab = bg, np.zeros((S, S), np.uint8)
        else:
            r = self.leaves.iloc[rng.randrange(len(self.leaves))] if self.train else self.leaves.iloc[i % len(self.leaves)]
            leaf = load_rgb(r.segmented)
            m = np.asarray(Image.open(r["mask"]))
            side = round(S * rng.uniform(*self.scale))
            leaf = leaf.resize((side, side), Image.BILINEAR)
            m = np.asarray(Image.fromarray(m).resize((side, side), Image.NEAREST))
            k = rng.randrange(4)
            if k:
                leaf, m = leaf.rotate(90 * k), np.rot90(m, k).copy()
            if rng.random() < 0.5:
                leaf, m = ImageOps.mirror(leaf), m[:, ::-1].copy()
            x, y = rng.randint(min(0, S - side), max(0, S - side)), rng.randint(min(0, S - side), max(0, S - side))
            canvas = np.asarray(bg).copy()
            lab = np.zeros((S, S), np.uint8)
            la = np.asarray(leaf)
            # overlap of the leaf square (may extend past the canvas) with the canvas
            cx0, cy0, cx1, cy1 = max(0, x), max(0, y), min(S, x + side), min(S, y + side)
            lx0, ly0 = cx0 - x, cy0 - y
            sub_m = m[ly0:ly0 + cy1 - cy0, lx0:lx0 + cx1 - cx0]
            sub_l = la[ly0:ly0 + cy1 - cy0, lx0:lx0 + cx1 - cx0]
            on = sub_m != 2
            canvas[cy0:cy1, cx0:cx1][on] = sub_l[on]
            lab[cy0:cy1, cx0:cx1][on] = sub_m[on]   # 0 leaf, 1 lesion, 3 ignore; pasted background stays 0
            img = Image.fromarray(canvas)
        if self.train:
            img = photometric(img, rng)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64))


def seg_loss(logit, lab, pos_weight: float):
    valid = (lab != 3).float()
    tgt = (lab == 1).float()
    lg = logit[:, 0]
    bce = F.binary_cross_entropy_with_logits(lg, tgt, weight=valid, reduction="sum",
                                             pos_weight=torch.tensor(pos_weight, device=lg.device))
    bce = bce / valid.sum().clamp(min=1)
    p = torch.sigmoid(lg) * valid
    inter = (p * tgt).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + (tgt * valid).sum() + 1)
    return bce + dice


@torch.no_grad()
def eval_pv(net, dl, device):
    net.eval()
    tp = fp = fn = 0
    for x, lab in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            pr = torch.sigmoid(net(x.to(device)).float())[:, 0].cpu() >= 0.5
        valid = lab != 3
        t = lab == 1
        tp += int((pr & t & valid).sum()); fp += int((pr & ~t & valid).sum()); fn += int((~pr & t).sum())
    return {"iou": tp / max(1, tp + fp + fn), "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}


@torch.no_grad()
def eval_field(net, rows: pd.DataFrame, device, long_side: int, imgs: dict, thr: float = 0.5):
    from sklearn.metrics import roc_auc_score
    net.eval()
    out = []
    for r in rows.itertuples():
        prob = segment(net, imgs[r.path], long_side, device)
        out.append((r.source, r.disease != "healthy", float((prob >= thr).mean()), float(np.percentile(prob, 99))))
    d = pd.DataFrame(out, columns=["source", "diseased", "lesion_share", "p99"])
    res = {}
    for s, g in d.groupby("source"):
        if g.diseased.nunique() == 2:
            res[s] = {"auc_share": float(roc_auc_score(g.diseased, g.lesion_share)),
                      "auc_p99": float(roc_auc_score(g.diseased, g.p99)),
                      "share_diseased": float(g[g.diseased].lesion_share.mean()),
                      "share_healthy": float(g[~g.diseased].lesion_share.mean()), "n": int(len(g))}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, type=Path, help="masks.csv from lesion_masks.py")
    ap.add_argument("--manifest", required=True, type=Path, help="combined manifest (field photos: backgrounds, val)")
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--name", default="lesionseg")
    ap.add_argument("--encoder", default="efficientnet_b0")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-epoch", type=int, default=10000)
    ap.add_argument("--neg-share", type=float, default=0.25)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--val-pv", type=int, default=1500)
    ap.add_argument("--val-field-per-source", type=int, default=400)
    ap.add_argument("--field-long-side", type=int, default=640)
    ap.add_argument("--scale-min", type=float, default=0.45, help="pasted leaf side / canvas, lower bound")
    ap.add_argument("--scale-max", type=float, default=1.05, help="upper bound (v2: 2.5, leaf larger than the view)")
    ap.add_argument("--bg-max-brown", type=float, default=1.0, help="v2: 0.3 = redraw backgrounds with more soil")
    ap.add_argument("--eval-thr", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = datetime.now().strftime("%Y%m%d-%H%M") + f"_{a.name}"
    out = a.runs / run_id
    out.mkdir(parents=True, exist_ok=True)

    masks = pd.read_csv(a.masks)
    man = pd.read_csv(a.manifest)
    man = man[man.keep == 1]
    field = man[man.domain == "field"]
    healthy = field[field.disease == "healthy"]
    bg_tr = healthy[healthy.split == "train"].orig_path.tolist()
    bg_va = healthy[healthy.split == "val"].orig_path.tolist()
    lv_tr = masks[masks.split == "train"]
    lv_va = masks[masks.split == "val"].sample(min(a.val_pv, (masks.split == "val").sum()), random_state=a.seed)
    fv = pd.concat([g.sample(min(len(g), a.val_field_per_source), random_state=a.seed)
                    for _, g in field[field.split == "val"].groupby("source")])
    print(f"device={device} PV train leaves {len(lv_tr)} (healthy {lv_tr.healthy.mean():.0%}), backgrounds "
          f"{len(bg_tr)} train / {len(bg_va)} val, PV val {len(lv_va)}, field val {len(fv)} "
          f"({fv.source.value_counts().to_dict()})")
    # field val photos decoded once (smaller copy, enough for the long_side used)
    fimgs = {r.path: load_rgb(r.orig_path, short=a.field_long_side) for r in fv.itertuples()}

    cfg = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "run_id": run_id,
           "started": datetime.now().isoformat(), "n_leaves_train": len(lv_tr), "n_bg_train": len(bg_tr)}
    try:
        cfg["git"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        pass
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    sc = (a.scale_min, a.scale_max)
    ds_tr = PasteSet(lv_tr, bg_tr, a.per_epoch, a.neg_share, a.size, a.seed, scale=sc, bg_max_brown=a.bg_max_brown)
    ds_va = PasteSet(lv_va, bg_va, len(lv_va), 0.0, a.size, a.seed + 1, train=False, scale=sc,
                     bg_max_brown=a.bg_max_brown)
    dl_va = DataLoader(ds_va, a.bs, num_workers=a.workers)
    net = LesionNet(a.encoder, pretrained=True).to(device)
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": a.lr * 0.3},
                             {"params": list(net.lat.parameters()) + list(net.head.parameters()), "lr": a.lr}],
                            weight_decay=1e-4)
    steps = a.epochs * (a.per_epoch // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.3, a.lr], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    hist, best = [], -1.0
    for ep in range(1, a.epochs + 1):
        ds_tr.epoch = ep
        dl_tr = DataLoader(ds_tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                           pin_memory=device.type == "cuda", persistent_workers=False)
        net.train(); t0 = time.time(); tot = 0.0
        for x, lab in dl_tr:
            x, lab = x.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logit = net(x)
            loss = seg_loss(logit.float(), lab, a.pos_weight)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step(); tot += loss.item()
        pv = eval_pv(net, dl_va, device)
        fd = eval_field(net, fv, device, a.field_long_side, fimgs, a.eval_thr)
        auc = float(np.mean([v["auc_share"] for v in fd.values()])) if fd else 0.0
        score = pv["iou"] + auc
        row = {"epoch": ep, "loss": tot / max(1, len(dl_tr)), **{f"pv_{k}": v for k, v in pv.items()},
               "field_auc_mean": auc, **{f"{s}_{k}": v for s, d in fd.items() for k, v in d.items()}, "score": score}
        hist.append(row)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        print(f"ep {ep:02d} loss {row['loss']:.3f} PV IoU {pv['iou']:.3f} (P {pv['precision']:.2f} R {pv['recall']:.2f}) "
              f"field AUC " + " ".join(f"{s} {d['auc_share']:.3f}" for s, d in fd.items()) + f" ({time.time()-t0:.0f}s)",
              flush=True)
        if score > best:
            best = score
            torch.save(net.state_dict(), out / "best.pt")
            (out / "metrics.json").write_text(json.dumps({"epoch": ep, "pv_val": pv, "field_val": fd,
                                                          "score": score}, indent=2))
    cfg["finished"] = datetime.now().isoformat(); cfg["best_score"] = best
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"run saved to {out}")


if __name__ == "__main__":
    main()
