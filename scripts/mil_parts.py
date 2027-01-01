#!/usr/bin/env python3
"""E2 -> parts: the attention map of an attention-MIL run (mil_models.py) as weakly supervised "indicative parts".

For each photo: attention over the feature-map grid (e.g. 20x15 for 640x480), upsampled; the top-k windows by mean
attention (lesion_seg.find_parts with lesions switched off) become the parts. Outputs
  <out>/preview_<source>.jpg  photo | attention overlay | top-3 parts, with the prediction (val photos, fixed seed)
  <out>/parts.csv + <out>/parts/<split>/<row>_<k>.jpg  (with --all; same format as build_parts.py, so
                                                         train.py --parts-csv can use MIL parts for step 3)

    python scripts/mil_parts.py --run path/to/runs/<mil run> --manifest path/to/data/paddy_doctor/manifest.csv \
        --out path/to/analysis/mil_parts/<run> [--all]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from common import eval_tf, load_image, load_run_model
from lesion_seg import crop_part, find_parts


@torch.no_grad()
def attention(model, im: Image.Image, hw, device):
    x = eval_tf(hw)(im)[None].to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits, a = model(x, return_attn=True)
    a = a.float()[0]
    up = F.interpolate(a[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    up = (up / up.max().clamp(min=1e-9)).cpu().numpy()
    return logits.float().softmax(1)[0].cpu().numpy(), up


def oriented(im: Image.Image, hw):
    portrait = hw[0] > hw[1]
    return im.transpose(Image.Transpose.ROTATE_90) if (im.height > im.width) != portrait else im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window", type=float, default=0.3, help="part side / photo short side")
    ap.add_argument("--n-preview", type=int, default=12)
    ap.add_argument("--all", action="store_true", help="write parts for every photo of the manifest")
    ap.add_argument("--part-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels, cfg = load_run_model(a.run, device)
    hw = tuple(cfg["input_hw"])
    df = pd.read_csv(a.manifest)
    df = df[df.keep == 1].reset_index(drop=True)
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for src, g in df[df.split == "val"].groupby("source"):
        pick = g.groupby("label").sample(1, random_state=a.seed).head(a.n_preview)
        rows = []
        for r in pick.itertuples():
            im = oriented(load_image(r.orig_path), hw)
            p, att = attention(model, im, hw, device)
            pr = find_parts(im.size, att, k=a.k, thr=2.0, window=a.window)   # thr > 1: windows only
            h = 320; f = h / im.height; w = round(im.width * f)
            left = im.resize((w, h)); d = ImageDraw.Draw(left)
            for k, q in enumerate(pr.parts, 1):
                d.rectangle([v * f for v in q.box], outline=(255, 40, 40), width=3)
                d.text((q.box[0] * f + 4, q.box[1] * f + 2), str(k), fill=(255, 40, 40), font=font)
            am = np.asarray(Image.fromarray((att * 255).astype(np.uint8)).resize((w, h))) / 255.0
            base = np.asarray(im.resize((w, h))).astype(float)
            ov = base * (1 - 0.65 * am[..., None]) + np.array([255, 0, 255]) * 0.65 * am[..., None]
            row = Image.new("RGB", (2 * w + 3 * 155 + 30, h + 22), "white")
            row.paste(left, (0, 22)); row.paste(Image.fromarray(ov.clip(0, 255).astype(np.uint8)), (w + 10, 22))
            for k, q in enumerate(pr.parts):
                row.paste(crop_part(im, q.box, 150), (2 * w + 20 + k * 155, 22))
            pred = labels[int(p.argmax())]
            ImageDraw.Draw(row).text((4, 3), f"true {r.label}   pred {pred} ({p.max():.2f})"
                                     + ("" if pred == r.label else "   WRONG"), fill="black", font=font)
            rows.append(row)
        cols = 2
        rw, rh = max(x.width for x in rows), max(x.height for x in rows)
        sheet = Image.new("RGB", (cols * rw, ((len(rows) + cols - 1) // cols) * rh), "white")
        for j, x in enumerate(rows):
            sheet.paste(x, ((j % cols) * rw, (j // cols) * rh))
        sheet.save(a.out / f"preview_{src}.jpg", quality=85)
        print(f"wrote {a.out / f'preview_{src}.jpg'}")

    if a.all:
        recs = []
        for i, r in df.iterrows():
            im = oriented(load_image(r.orig_path), hw)
            _, att = attention(model, im, hw, device)
            pr = find_parts(im.size, att, k=a.k, thr=2.0, window=a.window)
            rec = {"relpath": r.relpath, "n_leaves": 0, "n_lesions": 0, "lesion_frac": 0.0,
                   "max_prob": float(att.max()), "region": "mil_attention"}
            for k, q in enumerate(pr.parts, 1):
                rel = Path("parts") / r.split / f"{i // 1000:03d}" / f"{i:07d}_{k}.jpg"   # exFAT: small folders
                (a.out / rel.parent).mkdir(parents=True, exist_ok=True)
                crop_part(im, q.box, a.part_size).save(a.out / rel, quality=90)
                rec.update({f"part_{k}": str(a.out / rel), f"kind_{k}": "attention",
                            f"box_{k}": json.dumps([round(v, 1) for v in q.box])})
            recs.append(rec)
            if i % 2000 == 0:
                print(f"{i}/{len(df)}", flush=True)
        pd.DataFrame(recs).to_csv(a.out / "parts.csv", index=False)
        print(f"wrote {a.out / 'parts.csv'} ({len(recs)} photos)")


if __name__ == "__main__":
    main()
