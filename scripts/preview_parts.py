#!/usr/bin/env python3
"""Contact sheets of steps 1-2 on field val photos, one sheet per source: photo with leaf boxes (yellow) and parts
(red = lesion, blue = filler window) | lesion probability (magenta) | the 3 part crops. Same photos for every
segmenter (fixed seed), so v1 and v2 can be compared side by side.

    python scripts/preview_parts.py --manifest path/to/manifest.csv --segmenter path/to/runs/<lesionseg run> \
        --leaf-finder path/to/registry/leaf-detector --out path/to/analysis/parts_preview/v1 [--thr 0.3 --veg-sources paddy_doctor]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from lesion_seg import crop_part, find_parts, load_segmenter, segment, vegetation_mask

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--segmenter", required=True, type=Path)
    ap.add_argument("--leaf-finder", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--veg-sources", nargs="*", default=[])
    ap.add_argument("--leaf-sources", nargs="*", default=["plantdoc", "cotton"])
    ap.add_argument("--n", nargs=2, type=int, default=[5, 1], help="diseased, healthy photos per source")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--long-side", type=int, default=640)
    a = ap.parse_args()

    from leaves import LeafFinder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_segmenter(a.segmenter, dev)
    finder = LeafFinder(a.leaf_finder)
    man = pd.read_csv(a.manifest)
    man = man[(man.keep == 1) & (man.split == "val") & (man.domain == "field")]
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    a.out.mkdir(parents=True, exist_ok=True)
    for src, g in man.groupby("source"):
        pick = pd.concat([g[g.disease != "healthy"].sample(a.n[0], random_state=a.seed),
                          g[g.disease == "healthy"].sample(a.n[1], random_state=a.seed)])
        rows = []
        for r in pick.itertuples():
            im = ImageOps.exif_transpose(Image.open(r.orig_path)).convert("RGB")
            W, H = im.size
            boxes = []
            if src in a.leaf_sources:
                for x1, y1, x2, y2, s in finder.find(im):
                    dx, dy = (x2 - x1) * 0.05, (y2 - y1) * 0.05
                    boxes.append((max(0, x1 - dx), max(0, y1 - dy), min(W, x2 + dx), min(H, y2 + dy), s))
            prob = segment(net, im, a.long_side, dev)
            veg = vegetation_mask(im, prob.shape) if src in a.veg_sources else None
            pr = find_parts(im.size, prob, leaf_boxes=boxes or None, thr=a.thr, allowed=veg)
            h = 300; f = h / H; w = round(W * f)
            left = im.resize((w, h)); d = ImageDraw.Draw(left)
            for b in boxes:
                d.rectangle([b[0] * f, b[1] * f, b[2] * f, b[3] * f], outline=(255, 230, 0), width=2)
            for k, p in enumerate(pr.parts, 1):
                c = (255, 40, 40) if p.kind == "lesion" else (60, 140, 255)
                d.rectangle([v * f for v in p.box], outline=c, width=3)
                d.text((p.box[0] * f + 4, p.box[1] * f + 2), str(k), fill=c, font=font)
            pm = np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize((w, h))) / 255.0
            if veg is not None:   # dim what the vegetation mask excludes
                vm = np.asarray(Image.fromarray(veg.astype(np.uint8) * 255).resize((w, h))) > 127
                pm = pm * vm
            base = np.asarray(im.resize((w, h))).astype(float)
            ov = base * (1 - 0.6 * pm[..., None]) + np.array([255, 0, 255]) * 0.6 * pm[..., None]
            row = Image.new("RGB", (w * 2 + 3 * 155 + 30, h + 24), "white")
            row.paste(left, (0, 24)); row.paste(Image.fromarray(ov.clip(0, 255).astype(np.uint8)), (w + 10, 24))
            for k, p in enumerate(pr.parts):
                row.paste(crop_part(im, p.box, 150), (2 * w + 20 + k * 155, 24))
            ImageDraw.Draw(row).text((4, 3), f"{r.label}   leaves {len(boxes)}  lesions {pr.n_lesions}  parts: "
                                     + ", ".join(p.kind for p in pr.parts), fill="black", font=font)
            rows.append(row)
        sheet = Image.new("RGB", (max(x.width for x in rows), sum(x.height for x in rows)), "white")
        y = 0
        for x in rows:
            sheet.paste(x, (0, y)); y += x.height
        sheet.save(a.out / f"parts_{src}.jpg", quality=85)
        print(f"wrote {a.out / f'parts_{src}.jpg'}")


if __name__ == "__main__":
    main()
