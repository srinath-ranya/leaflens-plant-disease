#!/usr/bin/env python3
"""Steps 1-2 of the leaf -> lesion -> classifier pipeline over every photo of a manifest (phase 7).

For each photo (original resolution, not the 256 px copy):
  1. leaf: SSDLite leaf finder (backend/leaves.py) for --leaf-sources (PlantDoc, cotton). PlantVillage photos are
     one leaf already; for rice (Paddy) the leaf step is skipped (overlapping blades fill the frame, survey §5).
  2. lesion: the lesion segmenter on the photo at --long-side px; the top-k lesion parts inside the found leaves
     (lesion_seg.find_parts). Fewer than k lesions -> filled with the highest-scoring windows.
Each part is saved as a --part-size px JPEG; train.py --parts-csv composes them with the whole photo (step 3).

Writes <out>/parts/<split>/<row // 1000>/<row>_<k>.jpg (sub-folders of 1,000 photos: on exFAT, E: here, creating a
file scans the whole folder, and one folder of 86k files slowed the v1 build to a stop), <out>/parts.csv (relpath, part_1..k, kind_1..k, box_1..k, n_leaves,
n_lesions, lesion_frac, max_prob, region) and <out>/preview_<source>.jpg (2x2 composites, val photos).

    python scripts/build_parts.py --manifest path/to/data/pv38lg_pd_paddy_cotton/manifest.csv \
        --segmenter path/to/runs/<lesionseg run> --leaf-finder path/to/registry/leaf-detector --out path/to/data/parts_v1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from lesion_seg import compose, crop_part, find_parts, fit_long_side, load_segmenter, to_tensor, vegetation_mask

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


class PhotoSet(Dataset):
    """decodes the photo and runs the leaf finder (CPU, ONNX) in the loader workers; the GPU does the segmenter."""

    def __init__(self, df, leaf_sources, finder_dir, long_side, leaf_pad):
        self.df, self.leaf_sources, self.finder_dir, self.long_side, self.leaf_pad = (
            df.reset_index(drop=True), set(leaf_sources), finder_dir, long_side, leaf_pad)
        self.finder = None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        im = Image.open(r.orig_path)
        if im.format == "JPEG":
            im.draft("RGB", (2 * self.long_side, 2 * self.long_side))   # fast decode; still >= 2x the segmenter input
        im = ImageOps.exif_transpose(im).convert("RGB")
        boxes = []
        if r.source in self.leaf_sources:
            if self.finder is None:
                from leaves import LeafFinder
                self.finder = LeafFinder(Path(self.finder_dir))
            W, H = im.size
            for x1, y1, x2, y2, s in self.finder.find(im):
                # grow each leaf box a little: lesions often sit on the leaf edge
                dx, dy = (x2 - x1) * self.leaf_pad, (y2 - y1) * self.leaf_pad
                boxes.append((max(0, x1 - dx), max(0, y1 - dy), min(W, x2 + dx), min(H, y2 + dy), s))
        return i, im, boxes


def collate(b):
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--segmenter", required=True, type=Path, help="run folder from train_lesion_segmenter.py")
    ap.add_argument("--leaf-finder", required=True, type=Path, help="folder with model.onnx + meta.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--leaf-sources", nargs="*", default=["plantdoc", "cotton"])
    ap.add_argument("--sources", nargs="*", help="only these sources (default all)")
    ap.add_argument("--long-side", type=int, default=640, help="segmenter input size for field photos")
    ap.add_argument("--long-side-lab", type=int, default=320, help="for lab photos (PV leaves fill the 256 px frame; "
                    "the segmenter was trained on leaves of 0.45-1.05 x 320 px)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--leaf-pad", type=float, default=0.05)
    ap.add_argument("--veg-sources", nargs="*", default=[], help="v2: restrict lesions to (grown) green-plant pixels "
                    "for these sources, e.g. paddy_doctor (no leaf step, so soil and water are otherwise searched)")
    ap.add_argument("--part-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="debug: at most N photos per source")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.manifest)
    df = df[df.keep == 1]
    if a.sources:
        df = df[df.source.isin(a.sources)]
    if a.limit:
        df = pd.concat([g.sample(min(len(g), a.limit), random_state=0) for _, g in df.groupby("source")])
    df = df.reset_index(drop=True)
    net = load_segmenter(a.segmenter, device)
    (a.out / "parts").mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(a).items()},
                                                   "n_photos": len(df)}, indent=2))
    dl = DataLoader(PhotoSet(df, a.leaf_sources, a.leaf_finder, a.long_side, a.leaf_pad), batch_size=1,
                    num_workers=a.workers, collate_fn=collate)
    rows, t0 = [None] * len(df), time.time()
    prev = {}
    for n, [(i, im, boxes)] in enumerate(dl):
        r = df.iloc[i]
        x = to_tensor(fit_long_side(im, a.long_side_lab if r.domain == "lab" else a.long_side))[None].to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prob = torch.sigmoid(net(x).float())[0, 0].cpu().numpy()
        veg = vegetation_mask(im, prob.shape) if r.source in a.veg_sources else None
        pr = find_parts(im.size, prob, leaf_boxes=boxes or None, k=a.k, thr=a.thr, allowed=veg)
        rec = {"relpath": r.relpath, "n_leaves": len(boxes), "n_lesions": pr.n_lesions,
               "lesion_frac": round(pr.lesion_frac, 5), "max_prob": round(pr.max_prob, 4), "region": pr.region}
        crops = []
        for k, p in enumerate(pr.parts, 1):
            c = crop_part(im, p.box, a.part_size)
            rel = Path("parts") / r.split / f"{i // 1000:03d}" / f"{i:07d}_{k}.jpg"
            (a.out / rel.parent).mkdir(parents=True, exist_ok=True)
            c.save(a.out / rel, quality=90)
            crops.append(c)
            rec[f"part_{k}"] = str(a.out / rel)
            rec[f"kind_{k}"] = p.kind
            rec[f"box_{k}"] = json.dumps([round(v, 1) for v in p.box])
        rows[i] = rec
        if r.split == "val" and len(prev.setdefault(r.source, [])) < 24:
            prev[r.source].append(compose([im.resize((224, 224))] + crops, tile=112))
        if n % 2000 == 0:
            print(f"{n}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "parts.csv", index=False)
    for s, tiles in prev.items():
        cols = 6
        sheet = Image.new("RGB", (cols * 228, ((len(tiles) + cols - 1) // cols) * 228), "white")
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % cols) * 228, (j // cols) * 228))
        sheet.save(a.out / f"preview_{s}.jpg", quality=88)
    m = df[["relpath", "source", "disease"]].merge(out, on="relpath")
    m["diseased"] = m.disease != "healthy"
    summ = m.groupby(["source", "diseased"]).agg(n=("relpath", "size"), lesions=("n_lesions", "mean"),
                                                 lesion_frac=("lesion_frac", "mean"),
                                                 all_windows=("kind_1", lambda s: (s == "window").mean()),
                                                 leaves=("n_leaves", "mean")).round(4)
    print(summ.to_string())
    summ.reset_index().to_csv(a.out / "summary.csv", index=False)
    print(f"wrote {a.out / 'parts.csv'} ({len(out)} photos, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
