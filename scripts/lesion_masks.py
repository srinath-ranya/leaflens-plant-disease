#!/usr/bin/env python3
"""Lesion pseudo-masks from PlantVillage's segmented release (phase 7, step 2; FIELD_ACCURACY_SURVEY.md §5a).

No new data: PlantVillage ships each leaf on a black background ("segmented"), which gives an exact leaf mask.
Inside the leaf, pixels that are not leaf-green are marked as lesion:
  - hue below --hue-max (yellow, brown, orange, red: chlorosis and necrosis) with saturation >= --sat-min, or
  - saturation below --grey-sat and value above --grey-val (grey / white: mildew, late-blight grey, scab).
Leaves from *healthy* classes get an empty lesion mask whatever the rule says, and the rule's false-alarm rate on
them is printed so the thresholds can be checked (a healthy leaf should have ~0% lesion pixels).

Mask PNG values: 0 = leaf, not lesion; 1 = lesion; 2 = not leaf (PlantVillage's black background);
3 = ignore: on a *diseased* leaf, pixels the rule does not call lesion but that are not clearly green either
(diffuse symptoms such as mosaic or mites are not caught by the rule), and a 2 px ring around each lesion.
Clearly green = hue in [--green-lo, --green-hi] and saturation >= --green-sat.
Writes  <out>/masks/<split>/<n>.png, <out>/masks.csv (path, mask, label, healthy, split, lesion_frac) and
<out>/preview.jpg (photo | mask overlay) for a visual check.

    python scripts/lesion_masks.py --manifest path/to/data/pv38lg_pd_paddy_cotton/manifest.csv \
        --segmented-root "path/to/plantvillage dataset/segmented" --out path/to/data/lesion_seg
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hsv

RULE = {"bg_max": 18, "hue_max": 0.165, "sat_min": 0.22, "grey_sat": 0.16, "grey_val": 0.35, "min_px": 10,
        "green_lo": 0.19, "green_hi": 0.47, "green_sat": 0.2}


def leaf_mask(seg: np.ndarray, bg_max: int) -> np.ndarray:
    """the leaf in a PlantVillage segmented image: non-black, holes filled, largest component, edge eroded 2 px."""
    m = seg.max(2) > bg_max
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_fill_holes(m)
    return ndi.binary_erosion(m, iterations=2)


def lesion_rule(rgb: np.ndarray, leaf: np.ndarray, r: dict = RULE) -> np.ndarray:
    """colour rule inside the leaf mask: not leaf-green -> lesion. rgb uint8 HxWx3."""
    hsv = rgb2hsv(rgb)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    brown_yellow = ((h < r["hue_max"]) | (h > 0.85)) & (s >= r["sat_min"]) & (v > 0.08)
    grey_white = (s < r["grey_sat"]) & (v > r["grey_val"])
    les = (brown_yellow | grey_white) & leaf
    les = ndi.binary_opening(les, iterations=1)
    lab, n = ndi.label(les)
    if n:
        sizes = ndi.sum(les, lab, range(1, n + 1))
        les = np.isin(lab, 1 + np.flatnonzero(sizes >= r["min_px"]))
    return les


def clear_green(rgb: np.ndarray, r: dict = RULE) -> np.ndarray:
    hsv = rgb2hsv(rgb)
    return (hsv[..., 0] >= r["green_lo"]) & (hsv[..., 0] <= r["green_hi"]) & (hsv[..., 1] >= r["green_sat"])


def segmented_path(orig: str, seg_root: Path) -> Path:
    p = Path(orig)
    return seg_root / p.parent.name / (p.stem + "_final_masked.jpg")


def one(args):
    i, orig, seg_root, healthy, out_png, rule = args
    sp = segmented_path(orig, seg_root)
    if not sp.exists():
        return i, None, None, None
    seg = np.asarray(Image.open(sp).convert("RGB"))
    leaf = leaf_mask(seg, rule["bg_max"])
    les = lesion_rule(seg, leaf, rule)
    raw_frac = float(les.sum() / max(1, leaf.sum()))
    if healthy:
        les[:] = False
        m = np.where(leaf, 0, 2).astype(np.uint8)
    else:
        unsure = leaf & ~les & (~clear_green(seg, rule) | ndi.binary_dilation(les, iterations=2))
        m = np.where(leaf, np.where(les, 1, np.where(unsure, 3, 0)), 2).astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m).save(out_png)
    return i, str(sp), float(les.sum() / max(1, leaf.sum())), raw_frac


def preview(df: pd.DataFrame, out: Path, n: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    pick = pd.concat([g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("healthy")])
    tiles = []
    for r in pick.itertuples():
        im = np.asarray(Image.open(r.segmented).convert("RGB").resize((160, 160)))
        m = np.asarray(Image.open(r.mask).resize((160, 160), Image.NEAREST))
        ov = im.copy()
        ov[m == 1] = (0.4 * ov[m == 1] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
        ov[m == 3] = (0.6 * ov[m == 3] + 0.4 * np.array([0, 160, 255])).astype(np.uint8)
        tiles.append(np.concatenate([im, ov], 0))
    cols = 8
    rows = [np.concatenate(tiles[k:k + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[k:k + cols])), 1)
            for k in range(0, len(tiles), cols)]
    Image.fromarray(np.concatenate(rows, 0)).save(out, quality=90)
    del rng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path, help="combined manifest; PlantVillage rows are used")
    ap.add_argument("--segmented-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sources", nargs="*", default=["pv38"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="debug: at most N images")
    for k, v in RULE.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args()
    rule = {k: getattr(a, k) for k in RULE}

    df = pd.read_csv(a.manifest)
    df = df[(df.keep == 1) & df.source.isin(a.sources)].reset_index(drop=True)
    if a.limit:
        df = df.sample(a.limit, random_state=0).reset_index(drop=True)
    df["healthy"] = df.disease.eq("healthy")
    df["mask"] = [str(a.out / "masks" / s / f"{i:07d}.png") for i, s in zip(df.index, df.split)]
    jobs = [(i, r.orig_path, a.segmented_root, r.healthy, Path(r["mask"]), rule) for i, r in df.iterrows()]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (i, sp, frac, raw) in enumerate(ex.map(one, jobs, chunksize=64)):
            res[i] = (sp, frac, raw)
            if k % 5000 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    df["segmented"] = [res[i][0] for i in df.index]
    df["lesion_frac"] = [res[i][1] for i in df.index]
    df["rule_frac"] = [res[i][2] for i in df.index]
    miss = df.segmented.isna()
    print(f"no segmented file for {miss.sum()} of {len(df)} images (dropped)")
    df = df[~miss]
    cols = ["path", "orig_path", "segmented", "mask", "label", "crop", "disease", "healthy", "split", "source",
            "lesion_frac", "rule_frac"]
    a.out.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(a.out / "masks.csv", index=False)
    s = df.groupby("healthy").rule_frac.describe(percentiles=[0.5, 0.9])
    print("colour-rule lesion share of leaf pixels (healthy rows = false alarms; they are zeroed in the masks):")
    print(s.round(4).to_string())
    print(df[~df.healthy].groupby("label").rule_frac.median().round(3).sort_values().to_string())
    (a.out / "rule.json").write_text(pd.Series(rule).to_json(indent=1))
    preview(df, a.out / "preview.jpg")
    print(f"wrote {a.out / 'masks.csv'} ({len(df)} masks) and preview.jpg")


if __name__ == "__main__":
    main()
