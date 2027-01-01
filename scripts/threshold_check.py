#!/usr/bin/env python3
"""Choose the near-duplicate threshold by eye.

Finds ALL image pairs within pHash Hamming distance <= --max-d in a manifest (any split), then writes:
  threshold/pair_counts.csv   per distance d: pairs at exactly d, cumulative pairs <= d, how many are cross-class,
                              images involved, and the largest union-find group if d were the threshold
  threshold/pairs.csv         every pair (path_a, path_b, label_a, label_b, distance)
  threshold/sheet_d<k>.jpg    up to --per-d random pairs at exactly distance k, side by side
                              (red caption = the two images have different labels)

    python scripts/threshold_check.py --manifest data/pv15_none/manifest.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def all_pairs(h: np.ndarray, max_d: int, chunk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ii, jj, dd = [], [], []
    for s in range(0, len(h), chunk):
        d = popcount(h[s:s + chunk, None] ^ h[None, :]).astype(np.int16)
        r, c = np.nonzero(d <= max_d)
        r = r + s
        keep = c > r                                   # each unordered pair once, no self-pairs
        ii.append(r[keep]); jj.append(c[keep]); dd.append(d[r[keep] - s, c[keep]])
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(dd)


def largest_group(n: int, i: np.ndarray, j: np.ndarray) -> int:
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(i, j):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(x) for x in range(n)])
    return int(np.bincount(roots).max()) if n else 0


def sheet(rows: pd.DataFrame, path: Path, title: str, thumb: int = 128, cols: int = 4):
    pair_w, cap = 2 * thumb + 6, 16
    n = len(rows)
    nrows = max(1, -(-n // cols))
    img = Image.new("RGB", (cols * (pair_w + 12), 24 + nrows * (thumb + cap + 8)), "white")
    dr = ImageDraw.Draw(img)
    dr.text((6, 4), title, fill="black")
    for k, r in enumerate(rows.itertuples()):
        x = (k % cols) * (pair_w + 12) + 6
        y = 24 + (k // cols) * (thumb + cap + 8)
        for m, p in enumerate((r.path_a, r.path_b)):
            try:
                t = Image.open(p).convert("RGB")
                t.thumbnail((thumb, thumb))
                img.paste(t, (x + m * (thumb + 6), y))
            except Exception as e:  # unreadable image
                dr.text((x + m * (thumb + 6), y), f"err {e}"[:20], fill="red")
        cross = r.label_a != r.label_b
        txt = (f"{r.label_a[:14]} | {r.label_b[:14]}" if cross else r.label_a[:30])
        dr.text((x, y + thumb + 2), txt, fill="red" if cross else "black")
    img.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--max-d", type=int, default=8)
    ap.add_argument("--per-d", type=int, default=48, help="pairs per contact sheet")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    df = df[(df.keep == 1) & df.phash.notna()].reset_index(drop=True)
    path_col = "orig_path" if "orig_path" in df else "path"   # view the original image, not the resized cache
    h = np.array([int(x, 16) for x in df.phash], dtype=np.uint64)
    i, j, d = all_pairs(h, a.max_d, a.chunk)
    pairs = pd.DataFrame({"path_a": df[path_col].values[i], "path_b": df[path_col].values[j],
                          "label_a": df.label.values[i], "label_b": df.label.values[j], "distance": d})
    out = a.manifest.parent / "threshold"
    out.mkdir(exist_ok=True)
    pairs.sort_values("distance").to_csv(out / "pairs.csv", index=False)

    rows = []
    for k in range(a.max_d + 1):
        at, upto = pairs[pairs.distance == k], pairs[pairs.distance <= k]
        sel = d <= k
        rows.append({"d": k, "pairs_at_d": len(at), "pairs_le_d": len(upto),
                     "cross_class_le_d": int((upto.label_a != upto.label_b).sum()),
                     "images_in_pairs_le_d": int(len(np.union1d(i[sel], j[sel]))),
                     "largest_group_le_d": largest_group(len(df), i[sel], j[sel])})
        if len(at):
            sample = at.sample(min(a.per_d, len(at)), random_state=a.seed)
            sheet(sample, out / f"sheet_d{k}.jpg",
                  f"pHash distance = {k}: {len(sample)} random of {len(at)} pairs (red caption = different labels)")
    counts = pd.DataFrame(rows)
    counts.to_csv(out / "pair_counts.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"manifest": str(a.manifest), "images": int(len(df)),
                                                   "counts": rows}, indent=2))
    print(f"{len(df)} images")
    print(counts.to_string(index=False))
    print(f"Contact sheets and CSVs in {out}")


if __name__ == "__main__":
    main()
