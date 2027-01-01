"""Label audit of PlantDoc photos in the look-alike classes (phase 7). Does NOT change any data.

1. near-duplicates (pHash distance <= --max-dist) across all PlantDoc splits whose labels differ -> dup_conflicts.csv
   (and duplicates that cross splits, a leak, with the same label -> dup_cross_split.csv)
2. contact sheets of the TRAIN photos of the given classes, numbered, for hand review -> sheets/<class>_NN.jpg and
   audit_list.csv (n, relpath, label, split). Hand decisions go into a separate corrections CSV (relpath, action, new_label,
   reason) that train.py-side tooling can apply to a COPY of the manifest.

    python scripts/audit_labels.py --manifest $PD_DATA/data/pvall_leaf/manifest.csv --out $PD_DATA/analysis/label_audit \
        --classes potato__early_blight potato__late_blight ...
"""
import argparse
import textwrap
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--source", default="plantdoc")
    ap.add_argument("--max-dist", type=int, default=6)
    ap.add_argument("--per-sheet", type=int, default=30)
    ap.add_argument("--tile", type=int, default=260)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.manifest)
    m = m[(m.keep == 1) & (m.source == a.source)].reset_index(drop=True)

    # 1. duplicates across all splits of this source
    hs = [imagehash.phash(Image.open(f).convert("RGB")) for f in m.orig_path.fillna(m.path)]
    H = np.array([h.hash.flatten() for h in hs], bool)
    rows = []
    for i in range(len(m)):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.nonzero(d <= a.max_dist)[0] + i + 1:
            rows.append({"a": m.relpath[i], "b": m.relpath[j], "label_a": m.label[i], "label_b": m.label[j],
                         "split_a": m.split[i], "split_b": m.split[j], "dist": int(d[j - i - 1])})
    dups = pd.DataFrame(rows, columns=["a", "b", "label_a", "label_b", "split_a", "split_b", "dist"])
    conf = dups[dups.label_a != dups.label_b]
    cross = dups[(dups.label_a == dups.label_b) & (dups.split_a != dups.split_b)]
    conf.to_csv(a.out / "dup_conflicts.csv", index=False)
    cross.to_csv(a.out / "dup_cross_split.csv", index=False)
    print(f"{a.source}: {len(m)} photos, {len(dups)} near-duplicate pairs; {len(conf)} with different labels; "
          f"{len(cross)} same label across splits")
    if len(conf):
        print(conf.groupby(["label_a", "label_b"]).size().sort_values(ascending=False).head(15).to_string())

    # 2. sheets of the train photos in the audited classes
    t = m[(m.split == "train") & m.label.isin(a.classes)].sort_values(["label", "relpath"]).reset_index(drop=True)
    t.index += 1
    t[["relpath", "label", "split", "orig_path"]].to_csv(a.out / "audit_list.csv", index_label="n")
    font = ImageFont.load_default()
    T, cols = a.tile, 6
    (a.out / "sheets").mkdir(exist_ok=True)
    for lab, g in t.groupby("label"):
        for s in range(0, len(g), a.per_sheet):
            chunk = g.iloc[s:s + a.per_sheet]
            rws = -(-len(chunk) // cols)
            sheet = Image.new("RGB", (cols * T, rws * (T + 16) + 22), "white")
            d = ImageDraw.Draw(sheet)
            d.text((4, 4), f"TRAIN label: {lab}", fill="black", font=font)
            for k, (n, r) in enumerate(chunk.iterrows()):
                x, y = (k % cols) * T, 22 + (k // cols) * (T + 16)
                im = Image.open(r.orig_path if isinstance(r.orig_path, str) else r.path).convert("RGB")
                im.thumbnail((T - 4, T - 4))
                sheet.paste(im, (x + (T - im.width) // 2, y + (T - im.height) // 2))
                d.text((x + 3, y + T + 1), str(n), fill="red", font=font)
            sheet.save(a.out / "sheets" / f"{lab}_{s // a.per_sheet + 1:02d}.jpg", quality=82)
    print(f"{len(t)} train photos in {t.label.nunique()} classes -> {a.out / 'sheets'}")


if __name__ == "__main__":
    main()
