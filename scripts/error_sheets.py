"""Contact sheets of a run's test errors for hand sorting (phase 7), plus an automatic breakdown:
wrong crop / healthy vs diseased swapped / wrong disease of the right crop, confidence and photo size.

    python scripts/error_sheets.py --run $PD_DATA/runs/20261209-1620_pvleaf_convnext-lr1e-4_s0 \
        --manifest $PD_DATA/data/pv38lg_pd_paddy_cotton/manifest.csv --source plantdoc --out $PD_DATA/analysis/errors_convnext
Each tile: the original photo, numbered; error_list.csv has the same numbers (for writing the hand labels).
"""
import argparse
import textwrap
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def norm(s):
    return s.str.replace("\\", "/", regex=False).str.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source", default="plantdoc")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-sheet", type=int, default=20)
    ap.add_argument("--tile", type=int, default=300)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(a.manifest, usecols=["path", "orig_path"])
    mp = dict(zip(norm(m.path), m.orig_path))
    p = pd.read_csv(a.run / "predictions.csv")
    p = p[p.source == a.source].copy()
    p["orig"] = norm(p.path).map(mp)
    p["ok"] = p.label == p.pred
    crop = lambda s: s.str.split("__").str[0]
    healthy = lambda s: s.str.endswith("__healthy")
    e = p[~p.ok].copy()
    e["kind"] = "wrong disease, right crop"
    e.loc[crop(e.label) != crop(e.pred), "kind"] = "wrong crop"
    same = crop(e.label) == crop(e.pred)
    e.loc[same & healthy(e.label), "kind"] = "healthy called diseased"
    e.loc[same & healthy(e.pred), "kind"] = "diseased called healthy"
    sizes = []
    for f in e.orig:
        try:
            sizes.append(min(Image.open(f).size))
        except Exception:
            sizes.append(None)
    e["short_side"] = sizes
    e = e.sort_values(["kind", "label"]).reset_index(drop=True)
    e.index += 1
    e[["label", "pred", "confidence", "kind", "short_side", "orig"]].to_csv(a.out / "error_list.csv", index_label="n")

    print(f"{a.source}: {len(p)} test photos, {len(e)} wrong ({len(e) / len(p):.1%})")
    print(e.kind.value_counts().to_string())
    print("\nmedian confidence: right %.2f, wrong %.2f" % (p[p.ok].confidence.median(), e.confidence.median()))
    print("short side <= 448 px: wrong %.0f%%, all %s" % (100 * (e.short_side <= 448).mean(), "see above"))
    print("\nmost frequent confusions:")
    print(e.groupby(["label", "pred"]).size().sort_values(ascending=False).head(12).to_string())

    font = ImageFont.load_default()
    T, cols = a.tile, 5
    for s in range(0, len(e), a.per_sheet):
        chunk = e.iloc[s:s + a.per_sheet]
        rows = -(-len(chunk) // cols)
        sheet = Image.new("RGB", (cols * T, rows * (T + 42)), "white")
        d = ImageDraw.Draw(sheet)
        for k, (n, r) in enumerate(chunk.iterrows()):
            x, y = (k % cols) * T, (k // cols) * (T + 42)
            try:
                im = Image.open(r.orig).convert("RGB")
                im.thumbnail((T - 4, T - 4))
                sheet.paste(im, (x + (T - im.width) // 2, y + (T - im.height) // 2))
            except Exception:
                d.text((x + 5, y + 5), "missing", fill="red", font=font)
            txt = f"{n}. T {r.label}  P {r.pred} ({r.confidence:.2f})  {r.short_side}px"
            for j, line in enumerate(textwrap.wrap(txt, 52)[:3]):
                d.text((x + 3, y + T + 1 + 13 * j), line, fill="black", font=font)
        sheet.save(a.out / f"errors_{s // a.per_sheet + 1:02d}.jpg", quality=85)
    print(f"\nsheets: {a.out}")


if __name__ == "__main__":
    main()
