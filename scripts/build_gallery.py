#!/usr/bin/env python3
"""Build the web app's sample gallery: a few TEST images per class from licence-cleared sources, resized, with credits.

    python scripts/build_gallery.py --manifest path/to/data/pv38lg_pd_paddy_cotton/manifest.csv --out path/to/registry/gallery

Licences (checked 8 Dec 2026):
  pv38      PlantVillage, Kaggle mirror abdallahalidev/plantvillage-dataset: CC BY-NC-SA 4.0 (authors' 2026 HF release: CC BY-SA 3.0)
  plantdoc  CC BY 4.0
  cotton    Mendeley 74jsdxtmx2: CC BY 4.0
  paddy_doctor  NOT included: Kaggle competition terms, redistribution not checked
Images stay out of git: the gallery is written next to the exported models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

CREDITS = {
    "pv38": {"name": "PlantVillage", "licence": "CC BY-NC-SA 4.0",
             "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
             "text": "PlantVillage Dataset (Hughes & Salathé 2015, arXiv:1511.08060; Mohanty, Hughes & Salathé 2016, "
                     "doi:10.3389/fpls.2016.01419), via kaggle.com/datasets/abdallahalidev/plantvillage-dataset. "
                     "The authors' release (huggingface.co/datasets/mohanty/PlantVillage) is CC BY-SA 3.0. Images resized; "
                     "no endorsement implied.",
             "url": "https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset"},
    "plantdoc": {"name": "PlantDoc", "licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
                 "text": "Singh et al., PlantDoc: A Dataset for Visual Plant Disease Detection, CoDS-COMAD 2020 "
                         "(github.com/pratikkayal/PlantDoc-Dataset). Images resized; no endorsement implied.",
                 "url": "https://github.com/pratikkayal/PlantDoc-Dataset"},
    "cotton": {"name": "Cotton Leaf Disease Dataset with Severity Levels", "licence": "CC BY 4.0",
               "licence_url": "https://creativecommons.org/licenses/by/4.0/",
               "text": "Shingne S., Thakur P., Jangid A., Buchade P., Jain A., Agarwal M. (2025). Cotton Leaf Disease "
                       "Dataset with Severity Levels (Version 3). Mendeley Data, doi:10.17632/74jsdxtmx2.3. Images resized; "
                       "no endorsement implied.",
               "url": "https://doi.org/10.17632/74jsdxtmx2.3"},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--sources", nargs="*", default=list(CREDITS))
    ap.add_argument("--max-side", type=int, default=512)
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    df = df[(df.split == "test") & (df.keep == 1) & df.source.isin(a.sources)]
    pick = df.groupby(["source", "label"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), a.per_class), random_state=0))
    a.out.mkdir(parents=True, exist_ok=True)
    items = []
    for r in pick.itertuples():
        src = r.orig_path if isinstance(r.orig_path, str) and Path(r.orig_path).exists() else r.path
        iid = hashlib.sha1(str(r.relpath).encode()).hexdigest()[:12]
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((a.max_side, a.max_side))
            im.save(a.out / f"{iid}.jpg", quality=88)
        items.append({"id": iid, "file": f"{iid}.jpg", "label": r.label, "crop": r.crop, "source": r.source,
                      "domain": r.domain})
    (a.out / "gallery.json").write_text(json.dumps(
        {"images": items, "credits": {s: CREDITS[s] for s in a.sources}}, indent=1), encoding="utf-8")
    print(pick.groupby("source").size().to_string())
    print(f"{len(items)} images -> {a.out}")


if __name__ == "__main__":
    main()
