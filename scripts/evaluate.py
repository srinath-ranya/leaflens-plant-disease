#!/usr/bin/env python3
"""Evaluate a finished run on any manifest (e.g. your own field photos, or another dataset).

    python scripts/evaluate.py --run runs/<run_id> --manifest data/my_field_photos.csv --prefix myfield_

A manifest for new photos needs at least: path,label,domain,source,crop,keep  (keep=1).

Cross-domain test of a PlantVillage-only model (trained with --raw-labels) on field data, e.g. PlantDoc:
    python scripts/evaluate.py --run runs/<pv38 run> --manifest data/manifest.csv --taxonomy configs/taxonomy.csv \
        --sources plantdoc fieldplant --prefix field_
--taxonomy renames the model's own class names to the shared crop__disease names so the two can be compared.
Images whose label the model doesn't know are skipped and listed.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import ManifestDataset, eval_tf, load_run_model, predict, write_eval


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", default=None, help="only rows with this split (e.g. test)")
    ap.add_argument("--prefix", default="ext_")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--taxonomy", type=Path, help="map the model's raw class names to crop__disease names")
    ap.add_argument("--sources", nargs="*", help="only rows from these sources")
    ap.add_argument("--save-probs", action="store_true",
                    help="also write <prefix>probs.npy (rows = predictions.csv rows, columns = <prefix>labels.json)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels, cfg = load_run_model(a.run, device)
    if a.taxonomy:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from build_dataset import load_taxonomy, norm
        tax = load_taxonomy(a.taxonomy)
        mapped = ["__".join(tax[("*", norm(l))]) if ("*", norm(l)) in tax else l for l in labels]
        if len(set(mapped)) < len(mapped):
            raise SystemExit("Two model classes map to the same name; check configs/taxonomy.csv")
        labels = mapped
    df = pd.read_csv(a.manifest)
    if a.sources:
        df = df[df.source.isin(a.sources)]
    if "keep" in df:
        df = df[df.keep == 1]
    if a.split:
        df = df[df.split == a.split]
    unknown = df[~df.label.isin(labels)].label.value_counts()
    if len(unknown):
        print("Skipping labels the model doesn't know:\n" + unknown.to_string())
    df = df[df.label.isin(labels)]
    dl = DataLoader(ManifestDataset(df, labels, eval_tf(cfg["size"])), a.bs, num_workers=2)
    probs, y = predict(model, dl, device)
    res = write_eval(a.run, df, labels, probs, y, prefix=a.prefix)
    if a.save_probs:  # e.g. to re-score restricted to the classes the external set actually has
        import numpy as np
        np.save(a.run / f"{a.prefix}probs.npy", probs.astype(np.float32))
        (a.run / f"{a.prefix}labels.json").write_text(json.dumps(labels))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
