#!/usr/bin/env python3
"""Summarise lab -> field results: PlantVillage-trained runs evaluated on an external field set with evaluate.py.

    python scripts/evaluate.py --run <run> --manifest <field manifest> --taxonomy configs/taxonomy.csv --prefix plantdoc_ --save-probs
    python scripts/field_summary.py --runs <run dir> [<run dir> ...] --manifest <field manifest> --prefix plantdoc_ --out <csv>

Per run:
  lab_acc        accuracy on its own PlantVillage test split (metrics.json)
  field_acc      top-1 over all classes the model knows (as deployed: it can answer a class the field set doesn't have)
  field_acc_res  top-1 restricted to classes present in the field set (needs <prefix>probs.npy; fairer upper bound)
  field_f1_res   macro-F1 of the restricted predictions
  crop_acc       predicted crop is right (disease ignored)
  health_acc     healthy-vs-diseased is right
  field_test_acc field_acc on the field set's own test split only (comparable with later fine-tuning runs)
Labels must be crop__disease (evaluate.py --taxonomy). Writes <out> (one row per run) and <out stem>_by_model.csv (mean, sd).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def describe(run: Path):
    m = re.search(r"_(pv\d+)_([a-z]+)_(.+)_s(\d+)$", run.name)
    return (m.group(1), m.group(2), m.group(3), int(m.group(4))) if m else ("?", "?", run.name, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--prefix", default="plantdoc_")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = pd.read_csv(a.manifest, usecols=["path", "split"])
    rows = []
    for run in a.runs:
        pf = run / f"{a.prefix}predictions.csv"
        if not pf.exists():
            continue
        p = pd.read_csv(pf).merge(man, on="path", how="left")
        ds, cond, model, seed = describe(run)
        crop = lambda s: s.str.split("__").str[0]  # noqa: E731
        healthy = lambda s: s.str.endswith("__healthy")  # noqa: E731
        r = {"run": run.name, "dataset": ds, "condition": cond, "model": model, "seed": seed, "n": len(p),
             "lab_acc": json.loads((run / "metrics.json").read_text())["overall"]["acc"],
             "field_acc": (p.label == p.pred).mean(),
             "crop_acc": (crop(p.label) == crop(p.pred)).mean(),
             "health_acc": (healthy(p.label) == healthy(p.pred)).mean(),
             "field_test_acc": (p.label == p.pred)[p.split == "test"].mean(),
             "n_field_test": int((p.split == "test").sum())}
        probs_f, labels_f = run / f"{a.prefix}probs.npy", run / f"{a.prefix}labels.json"
        if probs_f.exists() and labels_f.exists():
            probs, labels = np.load(probs_f), json.loads(labels_f.read_text())
            present = sorted(set(p.label))
            idx = [labels.index(l) for l in present]
            pred_res = np.array(present)[probs[:, idx].argmax(1)]
            r["field_acc_res"] = (pred_res == p.label.values).mean()
            r["field_f1_res"] = f1_score(p.label, pred_res, average="macro")
            r["n_classes_field"] = len(present)
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(["model", "condition", "seed"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(a.out, index=False)
    num = [c for c in ["lab_acc", "field_acc", "field_acc_res", "field_f1_res", "crop_acc", "health_acc", "field_test_acc"] if c in df]
    g = df.groupby(["model", "condition"])[num].agg(["mean", "std"]).round(4)
    g.insert(0, ("n_runs", ""), df.groupby(["model", "condition"]).size())
    g.to_csv(a.out.with_name(a.out.stem + "_by_model.csv"))
    pd.set_option("display.width", 220)
    print(df[["model", "condition", "seed", "lab_acc", *[c for c in num if c != "lab_acc"]]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
