#!/usr/bin/env python3
"""Paired comparison of two runs on the test images they share (exact McNemar test).

    python scripts/compare_runs.py runs/<run A> runs/<run B>

Images are matched by relpath (their path inside the dataset; older manifests: original file path), so runs built from
different manifests (e.g. as-is vs exact-dedupe), or on different machines (this PC vs Kaggle), can be compared.
"""
import json
import sys
from math import comb
from pathlib import Path

import pandas as pd


def preds(run: Path) -> pd.DataFrame:
    cfg = json.loads((run / "config.json").read_text())
    p = pd.read_csv(run / "predictions.csv")
    mpath = Path(cfg["manifest"])
    if not mpath.is_absolute():          # Kaggle runs record data/<..>/manifest.csv relative to their code/ folder
        mpath = run.parent.parent / mpath
    man = pd.read_csv(mpath)
    # relpath (path inside the dataset) is identical on this PC and on Kaggle, so local and Kaggle runs can be paired
    key = "relpath" if "relpath" in man else "orig_path" if "orig_path" in man else "path"
    p = p.merge(man[["path", key]].rename(columns={key: "key"}) if key != "path" else man[["path"]].assign(key=man.path),
                on="path", how="left")
    p["correct"] = p.label == p.pred
    return p[["key", "label", "correct"]]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ra, rb = Path(sys.argv[1]), Path(sys.argv[2])
    m = preds(ra).merge(preds(rb), on="key", suffixes=("_a", "_b"))
    both_wrong = int((~m.correct_a & ~m.correct_b).sum())
    a_wrong_b_right = int((~m.correct_a & m.correct_b).sum())
    a_right_b_wrong = int((m.correct_a & ~m.correct_b).sum())
    p = mcnemar_exact(a_wrong_b_right, a_right_b_wrong)
    res = {"run_a": ra.name, "run_b": rb.name, "shared_test_images": len(m),
           "acc_a_shared": float(m.correct_a.mean()), "acc_b_shared": float(m.correct_b.mean()),
           "both_wrong": both_wrong, "a_wrong_b_right": a_wrong_b_right, "a_right_b_wrong": a_right_b_wrong,
           "mcnemar_exact_p": p,
           "note": "Different seeds/training randomness also differ between runs; use >= 3 seeds before attributing a "
                   "difference to the data condition."}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
