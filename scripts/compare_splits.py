#!/usr/bin/env python3
"""Quantitative comparison of train/test splits of one dataset, using the outputs of analyse_datasets.py.

    python scripts/compare_splits.py --analysis <E:>/analysis/datasets/pv38 --splits study_a_as_is study_a_group proposed

For each split (split_<name>.csv in the analysis folder) and each test image:
  - nearest training image by DINOv2 cosine similarity (emb.npy), and whether it is a same-leaf twin (sim >= --twin)
  - 1-NN and 5-NN "memorisation" accuracy: label copied from the nearest training image(s), no training at all
  - the same accuracy on test images WITH vs WITHOUT a same-leaf twin in train
  - per-class share of test images with a twin (which classes leak most)
Writes <analysis>/split_comparison.json and split_comparison_per_class.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def knn(q: np.ndarray, ref: np.ndarray, k: int):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = torch.from_numpy(ref).to(dev)
    R = R.half() if dev == "cuda" else R.float()
    sims, idx = [], []
    for s in range(0, len(q), 4096):
        Q = torch.from_numpy(q[s:s + 4096]).to(dev).to(R.dtype)
        v, i = (Q @ R.T).topk(k, dim=1)
        sims.append(v.float().cpu().numpy()), idx.append(i.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True, help="analyse_datasets.py output folder of ONE dataset")
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--twin", type=float, default=0.95, help="same-leaf threshold (calibrated by eye)")
    a = ap.parse_args()
    img = pd.read_csv(a.analysis / "images.csv", usecols=["relpath", "source_label"], low_memory=False)
    emb = np.load(a.analysis / "emb.npy")
    row = {r: i for i, r in enumerate(img.relpath)}
    res, per_class = {}, []
    for name in a.splits:
        sp = pd.read_csv(a.analysis / f"split_{name}.csv")
        sp = sp[sp.relpath.isin(row)]
        ix = sp.relpath.map(row).values
        lab = img.source_label.values[ix]
        tr, te = ix[sp.split.values == "train"], ix[sp.split.values == "test"]
        ltr, lte = img.source_label.values[tr], img.source_label.values[te]
        sim, nn = knn(emb[te], emb[tr], 5)
        pred1 = ltr[nn[:, 0]]
        votes = ltr[nn]
        pred5 = np.array([pd.Series(v).mode().iat[0] for v in votes])
        twin = sim[:, 0] >= a.twin
        acc = lambda p, m=slice(None): round(float((p[m] == lte[m]).mean()), 4) if np.any(np.ones(len(lte), bool)[m]) else None  # noqa: E731
        res[name] = {
            "train": int(len(tr)), "test": int(len(te)),
            "test_with_twin": int(twin.sum()), "test_with_twin_share": round(float(twin.mean()), 4),
            "twin_label_agreement": round(float((pred1[twin] == lte[twin]).mean()), 4) if twin.any() else None,
            "knn1_acc": acc(pred1), "knn5_acc": acc(pred5),
            "knn1_acc_with_twin": acc(pred1, twin) if twin.any() else None,
            "knn1_acc_without_twin": acc(pred1, ~twin) if (~twin).any() else None,
            "median_nn_sim": round(float(np.median(sim[:, 0])), 4),
            "share_ge": {str(t): round(float((sim[:, 0] >= t).mean()), 4) for t in (0.98, 0.97, 0.95, 0.93, 0.90)},
        }
        pc = pd.DataFrame({"label": lte, "twin": twin, "ok": pred1 == lte}).groupby("label").agg(
            n_test=("twin", "size"), twin_share=("twin", "mean"), knn1_acc=("ok", "mean")).reset_index()
        pc["split"] = name
        per_class.append(pc)
        print(name, json.dumps(res[name]))
    (a.analysis / "split_comparison.json").write_text(json.dumps(res, indent=2))
    pd.concat(per_class).round(4).to_csv(a.analysis / "split_comparison_per_class.csv", index=False)


if __name__ == "__main__":
    main()
