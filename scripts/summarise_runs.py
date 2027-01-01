#!/usr/bin/env python3
"""One table of all runs (and leakage per manifest) for the report:  python scripts/summarise_runs.py > results.md"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
for d in sorted((ROOT / "runs").glob("*/metrics.json")):
    cfg = json.loads((d.parent / "config.json").read_text())
    m = json.loads(d.read_text())
    man = Path(cfg["manifest"])
    leak = man.parent / "leakage.json"
    lk = json.loads(leak.read_text())["share_test_with_train_within_d"] if leak.exists() else {}
    rows.append({"run": d.parent.name, "data": man.parent.name, "model": cfg["arch"], "seed": cfg["seed"],
                 "n_train": cfg["n_train"], "test acc": m["overall"]["acc"], "test macro-F1": m["overall"]["macro_f1"],
                 "field F1": m["by_domain"].get("field", {}).get("macro_f1"),
                 "test leak d<=3 (%)": round(100 * lk.get("3", float("nan")), 2) if lk else None})
df = pd.DataFrame(rows)
if len(df):
    agg = df.groupby(["data", "model"]).agg(runs=("seed", "count"), acc_mean=("test acc", "mean"),
                                            acc_std=("test acc", "std"), f1_mean=("test macro-F1", "mean"),
                                            leak=("test leak d<=3 (%)", "first")).round(4)
    print("## All runs\n"); print(df.round(4).to_markdown(index=False))
    print("\n## Mean ± std over seeds\n"); print(agg.to_markdown())
else:
    print("No runs yet.")
