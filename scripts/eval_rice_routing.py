"""Two-model routing on the test set, no training (phase 7).

Photos the router calls rice go to a rice-only model (e.g. E2b, 640x480 attention MIL); all others keep the base
model's answer. Routers: oracle (true source), the base model's own predicted crop, and the gate's predicted crop
(the deployed ConvNeXt, as in the app; its extra leaf-crop test rows are dropped). Paired McNemar against the base model per source.

    python scripts/eval_rice_routing.py --runs $PD_DATA/runs --base 20261206-1437_pvall_efficientnet_s0 \
        --rice 20261210-1610_paddy_e2b_native_mil_efficientnet_s0 --gate 20261209-1620_pvleaf_convnext-lr1e-4_s0 \
        --rice-manifest $PD_DATA/data/paddy_doctor/manifest.csv --base-manifest $PD_DATA/data/pv38lg_pd_paddy_cotton/manifest.csv
"""
import argparse, json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def norm(s: pd.Series) -> pd.Series:
    return s.str.replace("\\", "/", regex=False).str.lower()


def keyed(pred_csv: Path, manifest: Path, drop_sources=()) -> pd.DataFrame:
    """predictions keyed by the original photo path (the 256 px copies differ between manifests)."""
    m = pd.read_csv(manifest, usecols=["path", "orig_path"])
    mp = dict(zip(norm(m.path), norm(m.orig_path)))
    p = pd.read_csv(pred_csv)
    p = p[~p.source.isin(drop_sources)].copy()
    p["key"] = norm(p.path).map(mp)
    if p.key.isna().any():
        raise SystemExit(f"{pred_csv}: {p.key.isna().sum()} rows not in {manifest}")
    return p.drop_duplicates("key").set_index("key")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--rice", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--base-manifest", type=Path, required=True)
    ap.add_argument("--rice-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="write the summary as JSON here")
    a = ap.parse_args()

    base = keyed(a.runs / a.base / "predictions.csv", a.base_manifest)
    gate = keyed(a.runs / a.gate / "predictions.csv", a.base_manifest, drop_sources=("plantdoc_leaf",)).reindex(base.index)
    rice = keyed(a.runs / a.rice / "predictions.csv", a.rice_manifest)
    if gate.pred.isna().any():
        raise SystemExit(f"gate has no prediction for {gate.pred.isna().sum()} base test photos")
    crop = lambda s: s.str.split("__").str[0]
    # rice model answers exist only for rice test photos; a non-rice photo sent to it is wrong (rice labels only)
    rice_pred = rice.pred.reindex(base.index)
    missing = (base.source == "paddy_doctor") & rice_pred.isna()
    if missing.any():
        raise SystemExit(f"{missing.sum()} rice test photos have no rice-model prediction")
    rice_pred = rice_pred.fillna("rice__not_rice")

    routers = {"oracle (true source)": base.source == "paddy_doctor",
               "base model's crop": crop(base.pred) == "rice",
               "gate's crop (app)": crop(gate.pred) == "rice"}
    ok_base = base.label == base.pred
    groups = [("field", base.domain == "field")] + [(s, base.source == s) for s in
                                                    ["plantdoc", "paddy_doctor", "cotton", "pv38"]] + [("all", base.label.notna())]
    out = {}
    for name, to_rice in routers.items():
        pred = base.pred.where(~to_rice, rice_pred)
        ok = base.label == pred
        is_rice = base.source == "paddy_doctor"
        print(f"\n{name}: rice photos sent to rice model {int((to_rice & is_rice).sum())}/{int(is_rice.sum())}, "
              f"non-rice photos sent there {int((to_rice & ~is_rice).sum())}")
        out[name] = {"rice_recall": float((to_rice & is_rice).sum() / is_rice.sum()),
                     "non_rice_sent": int((to_rice & ~is_rice).sum())}
        for g, m in groups:
            n01, n10 = int((ok_base & ~ok)[m].sum()), int((~ok_base & ok)[m].sum())
            p = binomtest(n10, n01 + n10).pvalue if n01 + n10 else 1.0
            f_b = f1_score(base.label[m], base.pred[m], average="macro")
            f_r = f1_score(base.label[m], pred[m], average="macro")
            print(f"  {g:13s} n={int(m.sum()):5d}  base {ok_base[m].mean():.3f} (F1 {f_b:.3f})  routed {ok[m].mean():.3f} "
                  f"(F1 {f_r:.3f})  only base {n01}  only routed {n10}  p={p:.2g}")
            out[name][g] = {"n": int(m.sum()), "base_acc": float(ok_base[m].mean()), "routed_acc": float(ok[m].mean()),
                            "base_f1": float(f_b), "routed_f1": float(f_r), "only_base": n01, "only_routed": n10, "p": float(p)}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
