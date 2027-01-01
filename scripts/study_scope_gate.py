"""Study the out-of-scope gate: which real test photos it rejects (per source and crop), and how alternative rules
trade false rejections against out-of-scope photos caught.

Uses a registry entry's own kNN bank (bank.npy) and the run checkpoint for features, so scores match the app.
Features are cached in --cache (npz) so policies can be re-evaluated without the GPU.

    python scripts/study_scope_gate.py --run path/to/runs/<run_id> --manifest path/to/manifest.csv \
        --registry-entry path/to/registry/convnext-combined --cache path/to/analysis/scope_gate/convnext.npz \
        --ood imagenette=path/to/imagenette2-160/val mango=path/to/datasets/ood/mango --out path/to/analysis/scope_gate
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--registry-entry", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--ood", nargs="*", default=[])
    ap.add_argument("--ood-max", type=int, default=1500)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    labels = json.load(open(a.registry_entry / "labels.json"))
    meta = json.load(open(a.registry_entry / "meta.json"))
    crop_of = np.array([l.split("__")[0] for l in labels])
    df = pd.read_csv(a.manifest)
    df = df[(df.keep == 1) & df.label.isin(labels)]
    va, te = df[df.split == "val"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)

    if not a.cache.exists():
        import torch
        from common import load_run_model
        from export_registry import Wrapper, list_images, run
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _, cfg = load_run_model(a.run, device)
        w = Wrapper(model, cfg["size"]).eval()
        store = {}
        for name, paths in (("val", va.path), ("test", te.path)):
            store[f"L_{name}"], store[f"F_{name}"] = run(w, paths, cfg["size"], device, workers=a.workers)
            print(name, len(paths), flush=True)
        for spec in a.ood:
            name, folder = spec.split("=", 1)
            paths = list_images(folder)
            if len(paths) > a.ood_max:
                paths = list(np.random.default_rng(0).choice(paths, a.ood_max, replace=False))
            store[f"L_ood_{name}"], store[f"F_ood_{name}"] = run(w, paths, cfg["size"], device, workers=a.workers)
            print(name, len(paths), flush=True)
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.cache, **store)
    S = dict(np.load(a.cache))

    bank = np.load(a.registry_entry / "bank.npy").astype(np.float32)
    k = meta["ood"]["k"]

    def l2n(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    def knn(N):
        out = np.empty(len(N), np.float32)
        for i in range(0, len(N), 1024):
            s = N[i:i + 1024] @ bank.T
            out[i:i + 1024] = 1 - np.partition(s, -k, axis=1)[:, -k]
        return out

    # lab/field detector and temperatures exactly as served
    det_w = np.array(meta["domain_detector"]["coef"], np.float32).ravel()
    det_b = float(np.ravel(meta["domain_detector"]["intercept"])[0])
    T_group = meta["calibration"]["temperatures"]["per_crop_domain"]
    T_domain = meta["calibration"]["temperatures"]["per_domain"]

    def prep(L, F):
        N = l2n(F.astype(np.float32))
        pf = 1 / (1 + np.exp(-(N @ det_w + det_b)))
        top1 = L.argmax(1)
        dom = np.where(pf > 0.5, "field", "lab")
        keys = np.char.add(np.char.add(crop_of[top1], "|"), dom)
        T = np.array([T_group.get(kk, T_domain.get(d, 1.0)) for kk, d in zip(keys, dom)])
        z = L / T[:, None]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        return {"score": knn(N), "keys": keys, "dom": dom, "conf": p.max(1), "top1": top1}

    V, T = prep(S["L_val"], S["F_val"]), prep(S["L_test"], S["F_test"])
    O = {n[6:]: prep(S[f"L_ood_{n[6:]}"], S[f"F_ood_{n[6:]}"]) for n in S if n.startswith("L_ood_")}
    yv = va.label.map({l: i for i, l in enumerate(labels)}).values
    yt = te.label.map({l: i for i, l in enumerate(labels)}).values
    print("check: served thresholds vs refit (cotton|field)", meta["ood"]["threshold_per_crop_domain"].get("cotton|field"),
          float(np.quantile(V["score"][V["keys"] == "cotton|field"], 0.95)))

    def thresholds(keep, min_group=30, floor=0.0, pooled=False):
        dom_thr = {d: float(np.quantile(V["score"][V["dom"] == d], keep)) for d in ("field", "lab")}
        grp = {} if pooled else {kk: float(np.quantile(V["score"][V["keys"] == kk], keep))
                                 for kk in np.unique(V["keys"]) if (V["keys"] == kk).sum() >= min_group}
        return lambda X: np.array([max(grp.get(kk, dom_thr[d]), floor * dom_thr[d]) for kk, d in zip(X["keys"], X["dom"])])

    policies = {
        "current: per crop, keep 95%": dict(rule=thresholds(0.95)),
        "per crop, keep 99%": dict(rule=thresholds(0.99)),
        "per photo type only, keep 95%": dict(rule=thresholds(0.95, pooled=True)),
        "per crop, floor 0.6×type": dict(rule=thresholds(0.95, floor=0.6)),
        "per crop, floor 0.8×type": dict(rule=thresholds(0.95, floor=0.8)),
        "current + confident (≥0.8) overrides": dict(rule=thresholds(0.95), override=0.8),
        "current + confident (≥0.9) overrides": dict(rule=thresholds(0.95), override=0.9),
        "floor 0.6×type + confident (≥0.9) overrides": dict(rule=thresholds(0.95, floor=0.6), override=0.9),
    }
    rows = []
    for name, pol in policies.items():
        def flag(X):
            f = X["score"] > pol["rule"](X)
            if "override" in pol:
                f &= X["conf"] < pol["override"]
            return f
        ft = flag(T)
        r = {"policy": name, "test flagged": ft.mean()}
        for s in ["cotton", "plantdoc", "paddy_doctor", "pv38", "plantdoc_leaf"]:
            m = (te.source == s).values
            r[f"{s} flagged"] = ft[m].mean()
        for n, X in O.items():
            r[f"{n} caught"] = flag(X).mean()
        ok = T["top1"] == yt
        r["acc of flagged real"] = ok[ft].mean() if ft.any() else np.nan
        r["acc of kept real"] = ok[~ft].mean()
        rows.append(r)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(res.round(3).to_string(index=False))
    res.to_csv(a.out / "policies.csv", index=False)

    # which cotton test photos are rejected now, and why
    cur = policies["current: per crop, keep 95%"]["rule"]
    thr_t = cur(T)
    m = (te.source == "cotton").values
    d = pd.DataFrame({"path": te.path[m], "label": te.label[m], "pred": np.array(labels)[T["top1"][m]],
                      "key": T["keys"][m], "score": T["score"][m], "thr": thr_t[m], "conf": T["conf"][m]})
    d["flagged"] = d.score > d.thr
    print("\ncotton test: flagged", int(d.flagged.sum()), "of", len(d))
    print(d[d.flagged].sort_values("score").to_string(index=False))
    print("\ncotton val group sizes:", {kk: int((V["keys"] == kk).sum()) for kk in np.unique(V["keys"]) if kk.startswith("cotton")})
    print("cotton val score quantiles:", np.quantile(V["score"][V["keys"] == "cotton|field"], [0.5, 0.9, 0.95, 0.99]).round(3))
    print("cotton test score quantiles:", np.quantile(T["score"][m], [0.5, 0.9, 0.95, 0.99]).round(3))
    print("all field val score quantiles:", np.quantile(V["score"][V["dom"] == "field"], [0.5, 0.9, 0.95, 0.99]).round(3))
    for n, X in O.items():
        kk, c = np.unique(X["keys"], return_counts=True)
        print(f"{n}: predicted groups", dict(sorted(zip(kk, c.tolist()), key=lambda t: -t[1])[:6]))
    d.to_csv(a.out / "cotton_test_scores.csv", index=False)


if __name__ == "__main__":
    main()
