"""Phase 7 step 2: how far do the DEPLOYED models get on field photos without rice (PlantDoc + cotton), with no
training? Three options, chosen on validation, scored once on test:
  a) each deployed model alone (the app's default today is EfficientNet-B0),
  b) soft-vote ensembles: average of the softmax of any subset of the deployed models (63 subsets),
  c) leaf voting: the leaf finder (SSDLite, as in the app) crops each leaf; final = w * whole photo + (1 - w) * mean of
     the leaf crops (same model or ensemble); photos without leaves keep the whole-photo answer.
Paired McNemar on test against EfficientNet-B0 and against ConvNeXt.

Step 1 caches softmax outputs (GPU, a few minutes); step 2 only reads the cache.
    python scripts/eval_field_noretrain.py --data $PD_DATA --runs 20261206-1437_pvall_efficientnet_s0 ...
"""
import argparse, itertools, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))
from common import eval_tf, load_image, load_run_model, read_manifest  # noqa: E402

DEPLOYED = {  # registry id -> training run (registry/<id>/meta.json run_id)
    "effb0": "20261206-1437_pvall_efficientnet_s0",
    "convnext": "20261209-1620_pvleaf_convnext-lr1e-4_s0",
    "a12": "20261207-1855_pvall_a12_s0",
    "mnv3": "20261206-1409_pvall_mobilenetv3_s0",
    "mnv4": "20261206-1300_pvall_mobilenetv4_s0",
    "wavkan": "20261207-1152_pvall_wavkan_effb0_s0",
}


@torch.no_grad()
def softmax_batches(model, ims, device, bs=64):
    tf, out = eval_tf(224), []
    for k in range(0, len(ims), bs):
        x = torch.stack([tf(im) for im in ims[k:k + bs]]).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(model(x).float().softmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 52), np.float32)


def build_cache(a, df, cache: Path):
    from leaves import LeafFinder, square_crop
    finder = LeafFinder(a.data / "registry" / "leaf-detector")
    whole_ims, crop_ims, crop_of = [], [], []
    for i, r in enumerate(df.itertuples()):
        whole_ims.append(load_image(r.path))
        full = load_image(r.orig_path)
        for x1, y1, x2, y2, _ in finder.find(full):
            crop_ims.append(square_crop(full, (x1, y1, x2, y2), a.pad).convert("RGB"))
            crop_of.append(i)
        if i % 200 == 0:
            print(f"leaves {i}/{len(df)}: {len(crop_ims)} crops", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = {"crop_of": np.array(crop_of, np.int32)}
    for name, run in DEPLOYED.items():
        model, labels, _ = load_run_model(a.data / "runs" / run, device)
        arrays[f"whole_{name}"] = softmax_batches(model, whole_ims, device)
        arrays[f"crops_{name}"] = softmax_batches(model, crop_ims, device)
        print(f"{name}: whole + {len(crop_ims)} crops done", flush=True)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(cache, **arrays)
    (cache.parent / "labels.json").write_text(json.dumps(labels))


def leaf_vote(whole, crops, crop_of, w):
    if w >= 1:
        return whole
    s = np.zeros_like(whole)
    n = np.bincount(crop_of, minlength=len(whole)).astype(np.float32)
    np.add.at(s, crop_of, crops)
    has = n > 0
    out = whole.copy()
    out[has] = w * whole[has] + (1 - w) * s[has] / n[has, None]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="data root (PD_DATA)")
    ap.add_argument("--manifest", type=Path, help="default: <data>/data/pv38lg_pd_paddy_cotton/manifest.csv")
    ap.add_argument("--sources", nargs="+", default=["plantdoc", "cotton"])
    ap.add_argument("--pad", type=float, default=0.35, help="leaf crop context, as in the app (backend/leaves.py)")
    ap.add_argument("--out", type=Path, help="default: <data>/analysis/field_noretrain")
    a = ap.parse_args()
    out = a.out or a.data / "analysis" / "field_noretrain"
    out.mkdir(parents=True, exist_ok=True)
    df = read_manifest(a.manifest or a.data / "data" / "pv38lg_pd_paddy_cotton" / "manifest.csv")
    df = df[df.source.isin(a.sources) & df.split.isin(["val", "test"])].reset_index(drop=True)
    cache = out / "cache.npz"
    if not cache.exists():
        build_cache(a, df, cache)
    c = np.load(cache)
    labels = json.loads((out / "labels.json").read_text())
    y = df.label.map({l: i for i, l in enumerate(labels)}).values
    crop_of = c["crop_of"]
    va, te = (df.split == "val").values, (df.split == "test").values
    names = list(DEPLOYED)
    print(f"photos val {va.sum()} test {te.sum()}; leaf crops {len(crop_of)} "
          f"(photos with >= 1 leaf: {len(np.unique(crop_of))}/{len(df)})")

    def probs(subset, w):
        wh = np.mean([c[f"whole_{n}"] for n in subset], 0)
        cr = np.mean([c[f"crops_{n}"] for n in subset], 0)
        return leaf_vote(wh, cr, crop_of, w)

    def acc(p, m):
        return float((p[m].argmax(1) == y[m]).mean())

    W = [1.0, 0.75, 0.5, 0.25, 0.0]
    rows = []
    for k in range(1, len(names) + 1):
        for subset in itertools.combinations(names, k):
            for w in W:
                p = probs(subset, w)
                rows.append({"models": "+".join(subset), "k": k, "w_whole": w, "val": acc(p, va), "test": acc(p, te)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "all_options.csv", index=False)

    def report(tag, subset, w):
        p = probs(subset, w)[te].argmax(1)
        yt = y[te]
        line = {"option": tag, "models": "+".join(subset), "w_whole": w,
                "val": acc(probs(subset, w), va), "test": float((p == yt).mean()),
                "test_macro_f1": float(f1_score(yt, p, labels=sorted(set(yt)), average="macro", zero_division=0))}
        for s in a.sources:
            m = (df.source[te] == s).values
            line[f"test_{s}"] = float((p[m] == yt[m]).mean())
        for ref in ("effb0", "convnext"):
            pr = c[f"whole_{ref}"][te].argmax(1)
            n01, n10 = int(((pr == yt) & (p != yt)).sum()), int(((pr != yt) & (p == yt)).sum())
            line[f"vs_{ref}"] = f"{n10}/{n01} p={binomtest(n10, n01 + n10).pvalue:.2g}" if n01 + n10 else "same"
        return line

    lines = [report(f"single {n}", (n,), 1.0) for n in names]
    sel = lambda q: res[q].sort_values(["val", "k"], ascending=[False, True]).iloc[0]   # best val; fewer models on ties
    b = sel(res.w_whole == 1.0)
    lines.append(report("best ensemble (val)", tuple(b.models.split("+")), 1.0))
    lines.append(report("all 6 averaged", tuple(names), 1.0))
    for n in ("effb0", "convnext"):
        b = sel((res.models == n) & (res.w_whole < 1))
        lines.append(report(f"leaf vote {n} (w on val)", (n,), b.w_whole))
    b = sel(res.w_whole >= 0)
    lines.append(report("best overall (val)", tuple(b.models.split("+")), b.w_whole))
    rep = pd.DataFrame(lines)
    rep.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
