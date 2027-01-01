#!/usr/bin/env python3
"""Export a trained run into the web backend's model registry, with calibration and an
out-of-scope detector, and report how well both work.

    python scripts/export_registry.py --run path/to/runs/<run_id> --manifest path/to/data/<set>/manifest.csv \
        --registry path/to/registry --model-id effb0-combined --name "EfficientNet-B0 (combined)" \
        --ood imagenette=path/to/datasets/ood/imagenette/imagenette2-160/val mango=path/to/datasets/ood/mango

Writes <registry>/<model-id>/:
  model.onnx     outputs: logits, features (pre-logits), fmap (last conv map, for the infected-area heatmap; CNNs only)
  labels.json    class names (crop__disease)
  head.npz       classifier weights W, b (heatmap = W[c] . fmap)
  bank.npy       L2-normalised train features, <= --bank-per-class per class (fp16), for the kNN out-of-scope score
  meta.json      preprocessing, temperatures per (crop, lab/field), lab/field detector, kNN threshold, verdict
                 thresholds, per-source test metrics, reliability per (predicted crop, domain)
  report.json    the same numbers plus calibration and out-of-scope evaluation (for the Models & results page)

Method (all fitted on train/val, reported on test):
  - lab/field detector: logistic regression on L2-normalised pre-logit features (train subsample)
  - temperature per (predicted crop, predicted domain), fitted on val by NLL; fallback: one temperature per domain
  - out-of-scope: distance to the k-th nearest train feature (cosine, Sun et al. 2022 kNN-OOD); bank = 100 lab and
    400 field train images per class; threshold = the --id-keep quantile of val scores per predicted (crop, domain),
    fallback per domain (default keeps 95% of in-scope images)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from common import CROP_PCT, MEAN, STD, eval_tf, load_image, load_run_model

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Paths(Dataset):
    def __init__(self, paths, size):
        self.paths, self.tf = list(paths), eval_tf(size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(load_image(self.paths[i]))


class Wrapper(torch.nn.Module):
    """timm model -> (logits, pre-logit features, last feature map)."""

    def __init__(self, m, size: int | None = None):
        super().__init__()
        self.m = m
        # the from-scratch KAN nets downsample 224 -> 112 with antialiased bilinear interpolation, which ONNX cannot
        # export. That resize is linear and separable, so it is exactly x -> A x A^T with A = resize(identity).
        self.aa = None
        inner = getattr(m, "internal_size", None)
        if size and inner and inner != size:
            eye = torch.eye(size)[None, None]
            self.aa = torch.nn.functional.interpolate(eye, size=(inner, size), mode="bilinear", align_corners=False,
                                                      antialias=True)[0, 0]
        # RF-KAN builds its conv kernels ("atoms") from parameters on every call; at inference they are constants,
        # and ONNX needs a kernel of known shape, so freeze them into a buffer (moves with .cpu()/.to()).
        for mod in m.modules():
            if callable(getattr(mod, "atoms", None)) and not hasattr(mod, "atoms_frozen"):
                with torch.no_grad():
                    mod.register_buffer("atoms_frozen", mod.atoms().detach().clone())
                mod.atoms = (lambda mm: (lambda: mm.atoms_frozen))(mod)

    def forward(self, x):
        if self.aa is not None:
            a = self.aa.to(x.device, x.dtype)
            x = a @ x @ a.T
        fmap = self.m.forward_features(x)
        feats = self.m.forward_head(fmap, pre_logits=True)
        logits = self.m.get_classifier()(feats)
        return logits, feats, fmap


@torch.no_grad()
def run(wrapper, paths, size, device, bs=64, workers=3):
    dl = DataLoader(Paths(paths, size), batch_size=bs, num_workers=workers)
    L, F = [], []
    for x in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            lo, fe, _ = wrapper(x.to(device))
        L.append(lo.float().cpu().numpy()); F.append(fe.float().cpu().numpy())
    return np.concatenate(L), np.concatenate(F)


def linear_head(model):
    """(W, b) such that logits = W @ pre_logit_features + b, or None if the head is not linear (e.g. Wav-KAN).
    A factorised crop x symptom head (A12, W9) is linear in the features: its three terms add up to one matrix."""
    clf = model.get_classifier()
    if isinstance(clf, torch.nn.Linear):
        return clf.weight.detach().float().cpu().numpy(), clf.bias.detach().float().cpu().numpy()
    if all(hasattr(clf, a) for a in ("crop", "symptom", "cls", "crop_idx", "sym_idx")):
        ci, si = clf.crop_idx.cpu(), clf.sym_idx.cpu()
        W = clf.crop.weight[ci] + clf.symptom.weight[si] + clf.cls.weight
        b = clf.crop.bias[ci] + clf.symptom.bias[si] + clf.cls.bias
        return W.detach().float().cpu().numpy(), b.detach().float().cpu().numpy()
    return None


def heatmap_kind(model, fmap_shape, head):
    """cam: exact class-activation map (linear head right after global average pooling); cam_approx: conv map with
    a norm before the head (ConvNeXt); cam_tokens: ViT patch tokens; none: the head is not linear in the map
    (Wav-KAN head; MobileNets, whose 960-channel map goes through a 1x1 conv + activation to 1280 features)."""
    if head is None:
        return "none"
    channels = fmap_shape[-1] if len(fmap_shape) == 3 else fmap_shape[1]
    if channels != head[0].shape[1]:
        return "none"
    if len(fmap_shape) == 3:
        return "cam_tokens"
    return "cam" if hasattr(model, "conv_head") or hasattr(model, "stages") and hasattr(model, "internal_size") else "cam_approx"


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def softmax(z, T=1.0):
    z = z / np.asarray(T).reshape(-1, 1) if np.ndim(T) else z / T
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def ece(conf, ok, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def fit_T(L, y):
    if len(y) == 0:
        return 1.0
    nll = lambda T: -np.log(softmax(L, T)[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def knn_score(F, bank, k):
    """cosine distance to the k-th nearest bank vector (higher = further from the training data)."""
    out = []
    for i in range(0, len(F), 1024):
        s = F[i:i + 1024] @ bank.T
        out.append(1 - np.partition(s, -k, axis=1)[:, -k])
    return np.concatenate(out)


def list_images(root):
    return sorted(str(p) for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--registry", required=True, type=Path)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--ood", nargs="*", default=[], help="name=folder of out-of-scope images, for evaluation only")
    ap.add_argument("--ood-max", type=int, default=1500, help="max images per out-of-scope folder")
    ap.add_argument("--bank-per-class", type=int, default=100, help="lab (PlantVillage) train images per class in the kNN bank")
    ap.add_argument("--bank-field-per-class", type=int, default=400, help="field train images per class in the kNN bank")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--id-keep", type=float, default=0.95, help="share of in-scope val images the kNN threshold keeps")
    ap.add_argument("--min-group", type=int, default=30, help="min val images to fit a temperature for a group")
    ap.add_argument("--confident", type=float, default=0.80)
    ap.add_argument("--likely", type=float, default=0.50)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, labels, cfg = load_run_model(a.run, device)
    size = cfg["size"]
    wrapper = Wrapper(model, size).eval()
    crop_of = np.array([l.split("__")[0] for l in labels])
    idx = {l: i for i, l in enumerate(labels)}

    df = pd.read_csv(a.manifest)
    df = df[(df.keep == 1) & df.label.isin(labels)]
    trall = df[df.split == "train"]
    cap = lambda g: g.sample(min(len(g), a.bank_field_per_class if g.name[1] == "field" else a.bank_per_class), random_state=0)
    tr = trall.groupby(["label", "domain"], group_keys=False).apply(cap)   # field photos vary more: bigger bank
    va, te = df[df.split == "val"], df[df.split == "test"]
    print(f"features: train subsample {len(tr)}, val {len(va)}, test {len(te)}", flush=True)
    Ltr, Ftr = run(wrapper, tr.path, size, device, workers=a.workers)
    Lva, Fva = run(wrapper, va.path, size, device, workers=a.workers)
    Lte, Fte = run(wrapper, te.path, size, device, workers=a.workers)
    ytr, yva, yte = (d.label.map(idx).values for d in (tr, va, te))
    Ntr, Nva, Nte = l2n(Ftr), l2n(Fva), l2n(Fte)

    # 1. lab / field detector
    det = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    det.fit(Ntr, (tr.domain == "field").values.astype(int))
    p_field = {"val": det.predict_proba(Nva)[:, 1], "test": det.predict_proba(Nte)[:, 1]}
    dom_acc = {s: float(((p_field[s] > 0.5) == (d.domain == "field").values).mean()) for s, d in (("val", va), ("test", te))}
    print(f"lab/field detector accuracy: val {dom_acc['val']:.4f}, test {dom_acc['test']:.4f}", flush=True)

    # 2. temperatures per (predicted crop, predicted domain), on val
    def group_keys(L, pf):
        return np.char.add(crop_of[L.argmax(1)], np.where(pf > 0.5, "|field", "|lab"))
    T_global = fit_T(Lva, yva)
    fva = p_field["val"] > 0.5
    T_domain = {"field": fit_T(Lva[fva], yva[fva]), "lab": fit_T(Lva[~fva], yva[~fva])}
    T_crop, T_group = {}, {}
    pc_va = crop_of[Lva.argmax(1)]
    for c in np.unique(crop_of):   # kept for reference only; per-crop T mixes lab and field and is not used
        m = pc_va == c
        T_crop[c] = fit_T(Lva[m], yva[m]) if m.sum() >= a.min_group else T_global
    kva = group_keys(Lva, p_field["val"])
    for k in np.unique(kva):
        m = kva == k
        if m.sum() >= a.min_group:
            T_group[k] = fit_T(Lva[m], yva[m])

    def temps(L, pf):
        ks = group_keys(L, pf)
        return np.array([T_group.get(k, T_domain[k.split("|")[1]]) for k in ks])

    # 3. out-of-scope (kNN on normalised features)
    bank = Ntr.astype(np.float32)
    s_va, s_te = knn_score(Nva, bank, a.k), knn_score(Nte, bank, a.k)
    # threshold per predicted (crop, domain) group, fallback per domain: field photos sit further from the bank
    thr_domain = {d: float(np.quantile(s_va[fva == (d == "field")], a.id_keep)) for d in ("field", "lab")}
    thr_group = {k: float(np.quantile(s_va[kva == k], a.id_keep)) for k in np.unique(kva) if (kva == k).sum() >= a.min_group}
    thr_of = lambda keys: np.array([thr_group.get(k, thr_domain[k.split("|")[1]]) for k in keys])
    thr_te = thr_of(group_keys(Lte, p_field["test"]))

    # 4. evaluation on test
    P_raw = softmax(Lte)
    P_cal = softmax(Lte, temps(Lte, p_field["test"]))
    ok = P_raw.argmax(1) == yte
    rep = {"by_source": {}, "calibration": {}, "verdict_bands": {}, "ood": {}}
    for s in ["ALL"] + sorted(te.source.unique()):
        m = np.ones(len(te), bool) if s == "ALL" else (te.source == s).values
        cr, cc = P_raw.max(1)[m], P_cal.max(1)[m]
        rep["by_source"][s] = {"n": int(m.sum()), "acc": float(ok[m].mean()),
                               "domain": "lab" if s == "pv38" else ("mixed" if s == "ALL" else "field")}
        rep["calibration"][s] = {
            "ece_raw": ece(cr, ok[m]), "ece_calibrated": ece(cc, ok[m]),
            "mean_conf_raw": float(cr.mean()), "mean_conf_calibrated": float(cc.mean()),
            "auroc_calibrated": float(roc_auc_score(ok[m], cc)) if 0 < ok[m].mean() < 1 else None,
            "flagged_out_of_scope": float((s_te[m] > thr_te[m]).mean())}
        bands = {}
        for name, lo, hi in (("confident", a.confident, 1.01), ("likely", a.likely, a.confident), ("unsure", 0, a.likely)):
            b = (cc >= lo) & (cc < hi)
            bands[name] = {"share": float(b.mean()), "acc": float(ok[m][b].mean()) if b.any() else None}
        rep["verdict_bands"][s] = bands
    # reliability per predicted (crop, domain) on test: how often a prediction of that kind is right
    kte = group_keys(Lte, p_field["test"])
    reliability = {k: {"precision": float(ok[kte == k].mean()), "n": int((kte == k).sum())} for k in np.unique(kte)}

    for spec in a.ood:
        name, folder = spec.split("=", 1)
        paths = list_images(folder)
        rng = np.random.default_rng(0)
        if len(paths) > a.ood_max:
            paths = list(rng.choice(paths, a.ood_max, replace=False))
        Lo, Fo = run(wrapper, paths, size, device, workers=a.workers)
        so = knn_score(l2n(Fo), bank, a.k)
        pf_o = det.predict_proba(l2n(Fo))[:, 1]
        conf_o = softmax(Lo, temps(Lo, pf_o)).max(1)
        thr_o = thr_of(group_keys(Lo, pf_o))
        y_auroc = np.r_[np.zeros(len(s_te)), np.ones(len(so))]
        rep["ood"][name] = {"n": len(paths), "flagged": float((so > thr_o).mean()),
                            "auroc_knn_vs_test": float(roc_auc_score(y_auroc, np.r_[s_te / thr_te, so / thr_o])),
                            "auroc_maxprob_vs_test": float(roc_auc_score(y_auroc, -np.r_[P_cal.max(1), conf_o])),
                            "mean_calibrated_conf": float(conf_o.mean())}
    rep["in_scope_test_flagged"] = float((s_te > thr_te).mean())
    rep["lab_field_detector_acc"] = dom_acc
    rep["temperatures"] = {"global": T_global, "per_domain": T_domain, "per_crop": T_crop, "per_crop_domain": T_group}

    # 5. write the registry entry
    out = a.registry / a.model_id
    out.mkdir(parents=True, exist_ok=True)
    wrapper_cpu = Wrapper(model.float().cpu(), size).eval()
    for opset in (17, 18):   # 18 is needed for antialiased resize (the from-scratch KAN nets downsample to 112 px)
        try:
            torch.onnx.export(wrapper_cpu, torch.randn(1, 3, size, size), str(out / "model.onnx"), input_names=["input"],
                              output_names=["logits", "features", "fmap"], dynamic_axes={"input": {0: "n"}},
                              opset_version=opset, dynamo=False)
            break
        except Exception as e:   # noqa: BLE001
            if opset == 18:
                raise
            print(f"opset {opset} export failed ({type(e).__name__}: {str(e)[:120]}); retrying with 18", flush=True)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    x = torch.stack([Paths(te.path.iloc[:8], size)[i] for i in range(min(8, len(te)))])
    with torch.no_grad():
        ref = wrapper_cpu(x)[0].numpy()
    diff = float(np.abs(sess.run(["logits"], {"input": x.numpy()})[0] - ref).max())
    print(f"onnx vs torch max |logit diff| = {diff:.2e}", flush=True)
    head = linear_head(model)
    if head is not None:
        np.savez(out / "head.npz", W=head[0], b=head[1])
        with torch.no_grad():
            _, fe, _ = wrapper_cpu(x)
        print(f"linear head check max |diff| = {np.abs(fe.numpy() @ head[0].T + head[1] - ref).max():.2e}", flush=True)
    elif (out / "head.npz").exists():
        (out / "head.npz").unlink()
    with torch.no_grad():
        fmap_shape = tuple(wrapper_cpu(x[:1])[2].shape)
    np.save(out / "bank.npy", bank.astype(np.float16))
    (out / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    metrics = json.loads((a.run / "metrics.json").read_text(encoding="utf-8"))
    meta = {
        "id": a.model_id, "name": a.name, "description": a.description, "arch": cfg["arch"], "run_id": a.run.name,
        "trained_on": a.manifest.parent.name, "n_classes": len(labels),
        "crops": sorted(set(crop_of.tolist())),
        "input": {"size": size, "resize": int(round(size / CROP_PCT)), "crop_pct": CROP_PCT, "mean": MEAN, "std": STD},
        "heatmap": heatmap_kind(model, fmap_shape, head),
        "onnx_mb": round((out / "model.onnx").stat().st_size / 1e6, 1),
        "test_metrics": {s: {"acc": v["acc"], "macro_f1": v["macro_f1"], "n": v["n"]} for s, v in metrics["by_source"].items()},
        "calibration": {"temperatures": rep["temperatures"]},
        "domain_detector": {"coef": det.coef_[0].tolist(), "intercept": float(det.intercept_[0])},
        "ood": {"method": "knn_cosine", "k": a.k, "id_keep": a.id_keep, "threshold_per_domain": thr_domain,
                "threshold_per_crop_domain": thr_group},
        "verdict": {"confident": a.confident, "likely": a.likely},
        "reliability": reliability,
        "onnx_check_max_logit_diff": diff,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("calibration", "ood", "in_scope_test_flagged", "lab_field_detector_acc")}, indent=1))
    print(f"written {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
