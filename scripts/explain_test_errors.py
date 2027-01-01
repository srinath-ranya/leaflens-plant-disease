"""Why does the deployed model reach only ~80% on field test photos (PlantDoc + cotton)? (11 Dec 2026)

For every validation and test photo of PlantDoc and cotton, compares the photo with the model's TRAINING photos in the
model's own feature space (ConvNeXt-T, the deployed model) and by simple image measurements:
  - nearest training photos (cosine similarity of L2-normalised penultimate features): their labels, the similarity to
    the closest training photo of the true class (field and lab separately) and of the predicted class;
  - leaf cover (share of pixels that are leaf-coloured), number of leaves found by the app's leaf finder, background
    clutter (edge density outside the leaf), sharpness (variance of the Laplacian), brightness;
  - training composition of the true class (lab vs field photos).
Writes per-photo rows, a summary, and the web page data (chosen errors and their similarity to training photos, no
photos) for the app's "Why 80%?" page.

    python scripts/explain_test_errors.py --data $PD_DATA --web web/content/hood
Step 1 (features, GPU, ~10 min) is cached in <out>/features.npz; later runs only re-analyse.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))
from common import eval_tf, load_image, load_run_model, read_manifest  # noqa: E402

RUN = "20261209-1620_pvleaf_convnext-lr1e-4_s0"   # registry convnext-combined
FIELD_SRC = {"plantdoc", "plantdoc_leaf", "cotton"}


class Imgs(torch.utils.data.Dataset):
    def __init__(self, files, tf):
        self.files, self.tf = list(files), tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            return self.tf(load_image(self.files[i])), i
        except Exception:   # noqa: BLE001
            return torch.zeros(3, 224, 224), -1


@torch.no_grad()
def features(model, files, device, bs=96, workers=3):
    dl = torch.utils.data.DataLoader(Imgs(files, eval_tf(224)), batch_size=bs, num_workers=workers)
    F, L = [], []
    for x, _ in dl:
        x = x.to(device)
        with torch.autocast("cuda", enabled=device == "cuda"):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
            lg = model.get_classifier()(f)
        F.append(f.float().cpu().numpy())
        L.append(lg.float().cpu().numpy())
    return np.concatenate(F), np.concatenate(L)


def measures(path: str) -> dict:
    """simple image measurements on a 256 px copy."""
    im = load_image(path)
    w, h = im.size
    small = im.copy()
    small.thumbnail((256, 256))
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    hue, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    leaf = (hue >= 20) & (hue <= 170) & (sat > 0.18) & (val > 0.15)   # green to yellow-brown leaf tissue
    g = np.asarray(small.convert("L"), dtype=np.float32)
    gx, gy = np.abs(np.diff(g, axis=1))[:-1, :], np.abs(np.diff(g, axis=0))[:, :-1]
    grad = gx + gy
    bg = ~leaf[:-1, :-1]
    lap = np.asarray(small.convert("L").filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], 1, 128)),
                     dtype=np.float32)
    return {"short_side": min(w, h), "leaf_cover": float(leaf.mean()),
            "clutter": float(grad[bg].mean()) if bg.any() else 0.0,
            "sharpness": float(lap.var()), "brightness": float(val.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="default: <data>/analysis/test_explain")
    ap.add_argument("--web", type=Path, help="write the app page data here (e.g. web/content/hood)")
    ap.add_argument("--examples", type=int, default=24)
    ap.add_argument("--registry-model", default="convnext-combined", help="registry model whose kNN bank gets labels")
    ap.add_argument("--support-out", type=Path,
                    help="folder for support.json and bank_labels/<model>.json (backend/data); the registry is not touched")
    a = ap.parse_args()
    out = a.out or a.data / "analysis" / "test_explain"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    man = read_manifest(a.data / "data" / "pvall_leaf" / "manifest.csv")
    tr = man[(man.split == "train") & (man.source != "paddy_doctor")].reset_index(drop=True)
    ev = man[man.source.isin(["plantdoc", "cotton"]) & man.split.isin(["val", "test"])].reset_index(drop=True)
    ev_files = [p if isinstance(p, str) else q for p, q in zip(ev.orig_path, ev.path)]   # the full photo, as the app

    cache = out / "features.npz"
    model, labels, _ = load_run_model(a.data / "runs" / RUN, device)
    if cache.exists():
        z = np.load(cache)
        Ftr, Fev, Lev = z["Ftr"], z["Fev"], z["Lev"]
    else:
        print(f"features: {len(tr)} train, {len(ev)} val/test photos", flush=True)
        Ftr, _ = features(model, tr.path, device)
        Fev, Lev = features(model, ev_files, device)
        np.savez(cache, Ftr=Ftr, Fev=Fev, Lev=Lev)
    idx = {l: i for i, l in enumerate(labels)}
    crop_of = np.array([l.split("__")[0] for l in labels])

    def l2n(F):
        return F / np.linalg.norm(F, axis=1, keepdims=True).clip(1e-8)

    Ntr, Nev = l2n(Ftr), l2n(Fev)
    ytr = tr.label.map(idx).values
    yev = ev.label.map(idx).values
    field_tr = tr.source.isin(FIELD_SRC).values
    pred = Lev.argmax(1)
    # restricted to the user's crop (crop selector)
    Lc = Lev.copy()
    for i in range(len(ev)):
        Lc[i, crop_of != crop_of[yev[i]]] = -1e9
    pred_crop = Lc.argmax(1)

    rows = []
    S_all = Nev @ Ntr.T   # (n_ev, n_tr)
    for i in range(len(ev)):
        s = S_all[i]
        top = np.argsort(-s)[:10]
        t, p = yev[i], pred[i]
        m_true = ytr == t
        r = {"split": ev.split[i], "source": ev.source[i], "label": labels[t], "pred": labels[p],
             "pred_with_crop": labels[pred_crop[i]], "correct": int(p == t), "correct_with_crop": int(pred_crop[i] == t),
             "nn1_label": labels[ytr[top[0]]], "nn1_sim": float(s[top[0]]),
             "nn10_true_share": float((ytr[top] == t).mean()), "nn10_pred_share": float((ytr[top] == p).mean()),
             "nn10_field_share": float(field_tr[top].mean()),
             "sim_true_field": float(s[m_true & field_tr].max()) if (m_true & field_tr).any() else np.nan,
             "sim_true_lab": float(s[m_true & ~field_tr].max()) if (m_true & ~field_tr).any() else np.nan,
             "sim_pred": float(s[ytr == p].max()) if (ytr == p).any() else np.nan,   # rice: not in this train set
             "novelty": float(1 - np.sort(s)[-10]),
             "n_train_field_true": int((m_true & field_tr).sum()), "n_train_lab_true": int((m_true & ~field_tr).sum()),
             "file": ev_files[i], "nn_true_idx": json.dumps([int(j) for j in np.argsort(-np.where(m_true, s, -9))[:3]]),
             "nn_pred_idx": json.dumps([int(j) for j in np.argsort(-np.where(ytr == p, s, -9))[:3]])}
        rows.append(r)
    df = pd.DataFrame(rows)

    mfile = out / "measures.csv"
    if mfile.exists():
        M = pd.read_csv(mfile)
    else:
        from leaves import LeafFinder
        finder = LeafFinder(a.data / "registry" / "leaf-detector")
        ms = []
        for f in df.file:
            d = measures(f)
            try:
                d["leaves"] = len(finder.find(load_image(f)))
            except Exception:   # noqa: BLE001
                d["leaves"] = np.nan
            ms.append(d)
        M = pd.DataFrame(ms)
        M.to_csv(mfile, index=False)
    df = pd.concat([df, M], axis=1)

    # training-photo measurements for the classes in the test set (field photos all, lab photos 60 per class)
    tmfile = out / "train_measures.csv"
    if tmfile.exists():
        TM = pd.read_csv(tmfile)
    else:
        keep = tr.label.isin(set(df.label))
        trf = tr[keep & tr.source.isin(["plantdoc", "cotton"])]
        trl = tr[keep & (tr.source == "pv38")].groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(60, len(g)), random_state=0))
        sel = pd.concat([trf, trl])
        files = [p if isinstance(p, str) else q for p, q in zip(sel.orig_path, sel.path)]
        TM = pd.DataFrame([measures(f) for f in files])
        TM["label"], TM["domain"] = sel.label.values, np.where(sel.source == "pv38", "lab", "field")
        TM.to_csv(tmfile, index=False)

    hand = a.data / "analysis" / "errors_convnext_plantdoc" / "error_list_hand.csv"
    if hand.exists():
        H = pd.read_csv(hand)
        H["key"] = H.orig.str.replace("\\", "/").str.lower()
        df["key"] = df.file.str.replace("\\", "/").str.lower()
        df = df.merge(H[["key", "hand"]], on="key", how="left").drop(columns="key")
    df.to_csv(out / "per_photo.csv", index=False)

    # ---------------- summary (test only)
    te = df[df.split == "test"].reset_index(drop=True)
    ok, bad = te[te.correct == 1], te[te.correct == 0]
    S = {"n_test": len(te), "acc": te.correct.mean(), "acc_with_crop": te.correct_with_crop.mean(),
         "by_source": te.groupby("source").correct.mean().to_dict()}

    def cmp(col):
        x, y = ok[col].dropna(), bad[col].dropna()
        return {"right_median": float(x.median()), "wrong_median": float(y.median()),
                "p": float(mannwhitneyu(x, y).pvalue)}

    S["right_vs_wrong"] = {c: cmp(c) for c in ["nn1_sim", "nn10_true_share", "nn10_field_share", "sim_true_field",
                                                 "sim_true_lab", "novelty", "leaf_cover", "leaves", "clutter",
                                                 "sharpness", "brightness", "short_side", "n_train_field_true"]}
    S["wrong_nn1_is_pred"] = float((bad.nn1_label == bad.pred).mean())
    S["wrong_nn10_majority_pred"] = float((bad.nn10_pred_share > bad.nn10_true_share).mean())
    S["wrong_sim_pred_gt_true_field"] = float((bad.sim_pred > bad.sim_true_field).mean())
    S["right_nn1_is_true"] = float((ok.nn1_label == ok.label).mean())
    # accuracy by bins
    def bins(col, q=4):
        b = pd.qcut(te[col].rank(method="first"), q, labels=False)
        g = te.groupby(b)
        return [{"lo": float(te[col][b == k].min()), "hi": float(te[col][b == k].max()), "n": int((b == k).sum()),
                 "acc": float(g.correct.mean()[k])} for k in range(q)]
    S["acc_by"] = {c: bins(c) for c in ["novelty", "nn10_true_share", "leaf_cover", "clutter", "sim_true_field"]}
    S["acc_by_leaves"] = te.assign(lv=te.leaves.clip(upper=3)).groupby("lv").correct.agg(["mean", "size"]).reset_index(
    ).rename(columns={"mean": "acc", "size": "n"}).to_dict("records")
    # class level: field training photos vs test accuracy
    cl = te.groupby("label").agg(acc=("correct", "mean"), n=("correct", "size"), field=("n_train_field_true", "first"),
                                 lab=("n_train_lab_true", "first")).reset_index()
    cl5 = cl[cl.n >= 5]
    S["class_field_train_vs_acc_spearman"] = dict(zip(["rho", "p"], map(float, spearmanr(cl5.field, cl5.acc))))
    S["classes"] = cl.sort_values("acc").to_dict("records")
    # training photos vs test photos (measurements)
    tmd = TM.groupby("domain")[["leaf_cover", "clutter", "sharpness", "short_side"]].median().to_dict("index")
    S["train_medians"] = tmd
    S["test_medians"] = {"right": ok[["leaf_cover", "clutter", "sharpness", "short_side"]].median().to_dict(),
                         "wrong": bad[["leaf_cover", "clutter", "sharpness", "short_side"]].median().to_dict()}
    if "hand" in te:
        S["hand"] = te[te.correct == 0].hand.fillna("(cotton or not sorted)").str[:1].value_counts().to_dict()
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: S[k] for k in S if k not in ("classes", "acc_by")}, indent=1, default=float))
    print(json.dumps(S["acc_by"], indent=1))

    if a.support_out:
        write_support(a, df, Nev, labels)
    if a.web:
        write_web(a.web, te, tr, S, labels)


LEVELS = [("close", "Close match", 0.95), ("similar", "Similar", 0.90), ("loose", "Loose match", 0.80),
          ("unlike", "Unlike the training photos", -1.0)]   # thresholds chosen on validation photos


def write_support(a, df, Nev, labels):
    """label every row of the registry model's kNN bank (same seeded sample as export_registry.py; checked: cos 1.0
    between recomputed features and the bank rows) and write how often answers were right on field test photos by the
    closeness of the nearest training photo of the answer."""
    reg = a.data / "registry" / a.registry_model
    meta = json.loads((reg / "meta.json").read_text(encoding="utf-8"))
    bank = np.load(reg / "bank.npy").astype(np.float32)
    m = pd.read_csv(a.data / "data" / meta["trained_on"] / "manifest.csv")
    m = m[(m.keep == 1) & m.label.isin(labels)]
    cap = lambda g: g.sample(min(len(g), 400 if g.name[1] == "field" else 100), random_state=0)   # noqa: E731
    br = m[m.split == "train"].groupby(["label", "domain"], group_keys=False).apply(cap)
    assert len(br) == len(bank), (len(br), len(bank))
    idx = {l: i for i, l in enumerate(labels)}
    by, bf = br.label.map(idx).values, (br.domain == "field").values
    (a.support_out / "bank_labels").mkdir(parents=True, exist_ok=True)
    (a.support_out / "bank_labels" / f"{a.registry_model}.json").write_text(
        json.dumps({"n": len(by), "labels": by.tolist(), "field": bf.astype(int).tolist()}), encoding="utf-8")
    S = Nev @ bank.T
    pred = df.pred.map(idx).values
    near = np.array([S[i][by == pred[i]].max() for i in range(len(df))])
    ok = df.correct.values.astype(bool)
    levels, hi = [], 9.0
    for lid, name, lo in LEVELS:
        sel = {sp: (df.split == sp).values & (near >= lo) & (near < hi) for sp in ("val", "test")}
        levels.append({"id": lid, "name": name, "min_sim": lo, "val_acc": float(ok[sel["val"]].mean()),
                       "test_acc": float(ok[sel["test"]].mean()), "test_n": int(sel["test"].sum())})
        hi = lo
    out = {"models": [a.registry_model], "source": "field test photos (PlantDoc + cotton), ConvNeXt-T",
           "levels": levels}
    (a.support_out / "support.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def write_web(web: Path, te, tr, S, labels):
    web.mkdir(parents=True, exist_ok=True)
    bad = te[te.correct == 0].copy()
    # examples: spread over the hand categories and sources, most typical first
    bad["code"] = bad.get("hand", pd.Series(index=bad.index, dtype=str)).fillna("G").str[:1]   # G: not hand-sorted
    bad.loc[bad.source == "cotton", "code"] = "Z"
    same_crop = bad.label.str.split("__").str[0] == bad.pred.str.split("__").str[0]
    bad.loc[bad.code.isin(["W", "X"]) & same_crop, "code"] = "G"   # a crop error that is not one (sort slip)
    picks = []
    for cat, n in [("C", 8), ("W", 3), ("X", 2), ("R", 3), ("S", 1), ("L", 2), ("O", 2), ("Z", 3)]:
        g = bad[bad.code == cat].sort_values("nn10_pred_share", ascending=False)
        first = g.drop_duplicates("label")   # one example per disease first, then the rest
        picks += list(pd.concat([first, g.drop(first.index)]).index[:n])
    picks = picks[:24]

    ex = []
    for i in picks:
        r = bad.loc[i]
        ex.append({"source": r.source, "label": r.label, "pred": r.pred, "pred_with_crop": r.pred_with_crop,
                   "category": r.code, "sim_true": r.sim_true_field, "sim_pred": r.sim_pred,
                   "n_train_field_true": int(r.n_train_field_true), "n_train_lab_true": int(r.n_train_lab_true)})
    (web / "why-examples.json").write_text(json.dumps({"examples": ex}, indent=1, default=float), encoding="utf-8")
    print(f"web data: {len(ex)} examples -> {web}")


if __name__ == "__main__":
    main()
