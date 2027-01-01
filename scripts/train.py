#!/usr/bin/env python3
"""Fine-tune a timm backbone on data/manifest.csv and evaluate on the test split (lab / field / per source).

Example (Kaggle, GPU on):
    python scripts/train.py --manifest data/manifest.csv --arch mobilenetv3_large_100 --epochs 15 --name mnv3_strong
    python scripts/train.py --arch efficientnet_b0 --epochs 15 --name effb0_strong
Paper-phase option: --train-sources / --test-sources for leave-one-source-out experiments.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import (BucketBatchSampler, CompositeDataset, ManifestDataset, MixedDataset, eval_tf, make_model, metrics, predict, read_manifest, read_parts,
                    train_tf, write_eval)

ROOT = Path(__file__).resolve().parents[1]


class AuxDataset(torch.utils.data.Dataset):
    """ManifestDataset + an auxiliary integer target per image (-1 = unknown) for model.aux_loss."""

    def __init__(self, base, df, codes):
        self.base = base
        idx = {c: i for i, c in enumerate(codes["cats"])}
        names = df.reset_index(drop=True).relpath.str.rsplit("/", n=1).str[-1]
        self.aux = [idx.get(codes["key"].get(n), -1) for n in names]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, y, self.aux[i]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=ROOT / "data/manifest.csv", type=Path)
    ap.add_argument("--arch", default="mobilenetv3_large_100")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--aug", choices=["strong", "light"], default="strong")
    ap.add_argument("--balanced", action="store_true", default=True, help="class-balanced sampling (default on)")
    ap.add_argument("--no-balanced", dest="balanced", action="store_false")
    ap.add_argument("--field-weight", type=float, default=2.0, help="extra sampling weight for field images")
    ap.add_argument("--train-sources", nargs="*", help="only train on these sources (leave-one-source-out)")
    ap.add_argument("--test-sources", nargs="*", help="only test on these sources")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--select", default="all",
                    help="checkpoint / early-stop metric: val macro-F1 over 'all' val images, or only one domain, e.g. "
                         "'field' (mixed lab+field training: lab val images outnumber field ones ~20:1)")
    ap.add_argument("--select-sources", nargs="*", help="checkpoint / early-stop metric = val ACCURACY on these "
                    "sources only (e.g. plantdoc cotton = field without rice); overrides --select")
    ap.add_argument("--select-crop", action="store_true", help="with --select-sources, score val accuracy with the "
                    "true crop known (only that crop's classes compete), as with the app's crop selector")
    ap.add_argument("--crop-loss", type=float, default=0.0, help="add this weight x a cross-entropy over the true "
                    "crop's classes only (look-alike diseases of one crop); the normal loss is kept")
    ap.add_argument("--boost-labels", nargs="*", default=[], help="extra sampling weight for FIELD images of these labels")
    ap.add_argument("--boost-weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: use at most N images per split")
    ap.add_argument("--name", default="")
    ap.add_argument("--runs", default=ROOT / "runs", type=Path)
    # proposed networks (7 Dec 2026); all off by default, so earlier runs are unchanged
    ap.add_argument("--lp-epochs", type=int, default=0, help="linear probing first: train only the new head for N epochs "
                    "(backbone frozen, eval mode); its test result is saved as lp_metrics.json")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0, help="backbone lr = lr x this; new parts get lr")
    ap.add_argument("--l2sp", type=float, default=0.0, help="L2-SP: alpha/2 ||w - w_start||^2 on backbone weights "
                    "(instead of weight decay toward 0)")
    ap.add_argument("--aux-csv", help="per-image metadata for auxiliary losses (e.g. Paddy Doctor train.csv)")
    ap.add_argument("--aux-key", default="image_id", help="column matched to the image file name")
    ap.add_argument("--aux-cols", nargs="*", default=[], help="columns joined into one auxiliary target (e.g. variety age)")
    ap.add_argument("--init-from", type=Path, help="start from this run folder's best.pt (same arch and labels), e.g. "
                    "to continue a combined model on extra data; its labels.json must equal this manifest's labels")
    # phase 7 (10 Dec 2026): leaf -> lesion -> classifier. Off by default, so earlier runs are unchanged
    ap.add_argument("--parts-csv", type=Path, help="parts.csv from build_parts.py: the input becomes a 2x2 composite of "
                    "the whole photo + 3 lesion parts (each tile --size/2 px)")
    ap.add_argument("--input-hw", type=int, nargs=2, metavar=("H", "W"), help="E2: non-square input at native "
                    "resolution, e.g. 640 480 for Paddy Doctor (replaces --size; photos turned to this orientation)")
    ap.add_argument("--native-sources", nargs="*", default=[], help="option 2: these sources (e.g. paddy_doctor) are read "
                    "from the original photo at --native-hw; all others at --size from the 256 px copy. Batches never mix "
                    "the two sizes (use with an attention-MIL arch, which accepts any input size)")
    ap.add_argument("--native-hw", type=int, nargs=2, default=[640, 480], metavar=("H", "W"))
    ap.add_argument("--native-bs", type=int, default=16, help="batch size for the native-resolution batches")
    a = ap.parse_args()
    if a.native_sources and (a.input_hw or a.parts_csv):
        raise SystemExit("--native-sources cannot be combined with --input-hw or --parts-csv")
    if a.input_hw and a.parts_csv:
        raise SystemExit("--input-hw and --parts-csv cannot be combined")
    size = tuple(a.input_hw) if a.input_hw else a.size

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = datetime.now().strftime("%Y%m%d-%H%M") + (f"_{a.name}" if a.name else f"_{a.arch}")
    out = a.runs / run_id
    out.mkdir(parents=True, exist_ok=True)

    df = read_manifest(a.manifest)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    if a.train_sources:
        tr, va = tr[tr.source.isin(a.train_sources)], va[va.source.isin(a.train_sources)]
    if a.test_sources:
        te = df[df.source.isin(a.test_sources)]  # whole held-out source becomes the test set
    if a.limit:
        tr, va, te = (d.sample(min(a.limit, len(d)), random_state=a.seed) for d in (tr, va, te))
    labels = sorted(tr.label.unique())
    te = te[te.label.isin(labels)]
    va = va[va.label.isin(labels)]
    if a.native_sources:   # eval sets ordered small-size rows first, native rows last (one size per batch)
        va = pd.concat([va[~va.source.isin(a.native_sources)], va[va.source.isin(a.native_sources)]])
        te = pd.concat([te[~te.source.isin(a.native_sources)], te[te.source.isin(a.native_sources)]])
    print(f"device={device} train={len(tr)} val={len(va)} test={len(te)} classes={len(labels)}")

    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           "run_id": run_id, "git": git_commit(), "started": datetime.now().isoformat(),
           "n_train": len(tr), "n_val": len(va), "n_test": len(te), "num_classes": len(labels)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "labels.json").write_text(json.dumps(labels, indent=2))

    aux_codes = None
    if a.aux_csv:   # auxiliary target per image (e.g. capture session = variety + age), coded 0..K-1; -1 = unknown
        m = pd.read_csv(a.aux_csv, dtype=str)
        key = dict(zip(m[a.aux_key], m[a.aux_cols].agg("_".join, axis=1)))
        vals = tr.relpath.str.rsplit("/", n=1).str[-1].map(key)
        cats = sorted(vals.dropna().unique())
        aux_codes = {"cats": cats, "key": key}
        print(f"aux target {'+'.join(a.aux_cols)}: {len(cats)} values, {vals.isna().mean():.1%} of train images unmatched")

    sampler = None
    if a.balanced:
        cls_w = 1.0 / tr.label.map(tr.label.value_counts())
        w = cls_w * np.where(tr.domain == "field", a.field_weight, 1.0)
        if a.boost_labels:
            w = w * np.where((tr.domain == "field") & tr.label.isin(a.boost_labels), a.boost_weight, 1.0)
        sampler = WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double), len(tr), replacement=True)
    pin = device.type == "cuda"
    parts = read_parts(a.parts_csv) if a.parts_csv else None
    if parts is not None:
        miss = [(n, (~d.relpath.isin(parts.index)).sum()) for n, d in (("train", tr), ("val", va), ("test", te))]
        print("photos without parts (whole photo used in every tile): " + ", ".join(f"{n} {m}" for n, m in miss))

    def make_ds(d, train):
        if a.native_sources:
            st = a.aug == "strong"
            return MixedDataset(d, labels, train_tf(a.size, st) if train else eval_tf(a.size),
                                train_tf(tuple(a.native_hw), st) if train else eval_tf(tuple(a.native_hw)),
                                d.source.isin(a.native_sources).values)
        if parts is not None:
            return CompositeDataset(d, labels, parts, a.size, train, strong=a.aug == "strong")
        return ManifestDataset(d, labels, train_tf(size, a.aug == "strong") if train else eval_tf(size),
                               col="orig_path" if a.input_hw else "path")

    ds_tr = make_ds(tr, True)
    if aux_codes:
        ds_tr = AuxDataset(ds_tr, tr, aux_codes)
    if a.native_sources:
        nat = lambda d: d.source.isin(a.native_sources).values
        wts = (cls_w * np.where(tr.domain == "field", a.field_weight, 1.0)).values if a.balanced else None
        if wts is not None and a.boost_labels:
            wts = wts * np.where((tr.domain == "field") & tr.label.isin(a.boost_labels), a.boost_weight, 1.0)
        dl_tr = DataLoader(ds_tr, batch_sampler=BucketBatchSampler(nat(tr), a.bs, a.native_bs, wts, len(tr),
                                                                     seed=a.seed), num_workers=a.workers, pin_memory=pin)
        dl_va = DataLoader(make_ds(va, False), batch_sampler=BucketBatchSampler(nat(va), a.bs * 2, a.native_bs * 2,
                                                                                train=False), num_workers=a.workers,
                           pin_memory=pin)
        dl_te = DataLoader(make_ds(te, False), batch_sampler=BucketBatchSampler(nat(te), a.bs * 2, a.native_bs * 2,
                                                                                train=False), num_workers=a.workers,
                           pin_memory=pin)
    else:
        dl_tr = DataLoader(ds_tr, a.bs, sampler=sampler, shuffle=sampler is None, num_workers=a.workers,
                           pin_memory=pin, drop_last=True)
        dl_va = DataLoader(make_ds(va, False), a.bs * 2, num_workers=a.workers, pin_memory=pin)
        dl_te = DataLoader(make_ds(te, False), a.bs * 2, num_workers=a.workers, pin_memory=pin)

    model = make_model(a.arch, len(labels), pretrained=not a.no_pretrained, labels=labels)
    if aux_codes:
        model.setup_aux(len(aux_codes["cats"]))
    if a.init_from:
        old = json.loads((a.init_from / "labels.json").read_text())
        if old != labels:
            raise SystemExit(f"--init-from labels differ from this manifest's labels ({len(old)} vs {len(labels)})")
        model.load_state_dict(torch.load(a.init_from / "best.pt", map_location="cpu"))
        print(f"initialised from {a.init_from}")
    model = model.to(device)
    # new = parameters not in the pretrained start (head, adapters); model.new_parameters() if defined, else the classifier
    new_ids = {id(p) for p in (model.new_parameters() if hasattr(model, "new_parameters")
                               else model.get_classifier().parameters())}
    backbone = [p for p in model.parameters() if id(p) not in new_ids]
    new = [p for p in model.parameters() if id(p) in new_ids]
    start = [p.detach().clone() for p in backbone] if a.l2sp > 0 else None
    crit = torch.nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    crop_of = np.array([l.split("__")[0] for l in labels])
    same_crop = torch.tensor(crop_of[:, None] == crop_of[None, :], device=device)   # [true class, class]

    def crop_ce(logits, y):
        """cross-entropy over the true crop's classes only, label smoothing spread over those classes."""
        allowed = same_crop[y]
        lp = torch.log_softmax(logits.float().masked_fill(~allowed, -1e4), 1)
        nll = -lp.gather(1, y[:, None])[:, 0]
        smooth = -(lp * allowed).sum(1) / allowed.sum(1)
        return ((1 - a.label_smoothing) * nll + a.label_smoothing * smooth).mean()

    def step_loss(batch):
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss = crit(out, y)
            if a.crop_loss:
                loss = loss + a.crop_loss * crop_ce(out, y)
            if len(batch) > 2:
                loss = loss + model.aux_loss(batch[2].to(device, non_blocking=True))
        if start is not None:
            loss = loss + a.l2sp / 2 * sum(((p - p0) ** 2).sum() for p, p0 in zip(backbone, start))
        return loss

    if a.lp_epochs:   # linear probing: frozen backbone in eval mode, only the new parts train
        for p in backbone:
            p.requires_grad_(False)
        opt_lp = torch.optim.AdamW(new, lr=a.lr, weight_decay=a.wd)
        sc_lp = torch.amp.GradScaler(enabled=device.type == "cuda")
        for ep in range(1, a.lp_epochs + 1):
            model.eval()
            for mod in model.modules():
                if any(id(p) in new_ids for p in mod.parameters(recurse=False)):
                    mod.train()
            t0 = time.time(); tot = 0.0
            for batch in dl_tr:
                loss = step_loss(batch)
                opt_lp.zero_grad(set_to_none=True); sc_lp.scale(loss).backward(); sc_lp.step(opt_lp); sc_lp.update()
                tot += loss.item()
            probs, yv = predict(model, dl_va, device)
            print(f"lp {ep:02d} loss {tot / max(1, len(dl_tr)):.3f} val_f1 {metrics(yv, probs.argmax(1), len(labels))['macro_f1']:.4f} "
                  f"({time.time()-t0:.0f}s)")
        probs, yt = predict(model, dl_te, device)
        write_eval(out, te, labels, probs, yt, prefix="lp_")
        for p in backbone:
            p.requires_grad_(True)
        del opt_lp

    if hasattr(model, "param_groups"):   # model-defined groups (W10)
        groups = model.param_groups(a.lr)
    else:
        groups = [{"params": backbone, "lr": a.lr * a.backbone_lr_mult, "weight_decay": 0.0 if a.l2sp > 0 else a.wd},
                  {"params": new, "lr": a.lr}]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    steps = max(1, a.epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    hist, best, bad = [], -1.0, 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for batch in dl_tr:
            loss = step_loss(batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        probs, yv = predict(model, dl_va, device)
        vloss = float(torch.nn.functional.nll_loss(torch.log(torch.tensor(probs) + 1e-9), torch.tensor(yv)))
        m = metrics(yv, probs.argmax(1), len(labels))
        row = {"epoch": ep, "train_loss": tot / max(1, len(dl_tr)), "val_loss": vloss,
               "val_acc": m["acc"], "val_macro_f1": m["macro_f1"]}
        dom = va.domain.values
        if len(set(dom)) > 1:  # per-domain val scores (only for mixed lab + field val sets; old runs unchanged)
            for d in sorted(set(dom)):
                md = metrics(yv[dom == d], probs.argmax(1)[dom == d], len(labels))
                row[f"val_{d}_acc"], row[f"val_{d}_macro_f1"] = md["acc"], md["macro_f1"]
        score = m["macro_f1"] if a.select == "all" else row.get(f"val_{a.select}_macro_f1")
        if a.select_sources:
            ms = va.source.isin(a.select_sources).values
            if not ms.any():
                raise SystemExit(f"--select-sources {a.select_sources}: no val images")
            pv = probs
            if a.select_crop:   # only the true crop's classes compete
                pv = np.where(same_crop.cpu().numpy()[yv], probs, -1.0)
            sm = metrics(yv[ms], pv.argmax(1)[ms], len(labels))
            row["val_sel_acc"], row["val_sel_macro_f1"] = sm["acc"], sm["macro_f1"]
            score = sm["acc"]
        if score is None:
            raise SystemExit(f"--select {a.select}: no val images with domain '{a.select}'")
        hist.append(row)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        print(f"ep {ep:02d} loss {row['train_loss']:.3f} val_f1 {m['macro_f1']:.4f} select({'+'.join(a.select_sources) if a.select_sources else a.select}) {score:.4f} "
              f"({time.time()-t0:.0f}s)")
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    probs, yt = predict(model, dl_te, device)
    res = write_eval(out, te, labels, probs, yt)
    cfg["finished"] = datetime.now().isoformat(); cfg["best_val_macro_f1"] = best
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps({"overall": res["overall"], "by_domain": res["by_domain"]}, indent=2))
    print(f"run saved to {out}")


if __name__ == "__main__":
    main()
