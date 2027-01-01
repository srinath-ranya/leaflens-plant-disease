#!/usr/bin/env python3
"""Export a run to ONNX (fp32 + int8) for the web app, and check the accuracy drop.

    python scripts/export_onnx.py --run runs/<run_id> --manifest data/manifest.csv --to-app

Writes runs/<run_id>/model_fp32.onnx and model_int8.onnx. With --to-app, copies the chosen model
(int8 if its accuracy drop is within --max-drop, else fp32) plus labels.json and meta.json into app/model/.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import CROP_PCT, MEAN, STD, eval_tf, load_image, load_run_model

ROOT = Path(__file__).resolve().parents[1]


def ort_accuracy(onnx_path, df, labels, size, n):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tf = eval_tf(size)
    idx = {l: i for i, l in enumerate(labels)}
    rows = df.sample(min(n, len(df)), random_state=0)
    correct = 0
    for r in rows.itertuples():
        x = tf(load_image(r.path)).unsqueeze(0).numpy()
        correct += int(sess.run(None, {"input": x})[0].argmax() == idx[r.label])
    return correct / max(1, len(rows))


class CalibReader:
    def __init__(self, df, size, n):
        self.tf = eval_tf(size)
        self.paths = list(df.sample(min(n, len(df)), random_state=1).path)

    def get_next(self):
        if not self.paths:
            return None
        return {"input": self.tf(load_image(self.paths.pop())).unsqueeze(0).numpy()}

    def rewind(self):  # required by newer onnxruntime versions
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--manifest", default=ROOT / "data/manifest.csv", type=Path)
    ap.add_argument("--calib", type=int, default=300, help="calibration images for int8")
    ap.add_argument("--check", type=int, default=500, help="test images for accuracy check")
    ap.add_argument("--max-drop", type=float, default=0.01)
    ap.add_argument("--to-app", action="store_true")
    a = ap.parse_args()

    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    model, labels, cfg = load_run_model(a.run)
    size = cfg["size"]
    fp32 = a.run / "model_fp32.onnx"
    torch.onnx.export(model, torch.randn(1, 3, size, size), str(fp32), input_names=["input"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    print(f"fp32: {fp32} ({fp32.stat().st_size/1e6:.1f} MB)")

    df = pd.read_csv(a.manifest)
    df = df[(df.keep == 1) & df.label.isin(labels)]
    pre = a.run / "model_pre.onnx"
    int8 = a.run / "model_int8.onnx"
    quant_pre_process(str(fp32), str(pre))
    reader = type("R", (CalibReader, CalibrationDataReader), {})(df[df.split == "train"], size, a.calib)
    quantize_static(str(pre), str(int8), reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    pre.unlink(missing_ok=True)
    print(f"int8: {int8} ({int8.stat().st_size/1e6:.1f} MB)")

    test = df[df.split == "test"]
    acc32 = ort_accuracy(fp32, test, labels, size, a.check)
    acc8 = ort_accuracy(int8, test, labels, size, a.check)
    print(f"accuracy on {min(a.check, len(test))} test images: fp32 {acc32:.4f}  int8 {acc8:.4f}")
    choice = int8 if acc32 - acc8 <= a.max_drop else fp32
    summary = {"fp32_mb": fp32.stat().st_size / 1e6, "int8_mb": int8.stat().st_size / 1e6,
               "fp32_acc": acc32, "int8_acc": acc8, "chosen": choice.name}
    (a.run / "export.json").write_text(json.dumps(summary, indent=2))

    if a.to_app:
        dst = ROOT / "app/model"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(choice, dst / "model.onnx")
        (dst / "labels.json").write_text(json.dumps(labels))
        (dst / "meta.json").write_text(json.dumps({"input_size": size, "crop_pct": CROP_PCT, "mean": MEAN, "std": STD,
                                                   "run_id": cfg["run_id"], "arch": cfg["arch"],
                                                   "format": choice.name}, indent=2))
        print(f"copied {choice.name} -> {dst/'model.onnx'}. Bump CACHE_VERSION in app/sw.js so phones update.")
        print("If the app fails to load the int8 model in a browser, re-run with --max-drop -1 to force fp32.")


if __name__ == "__main__":
    main()
