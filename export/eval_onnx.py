"""Evaluate exported ONNX models with onnxruntime (CPU).

For each run:
  1. fp32 ONNX vs PyTorch on N val docs: max |logit diff| and argmax agreement (sanity: export is faithful)
  2. int8 ONNX on full val + test -> results/preds/<run_id>-int8_{val,test}.npy and a runs.csv row with
     config '<cfg>-int8' (same lr/seed/selected as the fp32 run), so eval.bootstrap can treat int8 models
     as configs (quantization cost = paired diff '<cfg>-int8' - '<cfg>').
Test predictions are saved but not scored

Run from source/:
  python -m export.eval_onnx --run-id D4_lr5e-05_s0
  python -m export.eval_onnx --selected
  python -m export.eval_onnx --name dummy4L --check-only      # export check only, nothing recorded
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from common import append_run, save_preds
from export.export_onnx import ONNX_DIR, selected_runs
from train import data
from train.loop import macro_f1, softmax

CHECK_DOCS = 200


def session(path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_logits(sess, ds, collate, batch_size: int = 16) -> np.ndarray:
    lengths = np.array([len(x) for x in ds["input_ids"]])
    order = np.argsort(-lengths, kind="stable")
    out = np.zeros((len(ds), len(config.LABELS)), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        b = collate([{"input_ids": ds[int(j)]["input_ids"]} for j in idx])
        out[idx] = sess.run(["logits"], {"input_ids": b["input_ids"].numpy(),
                                         "attention_mask": b["attention_mask"].numpy()})[0]
    return out


def check_export(name: str, ckpt, va, collate) -> dict:
    sub = va.select(range(CHECK_DOCS))
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).eval()
    with torch.no_grad():
        ref = []
        for i in range(0, len(sub), 16):
            b = collate([{"input_ids": x} for x in sub[i:i + 16]["input_ids"]])
            ref.append(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.numpy())
    ref = np.concatenate(ref)
    fp32 = ort_logits(session(ONNX_DIR / name / "model_fp32.onnx"), sub, collate)
    int8 = ort_logits(session(ONNX_DIR / name / "model_int8.onnx"), sub, collate)
    res = {"fp32_max_abs_diff": float(np.abs(fp32 - ref).max()),
           "fp32_argmax_agree": float((fp32.argmax(1) == ref.argmax(1)).mean()),
           "int8_argmax_agree_vs_fp32": float((int8.argmax(1) == ref.argmax(1)).mean())}
    print(f"  export check on {CHECK_DOCS} val docs: {res}")
    assert res["fp32_argmax_agree"] >= 0.995 and res["fp32_max_abs_diff"] < 1e-2, "fp32 ONNX != PyTorch"
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id")
    g.add_argument("--name", help="any exported name (with --check-only)")
    g.add_argument("--selected", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--seed0", action="store_true", help="with --selected: only the seed-0 run of each config")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(config.TEACHER_NAME)
    collate = data.make_collate(tok.pad_token_id)
    va, te = data.labeled("val", tok), data.labeled("test", tok)
    names = selected_runs(args.seed0) if args.selected else [args.run_id or args.name]
    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)

    for name in names:
        meta = json.loads((ONNX_DIR / name / "meta.json").read_text())
        print(f"== {name}")
        if Path(meta["checkpoint"]).exists():
            check = check_export(name, meta["checkpoint"], va, collate)
        else:   # e.g. locally, after unpacking the Colab ONNX bundle: the check already ran on Colab
            print("  (PyTorch checkpoint not available here; export check skipped, it runs on Colab)")
            check = {"int8_argmax_agree_vs_fp32": float("nan")}
        if args.check_only:
            continue
        int8_id = f"{name}-int8"
        if (config.PREDS_DIR / f"{int8_id}_test.npy").exists():
            print("  int8 predictions exist; skipping")
            continue
        sess = session(ONNX_DIR / name / "model_int8.onnx")
        t0 = time.time()
        lv = ort_logits(sess, va, collate)
        f1 = macro_f1(np.array(va["labels"]), lv)
        save_preds(int8_id, "val", softmax(lv))
        save_preds(int8_id, "test", softmax(ort_logits(sess, te, collate)))
        src = runs[runs.run_id == name].iloc[0].to_dict()
        append_run({**src, "run_id": int8_id, "config": f"{src['config']}-int8",
                    "model": f"{src['model']}-int8", "val_macro_f1": f"{f1:.4f}", "timestamp": "",
                    "notes": f"int8 {meta['int8_mb']:.0f}MB; fp32 val F1 {src['val_macro_f1']}; "
                             f"int8-vs-fp32 agree(200 val) {check['int8_argmax_agree_vs_fp32']:.3f}"})
        print(f"  int8 val macro-F1 {f1:.4f} (fp32 {src['val_macro_f1']})  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
