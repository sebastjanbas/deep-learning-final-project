"""Export a trained checkpoint to ONNX (fp32) and int8 (dynamic quantization, QInt8 weights).

Same procedure for every model:
  torch.onnx.export (opset 17, dynamic batch + sequence axes) -> onnxruntime.quantization.quantize_dynamic(QInt8)

Outputs: artifacts/onnx/<run_id>/model_fp32.onnx, model_int8.onnx, meta.json (sizes, params, layers)

Run from source/:
  python -m export.export_onnx --run-id D4_lr5e-05_s0
  python -m export.export_onnx --selected              # every selected run of T/G/D/X configs in runs.csv
  python -m export.export_onnx --checkpoint <dir> --name dummy   # any HF checkpoint dir
"""
import argparse
import json
import os
import warnings
from pathlib import Path

import onnx
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification

import config

ONNX_DIR = Path(os.environ.get("DL_ONNX_DIR", config.ARTIFACTS_DIR / "onnx"))
NEURAL_CONFIGS = ("T", "G", "D", "X")


class LogitsOnly(torch.nn.Module):
    """Wrap the HF model so the ONNX graph has exactly (input_ids, attention_mask) -> logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(ckpt: Path, name: str, force: bool = False) -> dict:
    out = ONNX_DIR / name
    fp32, int8, meta_path = out / "model_fp32.onnx", out / "model_int8.onnx", out / "meta.json"
    if meta_path.exists() and not force:
        print(f"{name}: already exported")
        return json.loads(meta_path.read_text())
    out.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(ckpt).eval()
    model.config.return_dict = True
    wrapped = LogitsOnly(model).eval()
    ids = torch.randint(5, 1000, (1, 64), dtype=torch.long)
    mask = torch.ones_like(ids)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapped, (ids, mask), str(fp32), dynamo=False, opset_version=17,
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
        )
    onnx.checker.check_model(str(fp32))
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    params = sum(p.numel() for p in model.parameters())
    meta = {"name": name, "checkpoint": str(ckpt), "layers": model.config.num_hidden_layers, "params": params,
            "fp32_mb": fp32.stat().st_size / 2**20, "int8_mb": int8.stat().st_size / 2**20}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"{name}: {meta['layers']}L, {params / 1e6:.1f}M params, "
          f"fp32 {meta['fp32_mb']:.0f} MB -> int8 {meta['int8_mb']:.0f} MB")
    return meta


def selected_runs(seed0_only: bool = False) -> list[str]:
    """Selected runs of the neural configs (T, G*, D*, X*), excluding LR-trial and int8 rows."""
    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)
    keep = runs.config.str[0].isin(NEURAL_CONFIGS) & ~runs.config.str.contains("trial|int8") & (runs.selected == "1")
    if seed0_only:
        keep &= runs.seed == "0"
    return runs[keep].run_id.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id")
    g.add_argument("--selected", action="store_true")
    g.add_argument("--checkpoint")
    ap.add_argument("--name", help="output name when using --checkpoint")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.checkpoint:
        export(Path(args.checkpoint), args.name or Path(args.checkpoint).parent.name, args.force)
        return
    ids = selected_runs() if args.selected else [args.run_id]
    for rid in ids:
        export(config.CKPT_DIR / rid / "best", rid, args.force)


if __name__ == "__main__":
    main()
