"""Pack the exported ONNX models needed locally into one zip on Drive (run on Colab after export_onnx).

Contents: for every selected run (T, G*, D*, X*): model_int8.onnx + meta.json; for the seed-0 teacher also
model_fp32.onnx (fp32 teacher is on the latency frontier). Students' fp32 ONNX is not needed locally: their
fp32 F1 comes from the PyTorch predictions already in results/preds/.

Run from source/ (Colab):  python -m export.make_bundle      -> artifacts/onnx_bundle.zip
Locally:  unzip onnx_bundle.zip -d artifacts/onnx/
"""
import zipfile

import pandas as pd

import config
from export.export_onnx import ONNX_DIR, selected_runs


def main() -> None:
    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False).set_index("run_id")
    out = config.ARTIFACTS_DIR / "onnx_bundle.zip"
    total = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for rid in selected_runs():
            files = ["meta.json", "model_int8.onnx"]
            if runs.loc[rid, "config"] == "T" and runs.loc[rid, "seed"] == "0":
                files.append("model_fp32.onnx")
            for f in files:
                path = ONNX_DIR / rid / f
                z.write(path, f"{rid}/{f}")
                total += path.stat().st_size
            print(f"  {rid}: {', '.join(files)}")
    print(f"-> {out}  ({total / 2**30:.2f} GB)")


if __name__ == "__main__":
    main()
