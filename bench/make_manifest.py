"""Choose which models the browser benchmark runs, and which documents it uses.

Writes:
  bench/manifest.json             the models: TF-IDF baseline, teacher (int8 and fp32), every student (int8)
  bench/fixtures/bench_docs.json  200 random validation documents (the test set is never used here)

Latency does not depend on the training seed, so only the seed-0 model of each configuration is benchmarked.

Run from source/ after export.export_onnx --selected:  python bench/make_manifest.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from common import load_split  # noqa: E402
from export.export_onnx import ONNX_DIR  # noqa: E402

BENCH_DIR = config.ROOT / "bench"
NUM_DOCS = 200


def tfidf_entry() -> dict:
    meta = json.loads((BENCH_DIR / "models" / "tfidf" / "meta.json").read_text())
    num_features = meta["n_word"] + meta["n_char"]
    num_params = num_features * meta["n_classes"] + num_features + meta["n_classes"]   # weights + idf + bias
    return {"label": "B0-tfidf", "type": "tfidf", "url": "/bench/models/tfidf", "layers": 0,
            "params": num_params, "size_mb": round(meta["total_mb"], 1)}


def onnx_entry(run_id: str, config_name: str, variant: str) -> dict:
    """One exported model. variant is "int8" or "fp32"."""
    meta = json.loads((ONNX_DIR / run_id / "meta.json").read_text())
    path = ONNX_DIR / run_id / f"model_{variant}.onnx"
    return {"label": f"{config_name}-{variant}", "type": "onnx", "run_id": run_id, "variant": variant,
            "url": "/" + str(path.relative_to(config.ROOT)), "layers": meta["layers"],
            "params": meta["params"], "size_mb": round(path.stat().st_size / 2**20, 1)}


def main() -> None:
    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)
    seed0 = runs[(runs.selected == "1") & (runs.seed == "0") & runs.config.str.fullmatch(r"T|[GDX]\d")]

    models = [tfidf_entry()]
    for run in seed0.sort_values("config").itertuples():
        if not (ONNX_DIR / run.run_id / "meta.json").exists():
            print(f"  skipping {run.config}: {run.run_id} is not exported")
            continue
        variants = ["int8", "fp32"] if run.config == "T" else ["int8"]
        models += [onnx_entry(run.run_id, run.config, v) for v in variants]

    manifest = {"max_len": config.MAX_LEN, "tokenizer": "/bench/models/sloberta-tokenizer",
                "docs": "/bench/fixtures/bench_docs.json", "models": models}
    (BENCH_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    docs = load_split("val").sample(NUM_DOCS, random_state=0).text.tolist()
    (BENCH_DIR / "fixtures").mkdir(exist_ok=True)
    (BENCH_DIR / "fixtures" / "bench_docs.json").write_text(json.dumps(docs, ensure_ascii=False))

    for m in models:
        print(f"  {m['label']:<12} {m['size_mb']:>7.1f} MB  {m['params'] / 1e6:6.1f}M params")
    print(f"manifest: {len(models)} models, {NUM_DOCS} validation docs")


if __name__ == "__main__":
    main()
