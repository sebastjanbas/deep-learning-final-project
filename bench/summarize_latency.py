"""Combine the saved browser benchmark runs (bench/results/raw/*.json) into results/latency.csv.

One row per model and thread count, with size, parameters, load time, and the median and 90th
percentile of tokenize / model / end-to-end time per document (ms). If the same model was
benchmarked more than once with the same thread count, the latest run is kept.
Runs labelled "smoke..." are test runs and are ignored.

Run from source/:  python bench/summarize_latency.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

RAW_DIR = config.ROOT / "bench" / "results" / "raw"


def rows_from_run(path: Path) -> list[dict]:
    run = json.loads(path.read_text())
    env = run["env"]
    rows = []
    for r in run["results"]:
        tokenize = r["tokenize"] or {"median": 0.0}   # the TF-IDF baseline has no separate tokenizer
        rows.append({
            "label": r["label"], "type": r["type"], "run_id": r.get("run_id", ""), "variant": r.get("variant", ""),
            "layers": r["layers"], "params_m": r["params"] / 1e6, "size_mb": r["size_mb"],
            "threads": env["threads"], "docs": r["e2e"]["n"], "load_ms": r["load_ms"],
            "tokenize_ms_median": tokenize["median"],
            "model_ms_median": r["model"]["median"], "model_ms_p90": r["model"]["p90"],
            "e2e_ms_median": r["e2e"]["median"], "e2e_ms_p90": r["e2e"]["p90"],
            "browser": env["userAgent"], "isolated": env["crossOriginIsolated"],
            "started": env["started"], "source_file": path.name,
        })
    return rows


def main() -> None:
    rows = []
    for path in sorted(RAW_DIR.glob("*.json")):
        if json.loads(path.read_text()).get("label", "").startswith("smoke"):
            continue
        rows += rows_from_run(path)
    if not rows:
        raise SystemExit(f"No benchmark results in {RAW_DIR}")

    table = (pd.DataFrame(rows)
             .sort_values("started")
             .drop_duplicates(["label", "threads"], keep="last")   # latest run wins
             .sort_values(["threads", "e2e_ms_median"]))
    out_path = config.RESULTS_DIR / "latency.csv"
    table.to_csv(out_path, index=False)

    shown = ["label", "threads", "size_mb", "params_m", "tokenize_ms_median", "model_ms_median",
             "e2e_ms_median", "e2e_ms_p90"]
    print(table[shown].round(2).to_string(index=False))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
