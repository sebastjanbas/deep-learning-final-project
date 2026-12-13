#!/usr/bin/env bash
# Int8 evaluation and browser benchmark on the laptop.
#
# Before running, download from Google Drive:
#   - the results/ folder (replace the local source/results/ with it)
#   - artifacts/onnx_bundle.zip (made by the export section of notebooks/colab_students.ipynb)
#
# Usage (from source/):  bash bench/run_benchmark.sh path/to/onnx_bundle.zip
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=.venv/bin/python
BUNDLE="${1:?usage: bash bench/run_benchmark.sh path/to/onnx_bundle.zip}"

echo "== 1/5 Unpack the ONNX models"
mkdir -p artifacts/onnx
unzip -oq "$BUNDLE" -d artifacts/onnx

echo "== 2/5 Evaluate every int8 model on val and test (adds <config>-int8 rows to results/runs.csv)"
$PYTHON -m export.eval_onnx --selected

echo "== 3/5 Choose the models and documents to benchmark"
$PYTHON bench/make_manifest.py

echo "== 4/5 Measure browser latency with 1 thread and with 4 threads"
$PYTHON bench/serve.py 8000 > /tmp/bench_server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
until curl -s -o /dev/null http://localhost:8000/bench/; do sleep 0.5; done
node bench/run_bench.mjs --threads 1 --label threads1
node bench/run_bench.mjs --threads 4 --label threads4

echo "== 5/5 Write results/latency.csv"
$PYTHON bench/summarize_latency.py
