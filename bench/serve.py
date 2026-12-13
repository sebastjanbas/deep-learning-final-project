"""Local web server for the browser benchmark.

Serves the source/ folder, so the page can load both bench/ files and the ONNX models in artifacts/.
Every response gets the COOP/COEP headers that make the page "cross-origin isolated", which the
browser requires before it allows multi-threaded WebAssembly.

The page POSTs its results to /save_results, which saves them to bench/results/raw/<timestamp>_<label>.json.

Run from source/:  .venv/bin/python bench/serve.py [port]   ->   open http://localhost:8000/bench/
"""
import json
import mimetypes
import re
import sys
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = SOURCE_DIR / "bench" / "results" / "raw"

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")


class BenchmarkHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SOURCE_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")   # always measure fresh downloads
        super().end_headers()

    def do_POST(self):
        if self.path != "/save_results":
            self.send_error(404)
            return
        results = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        label = re.sub(r"[^A-Za-z0-9_-]", "", results.get("label", "")) or "run"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{label}.json"
        path.write_text(json.dumps(results, indent=2))
        saved = str(path.relative_to(SOURCE_DIR))
        print(f"saved {saved}", flush=True)

        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"saved": saved}).encode())

    def log_message(self, format, *args):
        """Only log failed requests (4xx/5xx), not every file download."""
        status = str(args[1]) if len(args) > 1 else ""
        if status.startswith(("4", "5")):
            super().log_message(format, *args)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Serving {SOURCE_DIR} at http://localhost:{port}/bench/  (Ctrl+C to stop)")
    ThreadingHTTPServer(("localhost", port), BenchmarkHandler).serve_forever()
