"""Save the SloBERTa tokenizer for transformers.js and a Python-tokenized fixture to verify it against.

  bench/models/sloberta-tokenizer/   tokenizer files loaded by the browser page (transformers.js)
  bench/fixtures/tok_check.json      {texts, ids}: 300 val docs tokenized by Python (truncation to 512)

Then `node bench/verify_tokenizer.mjs` must report 300/300 exact matches.
Run from source/:  python bench/prepare_tokenizer.py [--force]
"""
import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from common import load_split  # noqa: E402

BENCH = Path(__file__).resolve().parent
N_DOCS = 300


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(config.TEACHER_NAME)
    out = BENCH / "models" / "sloberta-tokenizer"
    if args.force or not (out / "tokenizer.json").exists():
        tok.save_pretrained(out)
        print(f"tokenizer -> {out}")
    fx = BENCH / "fixtures" / "tok_check.json"
    if args.force or not fx.exists():
        texts = load_split("val").sample(N_DOCS, random_state=1).text.tolist()
        ids = [tok(t, truncation=True, max_length=config.MAX_LEN)["input_ids"] for t in texts]
        fx.parent.mkdir(exist_ok=True)
        fx.write_text(json.dumps({"texts": texts, "ids": ids}, ensure_ascii=False))
        print(f"fixture -> {fx}")


if __name__ == "__main__":
    main()
