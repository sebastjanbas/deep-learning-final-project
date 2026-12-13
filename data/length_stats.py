"""Token-length distribution with the SloBERTa tokenizer (how much does MAX_LEN truncate?).

Output: results/data_stats.json
Run from source/:  python -m data.length_stats
"""
import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import config


def stats(lengths: np.ndarray) -> dict:
    return {
        "n": int(len(lengths)),
        "mean": float(lengths.mean()),
        "median": float(np.median(lengths)),
        "p90": float(np.percentile(lengths, 90)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        f"frac_over_{config.MAX_LEN}": float((lengths > config.MAX_LEN).mean()),
    }


def main() -> None:
    tok = AutoTokenizer.from_pretrained(config.TEACHER_NAME)
    print(type(tok).__name__, "vocab", tok.vocab_size)
    sn = pd.read_parquet(config.SENTINEWS_PROC)
    tr = pd.read_parquet(config.TRANSFER_PROC).sample(10000, random_state=0)
    out = {"tokenizer": type(tok).__name__, "max_len": config.MAX_LEN}
    for name, texts in [("sentinews", sn.text), ("transfer_sample10k", tr.text)]:
        lens = np.array([len(x) for x in tok(texts.tolist(), add_special_tokens=True)["input_ids"]])
        out[name] = stats(lens)
        if name == "sentinews":
            out["sentinews_by_label"] = {l: stats(lens[(sn.label == l).values]) for l in config.LABELS}
    out["sentinews_label_counts"] = sn.groupby(["split", "label"]).size().unstack().to_dict(orient="index")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "data_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
