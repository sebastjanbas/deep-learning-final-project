"""Shared helpers: raw-data loading, text normalization, run bookkeeping."""
import csv
import hashlib
import re
from datetime import datetime

import numpy as np
import pandas as pd

import config

# Both corpora are tab-separated text files without quoting. Read every column as a string.
TSV_OPTIONS = dict(sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False, encoding="utf-8")


# ---------------------------------------------------------------- loading
def load_sentinews_raw() -> pd.DataFrame:
    return pd.read_csv(config.SENTINEWS_RAW, **TSV_OPTIONS)


def load_autosentinews_raw() -> pd.DataFrame:
    parts = [pd.read_csv(path, **TSV_OPTIONS) for path in config.AUTOSENTINEWS_RAW]
    return pd.concat(parts, ignore_index=True)


def sentinews_model_text(title: str, content: str) -> str:
    """Model input for SentiNews docs: title + body.

    AutoSentiNews `content` already begins with the title (~99%), so this puts labeled
    and transfer documents in the same input format.
    """
    title, content = title.strip(), content.strip()
    return f"{title} {content}" if title else content


# ---------------------------------------------------------------- text matching helpers
NON_WORD_CHARS = re.compile(r"[^\w]+")


def normalize_text(text: str) -> str:
    """Lowercase and keep only words, separated by single spaces.

    Two copies of the same article then compare equal even if punctuation or spacing differs.
    """
    return " ".join(NON_WORD_CHARS.sub(" ", text.lower()).split())


def md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


ZURNAL_ARTICLE_ID = re.compile(r"clanek-(\d+)$")


def url_key(url: str) -> str:
    """Canonical URL key: (domain, article id) when the URL carries an id, else the normalized URL.

    Needed because Dnevnik URLs differ between the corpora
    ('/posel/novice/266125' vs '/266125/posel/novice/266125').
    Article id = first path segment that is all digits (>= 5 digits, so years like 2010 are not ids),
    or zurnal24's '...-clanek-<id>' suffix. 24ur URLs carry no id and use the full path.
    """
    address = re.sub(r"^https?://", "", url.strip().lower()).rstrip("/")
    domain, _, path = address.partition("/")
    domain = domain.removeprefix("www.")
    for segment in path.split("/"):
        if segment.isdigit() and len(segment) >= 5:
            return f"{domain}#{segment}"
    zurnal_id = ZURNAL_ARTICLE_ID.search(path)
    if zurnal_id:
        return f"{domain}#{zurnal_id.group(1)}"
    return f"{domain}/{path}"


# ---------------------------------------------------------------- run bookkeeping
RUN_COLUMNS = ["run_id", "config", "model", "depth", "mode", "lr", "seed", "val_macro_f1",
               "selected", "notes", "timestamp"]


def append_run(row: dict) -> None:
    """Append one row to results/runs.csv, replacing a previous row with the same run_id."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    row = {c: row.get(c, "") for c in RUN_COLUMNS}
    row["timestamp"] = row["timestamp"] or datetime.now().isoformat(timespec="seconds")
    if config.RUNS_CSV.exists():
        runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)
        runs = runs[runs.run_id != row["run_id"]]
        runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    else:
        runs = pd.DataFrame([row], columns=RUN_COLUMNS)
    runs.to_csv(config.RUNS_CSV, index=False)


def save_preds(run_id: str, split: str, probs: np.ndarray) -> None:
    """Save class probabilities (n_docs x 3), rows ordered by nid within the split."""
    config.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.PREDS_DIR / f"{run_id}_{split}.npy", probs.astype(np.float32))


def load_split(split: str) -> pd.DataFrame:
    """SentiNews docs of one split, in the canonical order (sorted by nid). Predictions follow this order."""
    docs = pd.read_parquet(config.SENTINEWS_PROC)
    return docs[docs.split == split].sort_values("nid").reset_index(drop=True)
