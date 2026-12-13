"""Load SentiNews, build model text, create the fixed stratified 70/15/15 split.

Outputs:
  data/processed/sentinews.parquet  - nid, main_url, url, title, text, label, label_id, avg/sd sentiment, split
  data/processed/splits.csv         - nid, split   (the frozen split; refuses to overwrite)

Run from source/:  python -m data.prepare_sentinews [--force]
"""
import argparse
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from common import load_sentinews_raw, sentinews_model_text


def main(force: bool = False) -> None:
    df = load_sentinews_raw()   # one row per article
    assert len(df) == 10427, len(df)
    df["nid"] = df.nid.astype(int)
    df["text"] = [sentinews_model_text(t, c) for t, c in zip(df.title, df.content)]
    df["label"] = df.sentiment.str.strip()
    assert set(df.label) == set(config.LABELS), set(df.label)
    df["label_id"] = df.label.map(config.LABEL2ID)
    df["avg_sentiment"] = df.avg_sentiment.astype(float)
    df["sd_sentiment"] = df.sd_sentiment.astype(float)

    if config.SPLITS_CSV.exists() and not force:
        print(f"Reusing frozen split {config.SPLITS_CSV}")
        splits = pd.read_csv(config.SPLITS_CSV)
    else:
        if config.SPLITS_CSV.exists():
            print("WARNING: --force given, regenerating the split. All runs trained on the old split are invalid.",
                  file=sys.stderr)
        _, val_frac, test_frac = config.SPLIT_FRACS
        train_ids, rest_ids = train_test_split(
            df.nid, test_size=val_frac + test_frac, stratify=df.label, random_state=config.SPLIT_SEED)
        rest = df.set_index("nid").loc[rest_ids]
        val_ids, test_ids = train_test_split(
            rest.index, test_size=test_frac / (val_frac + test_frac), stratify=rest.label,
            random_state=config.SPLIT_SEED)
        splits = pd.concat([
            pd.DataFrame({"nid": train_ids, "split": "train"}),
            pd.DataFrame({"nid": val_ids, "split": "val"}),
            pd.DataFrame({"nid": test_ids, "split": "test"}),
        ]).sort_values("nid")
        config.PROC_DIR.mkdir(parents=True, exist_ok=True)
        splits.to_csv(config.SPLITS_CSV, index=False)

    df = df.merge(splits, on="nid", validate="1:1")
    cols = ["nid", "main_url", "url", "title", "text", "label", "label_id",
            "avg_sentiment", "sd_sentiment", "split"]
    df[cols].sort_values("nid").to_parquet(config.SENTINEWS_PROC, index=False)

    print(pd.crosstab(df.split, df.label, margins=True))
    print(pd.crosstab(df.split, df.label, normalize="index").round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate the split (invalidates every model trained on the old split)")
    main(ap.parse_args().force)
