"""Build the unlabeled transfer set from AutoSentiNews, without any SentiNews articles.

AutoSentiNews already contains the SentiNews articles, in a slightly different form:
the title is added to the text, and Dnevnik uses different URLs. So a row counts as
a SentiNews article if ANY of these "keys" match:
  1. url  : the article URL (website + article id)
  2. full : the full normalized text
  3. head : the first HEAD_CHARS characters of the normalized body
  4. tail : the last HEAD_CHARS characters of the normalized body
Heads and tails that appear in more than BOILERPLATE_MAX rows are ignored, because they
are shared boilerplate (like a recurring footer), not the same article.

Every matching article is removed, whether it is in train, val or test. Removing val/test
articles prevents leakage. Removing train articles avoids counting them twice, since the
X runs already use them as labeled data. AutoSentiNews's own labels are never used.
Duplicate texts and texts shorter than config.MIN_TRANSFER_CHARS are dropped too.

Output: data/processed/transfer.parquet and data/processed/leakage_report.json
Run from source/:  python -m data.prepare_transfer
"""
import json
from collections import Counter, defaultdict

import pandas as pd

import config
from common import load_autosentinews_raw, md5, normalize_text, url_key

HEAD_CHARS = 300       # length of the head/tail keys (only for bodies at least this long)
BOILERPLATE_MAX = 3    # a head/tail shared by more rows than this is boilerplate


def strip_title(title: str, text: str) -> str:
    """The article body: the text without the title at its start."""
    title, text = title.strip(), text.strip()
    if title and text.startswith(title):
        return text[len(title):].strip()
    return text


def article_keys(url: str, title: str, body: str) -> set[tuple[str, str]]:
    """The keys that identify an article, as (key type, value) pairs."""
    keys = {("url", url_key(url)), ("full", md5(normalize_text(f"{title} {body}")))}
    body = normalize_text(body)
    if len(body) >= HEAD_CHARS:
        keys.add(("head", md5(body[:HEAD_CHARS])))
        keys.add(("tail", md5(body[-HEAD_CHARS:])))
    return keys


def boilerplate_keys(keys_per_row: list[set]) -> set:
    """Head/tail keys shared by more than BOILERPLATE_MAX rows."""
    counts = Counter(key for keys in keys_per_row for key in keys if key[0] in ("head", "tail"))
    return {key for key, count in counts.items() if count > BOILERPLATE_MAX}


def main() -> None:
    sentinews = pd.read_parquet(config.SENTINEWS_PROC)
    split_of = dict(zip(sentinews.nid, sentinews.split))

    # Index every SentiNews article by its keys: key -> set of SentiNews ids (nid)
    sentinews_ids_by_key = defaultdict(set)
    for doc in sentinews.itertuples():
        for key in article_keys(doc.url, doc.title, strip_title(doc.title, doc.text)):
            sentinews_ids_by_key[key].add(doc.nid)

    # Compute the keys of every AutoSentiNews row, without boilerplate keys
    auto = load_autosentinews_raw().reset_index(drop=True)
    auto["tid"] = auto.index
    print(f"AutoSentiNews rows: {len(auto)}")
    auto_keys = [article_keys(row.url, row.title, strip_title(row.title, row.content)) for row in auto.itertuples()]
    boilerplate = boilerplate_keys(auto_keys)
    auto_keys = [keys - boilerplate for keys in auto_keys]
    print(f"Ignoring {len(boilerplate)} boilerplate head/tail keys (>{BOILERPLATE_MAX} rows each)")

    # Match every AutoSentiNews row against SentiNews
    matches_per_row = []
    matches_by_key_type = Counter()
    for keys in auto_keys:
        matched_ids = set()
        for key in keys:
            if key in sentinews_ids_by_key:
                matched_ids |= sentinews_ids_by_key[key]
                matches_by_key_type[key[0]] += 1
        matches_per_row.append(matched_ids)
    auto["is_sentinews"] = [bool(ids) for ids in matches_per_row]

    found_ids = set().union(*matches_per_row)
    found_by_split = Counter(split_of[nid] for nid in found_ids)
    matching_rows_by_split = Counter(split for ids in matches_per_row for split in {split_of[nid] for nid in ids})

    # Build the transfer set: no SentiNews articles, no short texts, no duplicates
    transfer = auto[~auto.is_sentinews].copy()
    rows_after_leak_filter = len(transfer)
    transfer["text"] = transfer.content.str.strip()
    transfer = transfer[transfer.text.str.len() >= config.MIN_TRANSFER_CHARS]
    rows_after_length_filter = len(transfer)
    transfer["text_hash"] = transfer.text.map(lambda text: md5(normalize_text(text)))
    transfer = transfer.drop_duplicates("text_hash")

    transfer = transfer.rename(columns={"nid": "auto_nid"})[["tid", "auto_nid", "main_url", "date", "text"]]
    transfer.to_parquet(config.TRANSFER_PROC, index=False)

    report = {
        "autosentinews_rows": len(auto),
        "rows_matching_any_sentinews_doc": int(auto.is_sentinews.sum()),
        "rows_matching_by_split": dict(matching_rows_by_split),
        "match_counts_by_key_type": dict(matches_by_key_type),
        "sentinews_docs_found_in_auto": {split: found_by_split[split] for split in ["train", "val", "test"]},
        "sentinews_docs_total": sentinews.split.value_counts().to_dict(),
        "removed_sentinews_rows": len(auto) - rows_after_leak_filter,
        "removed_short_rows": rows_after_leak_filter - rows_after_length_filter,
        "removed_duplicate_rows": rows_after_length_filter - len(transfer),
        "transfer_rows_final": len(transfer),
        "transfer_rows_by_portal": transfer.main_url.value_counts().to_dict(),
        "head_tail_chars": HEAD_CHARS,
        "boilerplate_keys_ignored": len(boilerplate),
        "min_chars": config.MIN_TRANSFER_CHARS,
    }
    config.LEAKAGE_REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # Final check: no kept transfer document shares any key with a val or test article
    heldout = sentinews[sentinews.split.isin(["val", "test"])]
    heldout_keys = set()
    for doc in heldout.itertuples():
        heldout_keys |= article_keys(doc.url, doc.title, strip_title(doc.title, doc.text))
    leaks = sum(1 for tid in transfer.tid if auto_keys[tid] & heldout_keys)
    assert leaks == 0, f"{leaks} transfer documents share a key with val/test"
    print("Leakage check passed: 0 transfer docs share a key with val/test.")


if __name__ == "__main__":
    main()
