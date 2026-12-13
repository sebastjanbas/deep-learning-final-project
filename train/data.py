"""Tokenize once, cache to disk, reuse everywhere (teacher, scoring, every student run).

Stored columns: input_ids (truncated to MAX_LEN, unpadded) plus an id column (nid / tid) and `labels`
for SentiNews. The attention mask is rebuilt in the collate function.
Row order: SentiNews splits are sorted by nid (= common.load_split order, = prediction order);
the transfer set keeps transfer.parquet order (tid ascending).
"""
import pandas as pd
import torch
from datasets import Dataset, Features, Sequence, Value, load_from_disk

import config
from common import load_split


def _tokenize(tok, texts):
    return tok(texts, truncation=True, max_length=config.MAX_LEN)["input_ids"]


def labeled(split: str, tok) -> Dataset:
    path = config.TOKENIZED_DIR / f"sentinews_{split}"
    if path.exists():
        return load_from_disk(str(path))
    df = load_split(split)
    ds = Dataset.from_dict({"nid": df.nid.tolist(), "labels": df.label_id.tolist(), "text": df.text.tolist()})
    ds = ds.map(lambda b: {"input_ids": _tokenize(tok, b["text"])}, batched=True, batch_size=512,
                remove_columns=["text"], desc=f"tokenize {split}")
    ds = ds.cast_column("input_ids", Sequence(Value("int32")))
    ds.save_to_disk(str(path))
    return load_from_disk(str(path))


def transfer(tok, limit: int = 0) -> Dataset:
    """Tokenized transfer set. limit > 0: first `limit` docs only, not cached (smoke tests).

    Single process on purpose: datasets' num_proc>1 crashed on Colab (Python 3.13, BufferError in workers).
    The fast tokenizer already parallelizes inside each batch (Rust threads), so this is still ~1k docs/s.
    Output features are declared up front (int32 ids), so the 243k rows are written once, no extra cast pass.
    """
    path = config.TOKENIZED_DIR / "transfer"
    if path.exists() and not limit:
        return load_from_disk(str(path))
    df = pd.read_parquet(config.TRANSFER_PROC, columns=["tid", "text"])
    if limit:
        df = df.head(limit)
    ds = Dataset.from_pandas(df, preserve_index=False)
    feats = Features({"tid": Value("int64"), "input_ids": Sequence(Value("int32"))})
    ds = ds.map(lambda b: {"input_ids": _tokenize(tok, b["text"])}, batched=True, batch_size=2000,
                remove_columns=["text"], features=feats, desc="tokenize transfer")
    if limit:
        return ds
    ds.save_to_disk(str(path))
    return load_from_disk(str(path))


class Collate:
    """Pad input_ids, build attention_mask, tensorize every other column (labels, teacher logits, ...).

    A top-level class (not a closure) so DataLoader workers can pickle it under spawn (macOS).
    """

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, rows: list[dict]) -> dict:
        max_len = max(len(row["input_ids"]) for row in rows)
        input_ids = torch.full((len(rows), max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long)
        for i, row in enumerate(rows):
            length = len(row["input_ids"])
            input_ids[i, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
            attention_mask[i, :length] = 1   # 1 = real token, 0 = padding
        batch = {"input_ids": input_ids, "attention_mask": attention_mask}
        for column in rows[0]:
            if column != "input_ids":
                batch[column] = torch.tensor([row[column] for row in rows])
        return batch


def make_collate(pad_id: int) -> Collate:
    return Collate(pad_id)
