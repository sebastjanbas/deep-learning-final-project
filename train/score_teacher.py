"""Score SentiNews splits and the transfer set with THE teacher (results/teacher.json).

Outputs (artifacts/logits/):
  teacher_{train,val,test}.npy      float32 logits, rows in load_split order (sorted by nid)
  transfer/shard_XXX.npy            float16 logits per 20k-doc shard (resumable: finished shards are skipped)
  transfer_logits.npy               float16 (n_transfer, 3), rows aligned with transfer_tids.npy
  transfer_tids.npy
Also writes results/teacher_scoring.json (sanity stats: predicted class mix, confidence).

Run from source/:  python -m train.score_teacher
  smoke test:          python -m train.score_teacher --limit 200 --checkpoint checkpoints/smoke_T/best
"""
import argparse
import json

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from train import data
from train.loop import get_device, macro_f1, predict_logits, softmax

SHARD_SIZE = 20_000   # transfer docs per saved shard, so scoring can resume after a disconnect


def class_mix(logits: np.ndarray) -> dict:
    p = softmax(logits.astype(np.float32))
    counts = np.bincount(p.argmax(1), minlength=len(config.LABELS)) / len(p)
    return {"pred_class_frac": dict(zip(config.LABELS, counts.round(4).tolist())),
            "mean_max_prob": float(p.max(1).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only score the first N transfer docs (smoke test)")
    ap.add_argument("--batch-size", type=int, default=config.EVAL_BATCH)
    ap.add_argument("--checkpoint", help="override teacher.json (smoke tests only)")
    args = ap.parse_args()

    if args.checkpoint:
        info = {"run_id": "override", "checkpoint": args.checkpoint, "val_macro_f1": None}
        ckpt = config.ARTIFACTS_DIR / args.checkpoint
    else:
        info = json.loads(config.TEACHER_JSON.read_text())
        ckpt = config.ARTIFACTS_DIR / info["checkpoint"]
    dev = get_device()
    print(f"Teacher {info['run_id']} from {ckpt}  device={dev}")
    tok = AutoTokenizer.from_pretrained(config.TEACHER_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(dev).eval()
    collate = data.make_collate(tok.pad_token_id)
    config.LOGITS_DIR.mkdir(parents=True, exist_ok=True)
    report = {"teacher": info}

    for split in ["train", "val", "test"]:
        ds = data.labeled(split, tok)
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        out = config.LOGITS_DIR / f"teacher_{split}.npy"
        if out.exists() and not args.limit:
            logits = np.load(out)          # already scored (e.g. a previous run crashed later)
        else:
            logits = predict_logits(model, ds, collate, args.batch_size, dev)
            if not args.limit:
                np.save(out, logits)
        report[split] = class_mix(logits)
        if split != "test":     # the test set is only scored in the final evaluation
            report[split]["macro_f1"] = macro_f1(np.array(ds["labels"]), logits)
        print(f"{split}: {report[split]}")
    if not args.limit and info["val_macro_f1"] is not None:
        assert abs(report["val"]["macro_f1"] - info["val_macro_f1"]) < 2e-3, "val F1 differs from training run"

    tds = data.transfer(tok, limit=args.limit)
    shard_dir = config.LOGITS_DIR / ("transfer_smoke" if args.limit else "transfer")
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(tds) + SHARD_SIZE - 1) // SHARD_SIZE
    for s in range(n_shards):
        path = shard_dir / f"shard_{s:03d}.npy"
        if path.exists():
            continue
        part = tds.select(range(s * SHARD_SIZE, min((s + 1) * SHARD_SIZE, len(tds))))
        print(f"transfer shard {s + 1}/{n_shards} ({len(part):,} docs)", flush=True)
        shard_logits = predict_logits(model, part, collate, args.batch_size, dev, progress_every=50)
        np.save(path, shard_logits.astype(np.float16))

    logits = np.concatenate([np.load(shard_dir / f"shard_{s:03d}.npy") for s in range(n_shards)])
    tids = np.array(tds["tid"])
    assert len(logits) == len(tids)
    report["transfer"] = class_mix(logits) | {"n": int(len(tids))}
    print(f"transfer: {report['transfer']}")
    if args.limit:
        print("Smoke test OK (nothing final written).")
        return
    np.save(config.LOGITS_DIR / "transfer_logits.npy", logits)
    np.save(config.LOGITS_DIR / "transfer_tids.npy", tids)
    (config.RESULTS_DIR / "teacher_scoring.json").write_text(json.dumps(report, indent=2))
    print("Wrote teacher logits for train/val/test and the transfer set.")


if __name__ == "__main__":
    main()
