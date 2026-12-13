"""T: fine-tune full 12-layer SloBERTa on the SentiNews train split (gold labels, cross-entropy).

Run from source/:
  python -m train.train_teacher --lr 2e-5 --seed 0
  python -m train.train_teacher --smoke            # 64 train / 64 val docs, 1 epoch, nothing recorded
Outputs: artifacts/checkpoints/<run_id>/best/, results/preds/<run_id>_{val,test}.npy, a row in runs.csv
"""
import argparse
import shutil

import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from common import append_run, save_preds
from train import data
from train.loop import get_device, macro_f1, predict_logits, set_seed, softmax, train


def load_model():
    return AutoModelForSequenceClassification.from_pretrained(
        config.TEACHER_NAME, num_labels=len(config.LABELS),
        id2label=dict(enumerate(config.LABELS)), label2id=config.LABEL2ID)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=config.TEACHER_EPOCHS)
    # effective batch = config.TRAIN_BATCH (16); 8 x 2 keeps a 512-token RoBERTa-base within T4 memory
    ap.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH // 2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    run_id = "smoke_T" if args.smoke else f"T_lr{args.lr:g}_s{args.seed}"
    out_dir = config.CKPT_DIR / run_id
    if args.smoke and out_dir.exists():
        shutil.rmtree(out_dir)
    print(f"== {run_id}  device={get_device()}")

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(config.TEACHER_NAME)
    tr, va, te = data.labeled("train", tok), data.labeled("val", tok), data.labeled("test", tok)
    if args.smoke:
        tr, va, te = tr.select(range(64)), va.select(range(64)), te.select(range(64))
        args.epochs = 1
    collate = data.make_collate(tok.pad_token_id)

    model = load_model()
    best = train(model, tr, va, lambda logits, b: F.cross_entropy(logits, b["labels"]), collate,
                 lr=args.lr, epochs=args.epochs, seed=args.seed, out_dir=out_dir,
                 batch_size=args.batch_size, grad_accum=args.grad_accum, log_every=10 if args.smoke else 50)

    model = AutoModelForSequenceClassification.from_pretrained(out_dir / "best").to(get_device())
    val_logits = predict_logits(model, va, collate)
    f1 = macro_f1(va["labels"], val_logits)
    assert abs(f1 - best) < 1e-3, (f1, best)
    if args.smoke:
        print(f"Smoke test OK (val F1 {f1:.4f} on 64 docs; not recorded).")
        return
    save_preds(run_id, "val", softmax(val_logits))
    save_preds(run_id, "test", softmax(predict_logits(model, te, collate)))   # not scored until the final evaluation
    append_run({"run_id": run_id, "config": "T", "model": "sloberta-12L", "depth": 12, "mode": "gold",
                "lr": f"{args.lr:g}", "seed": args.seed, "val_macro_f1": f"{f1:.4f}",
                "notes": f"epochs={args.epochs} bs={args.batch_size}x{args.grad_accum}"})
    print(f"Recorded {run_id}: val macro-F1 {f1:.4f}")


if __name__ == "__main__":
    main()
