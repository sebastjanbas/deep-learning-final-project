"""Train a truncated-SloBERTa student (configs G, D, X).

  --mode gold         G{d}: cross-entropy on gold labels, SentiNews train only
  --mode kd           D{d}: alpha*CE(gold) + (1-alpha)*T^2*KL(teacher || student), SentiNews train only
  --mode kd_transfer  X{d}: one pass over [SentiNews train x STUDENT_EPOCHS (D loss)] + [transfer docs (T^2*KL only)]
     --trial          LR-trial variant (config X{d}trial): fixed random 64k subset of the transfer set

Teacher logits come from train.score_teacher (artifacts/logits/). With --smoke, random fake
teacher logits are used if the real ones don't exist yet, so the pipeline can be tested before the teacher is trained.

Run from source/:
  python -m train.train_student --depth 4 --mode kd --lr 5e-5 --seed 0
  python -m train.train_student --depth 2 --mode kd_transfer --lr 5e-5 --seed 0 --trial
  python -m train.train_student --depth 4 --mode kd_transfer --smoke
"""
import argparse
import math
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from common import append_run, save_preds
from train import data
from train.loop import get_device, macro_f1, predict_logits, set_seed, softmax, train
from train.make_student import build_student, count_params

MODE_PREFIX = {"gold": "G", "kd": "D", "kd_transfer": "X"}


# ---------------------------------------------------------------- losses
def ce_loss(logits, batch):
    """G runs: cross-entropy on the gold labels."""
    return F.cross_entropy(logits, batch["labels"])


def kd_loss(logits, batch, alpha: float = config.KD_ALPHA, temperature: float = config.KD_TEMPERATURE):
    """D and X runs, averaged over the batch:
      labeled example  : alpha * CE(gold) + (1 - alpha) * T^2 * KL(teacher || student)
      transfer example : T^2 * KL(teacher || student)   (no gold label)
    """
    T = temperature
    teacher_logits = batch["t_logits"].float()
    kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.log_softmax(teacher_logits / T, dim=-1),
                  reduction="none", log_target=True).sum(-1) * T * T
    # transfer rows have label -100; clamp it to a valid class (their CE is multiplied by 0 below)
    ce = F.cross_entropy(logits, batch["labels"].clamp(min=0), reduction="none")
    is_labeled = batch["is_lab"].float()
    per_example = is_labeled * (alpha * ce + (1 - alpha) * kl) + (1 - is_labeled) * kl
    return per_example.mean()


# ---------------------------------------------------------------- data
def teacher_logits(name: str, n: int, smoke: bool) -> np.ndarray:
    path = config.LOGITS_DIR / name
    if path.exists():
        return np.load(path).astype(np.float32)
    if smoke:
        print(f"  (smoke) {name} missing -> using random fake teacher logits")
        return np.random.default_rng(0).normal(size=(n, len(config.LABELS))).astype(np.float32)
    raise FileNotFoundError(f"{path} missing - run train.score_teacher first")


def build_train_set(mode: str, tok, smoke: bool, trial: bool):
    """Training rows for one mode: input_ids, labels, and for D/X also teacher logits and an is_lab flag."""
    labeled = data.labeled("train", tok)
    if smoke:
        labeled = labeled.select(range(64))
    if mode == "gold":
        return labeled.select_columns(["input_ids", "labels"])

    labeled_logits = teacher_logits("teacher_train.npy", len(data.labeled("train", tok)), smoke)[: len(labeled)]
    labeled = (labeled.add_column("t_logits", labeled_logits.tolist())
                      .add_column("is_lab", [1] * len(labeled))
                      .select_columns(["input_ids", "labels", "t_logits", "is_lab"]))
    if mode == "kd":
        return labeled

    transfer = data.transfer(tok, limit=64 if smoke else 0)
    # in smoke mode `transfer` is only the first 64 docs, so take the matching first rows of the logits
    transfer_logits = teacher_logits("transfer_logits.npy", len(transfer), smoke)[: len(transfer)]
    if not smoke:
        tids = np.load(config.LOGITS_DIR / "transfer_tids.npy")
        assert len(tids) == len(transfer) and (tids == np.array(transfer["tid"])).all(), "transfer logits misaligned"
    if trial and not smoke:
        keep = np.sort(np.random.default_rng(0).permutation(len(transfer))[: config.TRANSFER_TRIAL_DOCS])
        transfer, transfer_logits = transfer.select(keep), transfer_logits[keep]
    transfer = (transfer.add_column("t_logits", transfer_logits.tolist())
                        .add_column("labels", [-100] * len(transfer))   # no gold label
                        .add_column("is_lab", [0] * len(transfer))
                        .select_columns(["input_ids", "labels", "t_logits", "is_lab"])
                        .cast(labeled.features))
    # Repeat the labeled split STUDENT_EPOCHS times inside the single X pass, so X sees every labeled doc
    # as often as D does (8x). X and D then differ only by the added transfer docs.
    return concatenate_datasets([labeled] * config.STUDENT_EPOCHS + [transfer])


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, choices=sorted(config.STUDENT_LAYERS), required=True)
    ap.add_argument("--mode", choices=list(MODE_PREFIX), required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="default: STUDENT_EPOCHS (G/D) or TRANSFER_EPOCHS (X)")
    ap.add_argument("--trial", action="store_true", help="X LR trial on the fixed 64k transfer subset")
    ap.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.trial and args.mode != "kd_transfer":
        ap.error("--trial only applies to --mode kd_transfer")

    cfg = f"{MODE_PREFIX[args.mode]}{args.depth}" + ("trial" if args.trial else "")
    run_id = f"smoke_{cfg}" if args.smoke else f"{cfg}_lr{args.lr:g}_s{args.seed}"
    epochs = args.epochs or (config.TRANSFER_EPOCHS if args.mode == "kd_transfer" else config.STUDENT_EPOCHS)
    if args.smoke:
        epochs = 1
    out_dir = config.CKPT_DIR / run_id
    if args.smoke and out_dir.exists():
        shutil.rmtree(out_dir)
    print(f"== {run_id}  device={get_device()}")

    tok = AutoTokenizer.from_pretrained(config.TEACHER_NAME)
    train_ds = build_train_set(args.mode, tok, args.smoke, args.trial)
    va, te = data.labeled("val", tok), data.labeled("test", tok)
    if args.smoke:
        va, te = va.select(range(64)), te.select(range(64))
    print(f"  train rows: {len(train_ds):,}  epochs: {epochs}")
    collate = data.make_collate(tok.pad_token_id)

    eval_every = None
    if args.mode == "kd_transfer":
        eff_batch = args.batch_size * args.grad_accum
        eval_every = max(1, math.ceil(config.TRANSFER_EVAL_EVERY_DOCS / eff_batch))
        if args.smoke:
            eval_every = 4

    model = build_student(args.depth, args.seed)
    params = count_params(model)
    loss_fn = ce_loss if args.mode == "gold" else kd_loss
    set_seed(args.seed)
    best = train(model, train_ds, va, loss_fn, collate, lr=args.lr, epochs=epochs, seed=args.seed,
                 out_dir=out_dir, batch_size=args.batch_size, grad_accum=args.grad_accum,
                 eval_every=eval_every, log_every=10 if args.smoke else 100)

    model = AutoModelForSequenceClassification.from_pretrained(out_dir / "best").to(get_device())
    val_logits = predict_logits(model, va, collate)
    f1 = macro_f1(va["labels"], val_logits)
    assert abs(f1 - best) < 1e-3, (f1, best)
    if args.smoke:
        print(f"Smoke test OK ({cfg}: val F1 {f1:.4f} on 64 docs; not recorded).")
        return
    save_preds(run_id, "val", softmax(val_logits))
    save_preds(run_id, "test", softmax(predict_logits(model, te, collate)))   # not scored until the final evaluation
    append_run({"run_id": run_id, "config": cfg, "model": f"sloberta-{args.depth}L", "depth": args.depth,
                "mode": args.mode, "lr": f"{args.lr:g}", "seed": args.seed, "val_macro_f1": f"{f1:.4f}",
                "notes": f"epochs={epochs} bs={args.batch_size}x{args.grad_accum} rows={len(train_ds)} "
                         f"params={params['total']}"})
    print(f"Recorded {run_id}: val macro-F1 {f1:.4f}")


if __name__ == "__main__":
    main()
