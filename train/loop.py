"""The training loop shared by the teacher and all students.

- AdamW with linear warm-up and decay, gradient clipping, and fp16 mixed precision on CUDA.
- Resumable: the shuffling order of each epoch comes from a fixed seed, and the full training
  state is saved to <out_dir>/resume.pt at every evaluation, so a run can continue mid-epoch
  after a Colab disconnect.
- Evaluates val macro-F1 at the end of every epoch (and every `eval_every` optimizer steps if set),
  and keeps the best model in <out_dir>/best/.
"""
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

import config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(batch: dict, device) -> dict:
    return {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}


def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - logits.max(1, keepdims=True))
    return exps / exps.sum(1, keepdims=True)


def macro_f1(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(1), average="macro"))


@torch.no_grad()
def predict_logits(model, dataset, collate, batch_size: int = config.EVAL_BATCH, device=None,
                   progress_every: int = 0) -> np.ndarray:
    """Logits for every row of the dataset, in dataset order.

    Documents are batched by length (longest first) so batches need little padding, and the
    results are written back to their original positions.
    """
    device = device or get_device()
    model.eval()
    lengths = np.array([len(ids) for ids in dataset["input_ids"]])
    order = np.argsort(-lengths, kind="stable")
    batches = [order[i:i + batch_size].tolist() for i in range(0, len(order), batch_size)]
    loader = DataLoader(dataset.select_columns(["input_ids"]), batch_sampler=batches, collate_fn=collate,
                        num_workers=2)

    all_logits = np.zeros((len(dataset), len(config.LABELS)), dtype=np.float32)
    start = time.time()
    for batch_number, (rows, batch) in enumerate(zip(batches, loader), start=1):
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        all_logits[rows] = logits.float().cpu().numpy()
        if progress_every and batch_number % progress_every == 0:
            done = batch_number * batch_size
            print(f"    predicted {done:,}/{len(dataset):,}  ({done / (time.time() - start):.0f} docs/s)", flush=True)
    return all_logits


def make_optimizer(model, lr: float) -> torch.optim.AdamW:
    """AdamW with weight decay on all weights except biases and LayerNorm weights (the usual BERT setup)."""
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    decay_params = [p for name, p in model.named_parameters() if not any(n in name for n in no_decay)]
    other_params = [p for name, p in model.named_parameters() if any(n in name for n in no_decay)]
    return torch.optim.AdamW([
        {"params": decay_params, "weight_decay": config.WEIGHT_DECAY},
        {"params": other_params, "weight_decay": 0.0},
    ], lr=lr)


def train(model, train_ds, val_ds, loss_fn: Callable, collate, *, lr: float, epochs: int, seed: int,
          out_dir: Path, batch_size: int = config.TRAIN_BATCH, grad_accum: int = 1,
          eval_every: int | None = None, log_every: int = 50) -> float:
    """Train the model and return the best val macro-F1. The best weights are saved in out_dir/best.

    loss_fn(logits, batch) returns the loss. Each training row has input_ids plus whatever loss_fn needs.
    One optimizer step is taken every `grad_accum` batches (so the effective batch is batch_size * grad_accum).
    """
    device = get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best"
    resume_path = out_dir / "resume.pt"
    finished_path = out_dir / "state.json"
    model.to(device)

    num_rows = len(train_ds)
    batches_per_epoch = math.ceil(num_rows / batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum)
    total_steps = steps_per_epoch * epochs

    optimizer = make_optimizer(model, lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.WARMUP_FRAC * total_steps), total_steps)
    use_fp16 = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    # Everything needed to continue an interrupted run
    state = {"epoch": 0, "batch": 0, "step": 0, "best_f1": -1.0, "history": []}

    if resume_path.exists():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = checkpoint["state"]
        print(f"Resumed from epoch {state['epoch']} batch {state['batch']} (step {state['step']}/{total_steps}), "
              f"best val F1 {state['best_f1']:.4f}")
    elif finished_path.exists() and json.loads(finished_path.read_text()).get("finished"):
        print(f"{out_dir} already finished; skipping training.")
        return json.loads(finished_path.read_text())["best_f1"]

    val_labels = np.array(val_ds["labels"])
    train_ds = train_ds.select_columns([c for c in train_ds.column_names if c not in ("nid", "tid")])

    def evaluate_and_save(tag: str) -> None:
        """Score the val set, keep the model if it is the best so far, and save the resume state."""
        f1 = macro_f1(val_labels, predict_logits(model, val_ds, collate, device=device))
        state["history"].append({"step": state["step"], "tag": tag, "val_macro_f1": f1})
        is_best = f1 > state["best_f1"]
        if is_best:
            state["best_f1"] = f1
            shutil.rmtree(best_dir, ignore_errors=True)
            model.save_pretrained(best_dir)
        print(f"  [{tag}] step {state['step']}/{total_steps}  val macro-F1 {f1:.4f}{'  (best)' if is_best else ''}",
              flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "state": state}, resume_path)
        model.train()

    model.train()
    start = time.time()
    while state["epoch"] < epochs:
        epoch = state["epoch"]
        # The same seed always gives the same order, so a resumed run skips exactly the batches already done
        order = np.random.default_rng(seed * 1000 + epoch).permutation(num_rows)
        batches = [order[i:i + batch_size].tolist() for i in range(0, num_rows, batch_size)]
        loader = DataLoader(train_ds, batch_sampler=batches[state["batch"]:], collate_fn=collate, num_workers=2)

        loss_sum, loss_count = 0.0, 0
        for batch in loader:
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = loss_fn(logits.float(), batch) / grad_accum
            scaler.scale(loss).backward()
            loss_sum += loss.item() * grad_accum
            loss_count += 1
            state["batch"] += 1

            last_batch_of_epoch = state["batch"] == batches_per_epoch
            if state["batch"] % grad_accum != 0 and not last_batch_of_epoch:
                continue   # keep accumulating gradients

            # One optimizer step
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            state["step"] += 1

            if state["step"] % log_every == 0:
                print(f"  ep {epoch} step {state['step']}/{total_steps}  loss {loss_sum / loss_count:.4f}  "
                      f"lr {scheduler.get_last_lr()[0]:.2e}  {(time.time() - start) / 60:.1f} min", flush=True)
                loss_sum, loss_count = 0.0, 0
            if eval_every and state["step"] % eval_every == 0 and not last_batch_of_epoch:
                evaluate_and_save(f"ep{epoch}-step{state['step']}")

        state["epoch"], state["batch"] = epoch + 1, 0
        evaluate_and_save(f"end-ep{epoch}")

    state["finished"] = True
    finished_path.write_text(json.dumps(state, indent=2))
    resume_path.unlink(missing_ok=True)   # frees Drive space; best/ is what we keep
    print(f"Done in {(time.time() - start) / 60:.1f} min. Best val macro-F1 {state['best_f1']:.4f}")
    return state["best_f1"]
