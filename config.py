"""Central configuration. Every script imports paths and fixed design decisions from here.

The values below are fixed design decisions. Changing them after experiments have
started invalidates earlier runs.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
SENTINEWS_RAW = RAW_DIR / "sentinews" / "SentiNews_document-level.txt"
AUTOSENTINEWS_RAW = sorted((RAW_DIR / "autosentinews").glob("AutoSentiNews_document-level_0*.txt"))

PROC_DIR = ROOT / "data" / "processed"
SENTINEWS_PROC = PROC_DIR / "sentinews.parquet"      # text, label, split for all 10,427 docs
SPLITS_CSV = PROC_DIR / "splits.csv"                  # nid, split  (never regenerate)
TRANSFER_PROC = PROC_DIR / "transfer.parquet"         # leakage-filtered unlabeled transfer set
LEAKAGE_REPORT = PROC_DIR / "leakage_report.json"

# Large generated artifacts (tokenized datasets, checkpoints, teacher logits). Override with
# DL_ARTIFACTS=/some/path, e.g. to keep them outside a synced folder.
ARTIFACTS_DIR = Path(os.environ.get("DL_ARTIFACTS", ROOT / "artifacts"))
TOKENIZED_DIR = ARTIFACTS_DIR / "tokenized"
CKPT_DIR = ARTIFACTS_DIR / "checkpoints"
LOGITS_DIR = ARTIFACTS_DIR / "logits"

RESULTS_DIR = ROOT / "results"
PREDS_DIR = RESULTS_DIR / "preds"                     # {run_id}_{split}.npy  (class probabilities)
MODELS_DIR = RESULTS_DIR / "models"
RUNS_CSV = RESULTS_DIR / "runs.csv"
FIG_DIR = RESULTS_DIR / "figures"
TEACHER_JSON = RESULTS_DIR / "teacher.json"         # which run is THE teacher (written by train.select_lr)

# ---------------------------------------------------------------- data decisions
SPLIT_SEED = 42
SPLIT_FRACS = (0.70, 0.15, 0.15)
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
MIN_TRANSFER_CHARS = 200          # drop near-empty transfer docs (teasers, broken crawls)

# ---------------------------------------------------------------- model decisions
TEACHER_NAME = "EMBEDDIA/sloberta"
MAX_LEN = 512                     # head truncation, all transformer models
STUDENT_LAYERS = {4: [2, 5, 8, 11], 2: [5, 11]}
KD_TEMPERATURE = 2.0
KD_ALPHA = 0.5
SEEDS = [0, 1, 2]
TEACHER_LRS = [1e-5, 2e-5, 3e-5]
TEACHER_EPOCHS = 3
TRAIN_BATCH = 16                  # effective batch size (micro-batch x grad accumulation)
EVAL_BATCH = 64
WARMUP_FRAC = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
STUDENT_LRS = [3e-5, 5e-5, 1e-4]
STUDENT_EPOCHS = 8                # G/D runs (labeled train only); best-val epoch is kept
TRANSFER_EPOCHS = 1               # X runs: one pass over transfer set + labeled train
TRANSFER_TRIAL_DOCS = 64_000      # X LR trials use a fixed random 64k subset of the transfer set
TRANSFER_EVAL_EVERY_DOCS = 20_000 # X runs: evaluate on val every ~20k training docs
