"""Bootstrap confidence intervals for macro-F1 and paired differences between configs.

Procedure:
  - Resample test documents with replacement (B resamples, fixed seed).
  - For a config with several seeds, the statistic in each resample is the MEAN macro-F1 over its seeds,
    so the CI reflects test-set sampling uncertainty of the seed-averaged score. Seed std is reported separately.
  - Paired difference A - B uses the SAME resample indices for both configs. The gap is "real" if the
    95% CI excludes 0.

A config's runs are the rows in results/runs.csv with that `config` and selected == 1
(one row per seed at the chosen hyperparameters). Predictions: results/preds/{run_id}_{split}.npy

CLI (from source/):
  python -m eval.bootstrap --split val --configs B0 G4 D4 --pairs D4-G4
  python -m eval.bootstrap --split test --final ...
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from common import load_split

N_BOOT = 10_000
BOOT_SEED = 12345
N_CLASSES = len(config.LABELS)


def macro_f1_resampled(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Macro-F1 for each bootstrap resample. y, p: (n,) ints. idx: (B, n) resample indices. Returns (B,).

    Matches sklearn's f1_score(average='macro'): a class with zero support and zero predictions gets F1 = 0.
    """
    yb, pb = y[idx], p[idx]
    f1s = []
    for c in range(N_CLASSES):
        tp = ((yb == c) & (pb == c)).sum(1)
        fp = ((yb != c) & (pb == c)).sum(1)
        fn = ((yb == c) & (pb != c)).sum(1)
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
    return np.mean(f1s, axis=0)


def resample_indices(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))


def config_boot(y: np.ndarray, preds: list[np.ndarray], idx: np.ndarray) -> np.ndarray:
    """Seed-averaged macro-F1 per resample. preds: list of (n,) predicted labels, one per seed."""
    return np.mean([macro_f1_resampled(y, p, idx) for p in preds], axis=0)


def summarize(y: np.ndarray, preds: list[np.ndarray], idx: np.ndarray) -> dict:
    full = np.arange(len(y))[None, :]
    per_seed = [float(macro_f1_resampled(y, p, full)[0]) for p in preds]
    boot = config_boot(y, preds, idx)
    lo, hi = ci(boot)
    return {"macro_f1_mean": float(np.mean(per_seed)),
            "macro_f1_seed_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "n_seeds": len(per_seed), "ci95_low": lo, "ci95_high": hi, "per_seed": per_seed}


def paired_diff(y: np.ndarray, preds_a: list[np.ndarray], preds_b: list[np.ndarray], idx: np.ndarray) -> dict:
    d = config_boot(y, preds_a, idx) - config_boot(y, preds_b, idx)
    full = np.arange(len(y))[None, :]
    point = float(config_boot(y, preds_a, full)[0] - config_boot(y, preds_b, full)[0])
    lo, hi = ci(d)
    return {"diff": point, "ci95_low": lo, "ci95_high": hi,
            "p_a_not_better": float((d <= 0).mean()), "significant": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------- loading predictions
def runs_for(cfg: str) -> list[str]:
    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)
    ids = runs[(runs.config == cfg) & (runs.selected == "1")].run_id.tolist()
    if not ids:
        raise ValueError(f"No selected runs for config {cfg!r} in {config.RUNS_CSV}")
    return ids


def load_preds(run_id: str, split: str) -> np.ndarray:
    return np.load(config.PREDS_DIR / f"{run_id}_{split}.npy").argmax(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required to evaluate on the test set (final evaluation only)")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="A-B pairs, e.g. D4-G4")
    ap.add_argument("--out", help="write JSON results here")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("The test set is only used for the final evaluation: pass --final to confirm.")

    y = load_split(args.split).label_id.to_numpy()
    idx = resample_indices(len(y))
    needed = set(args.configs) | {c for p in args.pairs for c in p.split("-")}
    preds = {c: [load_preds(r, args.split) for r in runs_for(c)] for c in needed}

    out = {"split": args.split, "n_docs": int(len(y)), "n_boot": N_BOOT, "configs": {}, "pairs": {}}
    print(f"split={args.split}  n={len(y)}  B={N_BOOT}")
    for c in args.configs:
        s = summarize(y, preds[c], idx)
        out["configs"][c] = s
        print(f"{c:<8} macro-F1 {s['macro_f1_mean']:.4f} ± {s['macro_f1_seed_std']:.4f} (seeds={s['n_seeds']})"
              f"  95% CI [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}]")
    for p in args.pairs:
        a, b = p.split("-")
        d = paired_diff(y, preds[a], preds[b], idx)
        out["pairs"][p] = d
        print(f"{a} - {b}: {d['diff']:+.4f}  95% CI [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}]"
              f"{'  *' if d['significant'] else ''}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
