"""Hyperparameter selection under the fixed tuning budget.

For a config: pick the LR whose seed-0 run has the best val macro-F1, then mark every run of that
config at that LR as selected=1 (others 0). Reports which seeds are still missing at the chosen LR.
For config T it also writes results/teacher.json: the selected-LR run with the best val F1 is THE teacher.

Run from source/:  python -m train.select_lr --config T
"""
import argparse
import json

import pandas as pd

import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)
    mine = runs.config == args.config
    sub = runs[mine].copy()
    sub["f1"] = sub.val_macro_f1.astype(float)
    trials = sub[sub.seed == "0"].sort_values("f1", ascending=False)
    if trials.empty:
        raise SystemExit(f"No seed-0 runs for {args.config}")
    print(f"{args.config} LR trials (seed 0):")
    for r in trials.itertuples():
        print(f"  lr={r.lr:<8} val macro-F1 {r.f1:.4f}")
    best_lr = trials.iloc[0].lr
    runs.loc[mine, "selected"] = (runs.loc[mine, "lr"] == best_lr).map({True: "1", False: "0"})
    runs.to_csv(config.RUNS_CSV, index=False)

    chosen = sub[sub.lr == best_lr].sort_values("f1", ascending=False)
    have = sorted(int(s) for s in chosen.seed)
    missing = [s for s in config.SEEDS if s not in have]
    print(f"Selected lr={best_lr}. Seeds done: {have}. Missing: {missing or 'none'}")

    if args.config == "T":
        best = chosen.iloc[0]
        info = {"run_id": best.run_id, "lr": best_lr, "seed": int(best.seed), "val_macro_f1": float(best.f1),
                "checkpoint": str((config.CKPT_DIR / best.run_id / "best").relative_to(config.ARTIFACTS_DIR))}
        config.TEACHER_JSON.write_text(json.dumps(info, indent=2))
        print(f"THE teacher = {best.run_id} (val macro-F1 {best.f1:.4f}) -> {config.TEACHER_JSON.name}")
        if missing:
            print("  (teacher.json will be rewritten when you rerun select after the missing seeds)")


if __name__ == "__main__":
    main()
