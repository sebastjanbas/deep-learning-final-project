"""Free Google Drive space: delete checkpoints that are no longer needed.

Deletes artifacts/checkpoints/<run_id>/ for
  - runs with selected == 0 (LR trials that lost; their val/test predictions are kept in results/preds/)
  - all X*trial runs once their config has been selected (only their LR was needed)
  - smoke_* and dummy* directories
Never deletes a selected run (needed for ONNX export) or a run that is still training (resume.pt present).
Dry run by default; pass --yes to delete. On Colab, deleted files go to the Drive trash: empty it to get space back.

Run from source/:  python -m train.prune_checkpoints [--yes]
"""
import argparse
import shutil

import pandas as pd

import config


def dir_size(p) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False).set_index("run_id")
    selected_cfgs = set(runs[runs.selected == "1"].config)
    victims = []
    for d in sorted(config.CKPT_DIR.iterdir()) if config.CKPT_DIR.exists() else []:
        if not d.is_dir() or (d / "resume.pt").exists():
            continue
        rid = d.name
        if rid.startswith(("smoke_", "dummy", "test_")):
            victims.append((d, "smoke/dummy"))
        elif rid in runs.index:
            r = runs.loc[rid]
            if r.config.endswith("trial") and r.config.removesuffix("trial") in selected_cfgs:
                victims.append((d, "X LR trial (config selected)"))
            elif r.selected == "0":
                victims.append((d, "not selected"))
    total = 0
    for d, why in victims:
        sz = dir_size(d)
        total += sz
        print(f"  {'DELETE' if args.yes else 'would delete'} {d.name:<24} {sz / 2**20:7.0f} MB  ({why})")
        if args.yes:
            shutil.rmtree(d)
    print(f"{'Freed' if args.yes else 'Would free'} {total / 2**30:.2f} GB"
          + ("" if args.yes else "  -> rerun with --yes to delete"))


if __name__ == "__main__":
    main()
