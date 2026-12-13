"""Every table and figure for the report, from results/ only (CPU, no models needed).

Inputs : results/runs.csv (selected rows), results/preds/*.npy, results/latency.csv
Outputs: results/tables/<split>/   bootstrap.json, main_table.{csv,md,tex}, pairs.{csv,md,tex},
                                   per_class.csv, agreement.csv
         results/figures/<split>/  frontier_t1.pdf/.png (+ _t4), f1_dots.pdf/.png, confusion.pdf/.png, size_f1.pdf/.png

Run from source/:
  python -m eval.make_tables_figs                     # val split: drafts, safe any time
  python -m eval.make_tables_figs --split test --final   # final evaluation: run ONCE, after all selection is frozen

Configs that have no selected runs yet are skipped, so this works on partial results.
"best student" (confusion matrix) is chosen on VAL F1 even when reporting test, so test is never used to select.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

import config  # noqa: E402
from common import load_split  # noqa: E402
from eval.bootstrap import load_preds, paired_diff, resample_indices, summarize  # noqa: E402

STUDENTS = [f"{m}{d}" for d in (4, 2) for m in "GDX"]
ORDER = ["B0", "T", "T-int8"] + STUDENTS + [f"{s}-int8" for s in STUDENTS]
# (A, B, question) -> paired bootstrap of A - B
PAIRS = ([(f"D{d}", f"G{d}", "KD effect") for d in (4, 2)]
         + [(f"X{d}", f"D{d}", "RQ3 transfer set") for d in (4, 2)]
         + [(f"{m}{d}-int8", "T", "RQ1 gap to teacher") for d in (4, 2) for m in "DX"]
         + [(f"{m}{d}-int8", "B0", "RQ2 vs TF-IDF") for d in (4, 2) for m in "GDX"]
         + [(f"X{d}-int8", "T-int8", "RQ1 int8 student vs int8 teacher") for d in (4, 2)]
         + [(f"{c}-int8", c, "int8 cost") for c in ["T"] + STUDENTS]
         + [("T", "B0", "teacher vs TF-IDF"), ("D4", "D2", "depth 4 vs 2")])

# Colour-blind-safe colours for the three training signals, plus grays for text and grid lines.
SIGNAL_COLOR = {"G": "#2a78d6", "D": "#eb6834", "X": "#1baf7a"}
SIGNAL_NAME = {"G": "gold only (G)", "D": "KD, train (D)", "X": "KD + transfer (X)"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
# Marker SHAPE also encodes the training signal, so every figure stays readable in grayscale.
SIGNAL_MARKER = {"G": "^", "D": "s", "X": "o"}
# Frontier label placement (dx, dy in points, horizontal and vertical alignment) for points that would
# otherwise overlap the Pareto line or each other.
LABEL_POS = {"X2-int8": (-6, 4, "right", "bottom"), "X4-int8": (-6, 4, "right", "bottom"),
             "T": (6, 2, "left", "bottom"), "T-int8": (-9, -5, "right", "top")}


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})


def color_of(cfg: str) -> str:
    if cfg[0] in "GDX":
        return SIGNAL_COLOR[cfg[0]]
    return INK if cfg.startswith("T") else INK2      # teacher black, TF-IDF gray


def marker_of(cfg: str) -> str:
    if cfg[0] in "GDX":
        return SIGNAL_MARKER[cfg[0]]
    return "*" if cfg.startswith("T") else "D"       # teacher star, TF-IDF diamond


def depth_of(cfg: str) -> int:
    if cfg.startswith("T"):
        return 12
    if cfg == "B0":
        return 0
    return int(cfg[1])                               # e.g. "X4-int8" -> 4


def save(fig, out_dir, name) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- tables
def fmt_ci(lo, hi) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, out_dir, name: str) -> None:
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.md").write_text(to_md(df))
    (out_dir / f"{name}.tex").write_text(df.to_latex(index=False, escape=True))


def latency_lookup(threads: int) -> dict:
    """config -> latency row. Bench labels: B0-tfidf, T-fp32, T-int8, D4-int8, ... ; 'T-fp32' is config 'T'."""
    path = config.RESULTS_DIR / "latency.csv"
    if not path.exists():
        return {}
    lat = pd.read_csv(path)
    lat = lat[lat.threads == threads]
    out = {}
    for row in lat.itertuples():
        if row.label == "B0-tfidf":
            cfg = "B0"
        elif row.label.endswith("-fp32"):
            cfg = row.label.removesuffix("-fp32")    # "T-fp32" is the fp32 teacher, config "T"
        else:
            cfg = row.label                          # e.g. "X4-int8"
        out[cfg] = row._asdict()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --split test (final evaluation, run once)")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("The test set is only used for the final evaluation: pass --final to confirm.")
    split = args.split
    tab_dir, fig_dir = config.RESULTS_DIR / "tables" / split, config.FIG_DIR / split
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    style()

    runs = pd.read_csv(config.RUNS_CSV, dtype=str, keep_default_na=False)
    sel = runs[runs.selected == "1"]
    configs = [c for c in ORDER if (sel.config == c).any()]
    missing = [c for c in ORDER if c not in configs]
    run_ids = {c: sel[sel.config == c].run_id.tolist() for c in configs}
    print(f"split={split}  configs: {' '.join(configs)}")
    if missing:
        print(f"  (not available yet: {' '.join(missing)})")

    y = load_split(split).label_id.to_numpy()
    idx = resample_indices(len(y))
    probs = {c: [np.load(config.PREDS_DIR / f"{r}_{split}.npy") for r in run_ids[c]] for c in configs}
    preds = {c: [p.argmax(1) for p in probs[c]] for c in configs}

    # ---- main table
    summ = {c: summarize(y, preds[c], idx) for c in configs}
    lat1, lat4 = latency_lookup(1), latency_lookup(4)
    t_f1 = summ["T"]["macro_f1_mean"] if "T" in summ else np.nan
    rows = []
    for c in configs:
        s, l1, l4 = summ[c], lat1.get(c, {}), lat4.get(c, {})
        rows.append({
            "config": c, "layers": depth_of(c) or "–", "precision": "int8" if c.endswith("int8") else
            ("–" if c == "B0" else "fp32"), "seeds": s["n_seeds"],
            "macro_f1": f"{s['macro_f1_mean']:.3f} ± {s['macro_f1_seed_std']:.3f}",
            "ci95": fmt_ci(s["ci95_low"], s["ci95_high"]),
            "pct_teacher": f"{100 * s['macro_f1_mean'] / t_f1:.1f}" if c != "T" and t_f1 == t_f1 else "–",
            "size_mb": f"{l1['size_mb']:.1f}" if l1 else "–",
            "ms_1thread": f"{l1['e2e_ms_median']:.1f}" if l1 else "–",
            "ms_4threads": f"{l4['e2e_ms_median']:.1f}" if l4 else "–"})
    main_df = pd.DataFrame(rows)
    write_table(main_df, tab_dir, "main_table")
    print(main_df.to_string(index=False))

    # ---- paired differences
    prow, pjson = [], {}
    for a, b, q in PAIRS:
        if a in preds and b in preds:
            d = paired_diff(y, preds[a], preds[b], idx)
            pjson[f"{a}-{b}"] = d
            prow.append({"question": q, "A - B": f"{a} − {b}", "diff": f"{d['diff']:+.3f}",
                         "ci95": f"[{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]",
                         "significant": "yes" if d["significant"] else "no"})
    pairs_df = pd.DataFrame(prow)
    if len(pairs_df):
        write_table(pairs_df, tab_dir, "pairs")
        print("\n" + pairs_df.to_string(index=False))

    # ---- per-class F1 (seed mean) and teacher agreement
    pc = []
    for c in configs:
        f = np.mean([f1_score(y, p, average=None, labels=range(3)) for p in preds[c]], axis=0)
        pc.append({"config": c, **{lab: round(float(v), 4) for lab, v in zip(config.LABELS, f)}})
    pd.DataFrame(pc).to_csv(tab_dir / "per_class.csv", index=False)
    teacher_id = json.loads(config.TEACHER_JSON.read_text())["run_id"] if config.TEACHER_JSON.exists() else None
    if teacher_id and (config.PREDS_DIR / f"{teacher_id}_{split}.npy").exists():
        tp = load_preds(teacher_id, split)
        ag = [{"config": c, "agreement_with_teacher": round(float(np.mean([(p == tp).mean() for p in preds[c]])), 4)}
              for c in configs if c not in ("T",)]
        pd.DataFrame(ag).to_csv(tab_dir / "agreement.csv", index=False)
    (tab_dir / "bootstrap.json").write_text(json.dumps(
        {"split": split, "n_docs": int(len(y)), "configs": summ, "pairs": pjson, "run_ids": run_ids}, indent=2))

    # ---- figures
    f1_bars(summ, fig_dir)
    confusion(y, preds, runs, configs, fig_dir)
    for threads, lat in ((1, lat1), (4, lat4)):
        if lat:
            frontier(summ, lat, threads, split, fig_dir)
    if lat1:
        size_f1(summ, lat1, split, fig_dir)
    print(f"\n-> {tab_dir}\n-> {fig_dir}")


# ---------------------------------------------------------------- figures
def f1_bars(summ: dict, out) -> None:
    """Dot plot (a truncated axis is fine for dots, not bars): per depth, G / D / X; fp32 filled, int8 hollow,
    95% CI whiskers; teacher (solid) and TF-IDF (dashed) reference lines labelled in the right margin."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x, ticks, labels = 0.0, [], []
    for d in (4, 2):
        for m in "GDX":
            if f"{m}{d}" not in summ and f"{m}{d}-int8" not in summ:
                continue
            for off, variant in ((-0.15, ""), (0.15, "-int8")):
                c = f"{m}{d}{variant}"
                if c in summ:
                    s = summ[c]
                    mean = s["macro_f1_mean"]
                    ax.errorbar(x + off, mean, yerr=[[mean - s["ci95_low"]], [s["ci95_high"] - mean]], fmt="none",
                                ecolor=SIGNAL_COLOR[m], elinewidth=1.2, capsize=0)
                    ax.scatter(x + off, mean, s=40, marker=SIGNAL_MARKER[m], zorder=3, linewidth=1.5,
                               facecolor=SIGNAL_COLOR[m] if not variant else "white", edgecolor=SIGNAL_COLOR[m])
            ticks.append(x)
            labels.append(f"{m}{d}")
            x += 1
        x += 0.6
    for c, ls, name in (("T", "-", "teacher"), ("B0", "--", "TF-IDF")):
        if c in summ:
            v = summ[c]["macro_f1_mean"]
            ax.axhline(v, color=INK2, lw=1, ls=ls, zorder=0)
            ax.text(1.01, v, f"{name}\n{v:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8,
                    color=INK2)
    ax.set_xticks(ticks, labels)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.01, hi + 0.005)
    ax.set_ylabel("macro-F1 (seed mean, 95% CI)")
    ax.grid(axis="x", visible=False)
    h = [plt.Line2D([], [], ls="none", marker=SIGNAL_MARKER[m], color=SIGNAL_COLOR[m], label=SIGNAL_NAME[m])
         for m in "GDX"]
    h += [plt.Line2D([], [], ls="none", marker="o", mfc="white", color=MUTED, label="hollow = int8")]
    ax.legend(handles=h, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    save(fig, out, "f1_dots")


def pareto(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Points not dominated by another with lower-or-equal latency and higher F1, sorted by latency."""
    front, best = [], -np.inf
    for lat, f1, c in sorted(points):
        if f1 > best:
            front.append((lat, f1, c))
            best = f1
    return front


def frontier(summ: dict, lat: dict, threads: int, split: str, out) -> None:
    pts = [(lat[c]["e2e_ms_median"], summ[c]["macro_f1_mean"], c) for c in summ if c in lat]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    front = pareto(pts)
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color=MUTED, lw=1.2, ls="--", zorder=1,
            label="Pareto frontier")
    dodge = {"G": 0.95, "D": 1.0, "X": 1.05}   # same-depth students share a latency; nudge them apart (log x)
    for ms, f1, c in pts:
        s = summ[c]
        col = color_of(c)
        ms = ms * dodge.get(c[0], 1.0)
        ax.errorbar(ms, f1, yerr=[[f1 - s["ci95_low"]], [s["ci95_high"] - f1]], fmt="none", ecolor=col,
                    elinewidth=1, alpha=0.7, zorder=2)
        filled = not c.endswith("int8") or c[0] in "GDX"
        ax.scatter(ms, f1, s=150 if depth_of(c) == 12 else 42, marker=marker_of(c),
                   facecolor=col if filled else "white", edgecolor="white" if filled else col,
                   linewidth=1.5, zorder=3)
        dx, dy, ha, va = LABEL_POS.get(c, (-5, 3, "right", "bottom") if c[0] == "G" else (5, 3, "left", "bottom"))
        ax.annotate(c, (ms, f1), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2, ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xlabel(f"median end-to-end latency per document, ms (browser, WASM, {threads} thread"
                  f"{'s' if threads > 1 else ''}; log)")
    ax.set_ylabel(f"{split} macro-F1 (seed mean, 95% CI)")
    h = [plt.Line2D([], [], ls="none", marker=SIGNAL_MARKER[m], color=SIGNAL_COLOR[m], label=SIGNAL_NAME[m])
         for m in "GDX"]
    h += [plt.Line2D([], [], ls="none", marker="*", color=INK, ms=9, label="teacher (12L, hollow = int8)"),
          plt.Line2D([], [], ls="none", marker="D", color=INK2, label="TF-IDF + LR"),
          plt.Line2D([], [], ls="--", color=MUTED, label="Pareto frontier")]
    ax.legend(handles=h, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, out, f"frontier_t{threads}")


def size_f1(summ: dict, lat: dict, split: str, out) -> None:
    pts = [(lat[c]["size_mb"], summ[c]["macro_f1_mean"], c) for c in summ if c in lat]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for mb, f1, c in pts:
        ax.scatter(mb, f1, marker=marker_of(c), color=color_of(c), s=42, edgecolor="white", zorder=3)
        ax.annotate(c, (mb, f1), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("download size, MB (log)")
    ax.set_ylabel(f"{split} macro-F1 (seed mean)")
    save(fig, out, "size_f1")


def confusion(y, preds, runs, configs, out) -> None:
    """Row-normalized confusion matrices (summed over seeds) for B0, T and the best student by VAL F1."""
    sel = runs[(runs.selected == "1") & runs.config.isin([c for c in configs if c[0] in "GDX"])].copy()
    show = [c for c in ("B0", "T") if c in configs]
    if len(sel):
        sel["v"] = sel.val_macro_f1.astype(float)
        int8 = sel[sel.config.str.endswith("int8")]
        best = (int8 if len(int8) else sel).groupby("config").v.mean().idxmax()
        show.append(best)
    fig, axes = plt.subplots(1, len(show), figsize=(2.5 * len(show), 2.6), squeeze=False)
    names = [lab[:3] for lab in config.LABELS]
    for ax, c in zip(axes[0], show):
        cm = sum(confusion_matrix(y, p, labels=range(3)) for p in preds[c]).astype(float)
        cm /= cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), names)
        ax.set_yticks(range(3), names)
        ax.grid(False)
        ax.set_title(c, fontsize=9, color=INK)
        ax.set_xlabel("predicted")
    axes[0][0].set_ylabel("true")
    save(fig, out, "confusion")


if __name__ == "__main__":
    main()
