"""B0: TF-IDF + logistic regression baseline.

Grid (selected by val macro-F1, test never scored here):
  features:      word 1-2 grams  |  word 1-2 grams + char_wb 3-5 grams
  C:             {0.3, 1, 3, 10, 30}
  class_weight:  {None, balanced}
The baseline's grid includes class_weight because a stronger baseline makes the RQ2 comparison
more conservative.

Outputs: results/models/B0.joblib, results/preds/B0_{val,test}.npy, results/tfidf_grid.csv, a row in runs.csv
Run from source/:  python -m baseline.tfidf_lr
"""
import itertools
import warnings
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

import config
from common import append_run, load_split, save_preds

CS = [0.3, 1, 3, 10, 30]
CLASS_WEIGHTS = [None, "balanced"]
warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10 C->alpha deprecation


def make_features(kind: str):
    word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    if kind == "word":
        return word
    char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                           max_df=0.9, sublinear_tf=True, max_features=300_000)
    return FeatureUnion([("word", word), ("char", char)])


def main() -> None:
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    rows = []
    best = None
    for kind in ["word", "word+char"]:
        t0 = time.time()
        feats = make_features(kind)
        Xtr = feats.fit_transform(tr.text)
        Xva = feats.transform(va.text)
        print(f"[{kind}] {Xtr.shape[1]:,} features ({time.time() - t0:.0f}s)")
        for C, cw in itertools.product(CS, CLASS_WEIGHTS):
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=3000)
            clf.fit(Xtr, tr.label_id)
            f1 = f1_score(va.label_id, clf.predict(Xva), average="macro")
            rows.append({"features": kind, "C": C, "class_weight": str(cw), "val_macro_f1": f1})
            print(f"  C={C:<3} cw={str(cw):<8} val macro-F1={f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, kind, C, cw)

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "tfidf_grid.csv", index=False)
    f1, kind, C, cw = best
    print(f"Selected: features={kind} C={C} class_weight={cw}  val macro-F1={f1:.4f}")

    model = Pipeline([("tfidf", make_features(kind)),
                      ("lr", LogisticRegression(C=C, class_weight=cw, max_iter=3000))])
    model.fit(tr.text, tr.label_id)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODELS_DIR / "B0.joblib")
    pva = model.predict_proba(va.text)
    assert abs(f1_score(va.label_id, pva.argmax(1), average="macro") - f1) < 1e-9
    save_preds("B0", "val", pva)
    save_preds("B0", "test", model.predict_proba(te.text))   # saved, NOT scored until final evaluation

    append_run({"run_id": "B0", "config": "B0", "model": f"tfidf[{kind}]+logreg", "depth": "", "mode": "gold",
                "lr": "", "seed": "", "val_macro_f1": f"{f1:.4f}", "selected": "1",
                "notes": f"C={C} class_weight={cw}"})


if __name__ == "__main__":
    main()
