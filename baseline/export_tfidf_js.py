"""Export the B0 pipeline (TF-IDF word+char_wb FeatureUnion + LogisticRegression) for the browser.

skl2onnx cannot convert char_wb analyzers, so B0 runs in plain JS (bench/tfidf.js), which reimplements
sklearn's analyzers exactly. This script writes the parameters:
  bench/models/tfidf/vocab_word.json, vocab_char.json   terms in feature-index order
  bench/models/tfidf/weights.bin                        float32: idf_word | idf_char | coef (3 x F, row-major) | intercept (3)
  bench/models/tfidf/meta.json                          shapes, settings, total size
and verification fixtures (Python probabilities on 300 val docs) to bench/fixtures/tfidf_check.json.

Run from source/:  python -m baseline.export_tfidf_js   then   node bench/verify_tfidf.mjs
"""
import json

import joblib
import numpy as np

import config
from common import load_split

OUT = config.ROOT / "bench" / "models" / "tfidf"
FIXTURES = config.ROOT / "bench" / "fixtures"


def vocab_list(vectorizer) -> list[str]:
    """The vectorizer's terms, ordered by feature index."""
    terms = [None] * len(vectorizer.vocabulary_)
    for term, index in vectorizer.vocabulary_.items():
        terms[index] = term
    return terms


def main() -> None:
    model = joblib.load(config.MODELS_DIR / "B0.joblib")
    feats, lr = model.named_steps["tfidf"], model.named_steps["lr"]
    parts = dict(feats.transformer_list) if hasattr(feats, "transformer_list") else {"word": feats}
    word, char = parts["word"], parts.get("char")
    # tfidf.js only implements these settings, so check the trained model uses exactly them
    for vectorizer in filter(None, [word, char]):
        assert vectorizer.lowercase and vectorizer.sublinear_tf and vectorizer.norm == "l2" and vectorizer.use_idf
        assert vectorizer.strip_accents is None and vectorizer.stop_words is None
        assert vectorizer.preprocessor is None and vectorizer.tokenizer is None
    assert word.analyzer == "word" and word.token_pattern == r"(?u)\b\w\w+\b"
    if char is not None:
        assert char.analyzer == "char_wb"

    OUT.mkdir(parents=True, exist_ok=True)
    word_terms = vocab_list(word)
    (OUT / "vocab_word.json").write_text(json.dumps(word_terms, ensure_ascii=False))
    char_terms = vocab_list(char) if char is not None else []
    (OUT / "vocab_char.json").write_text(json.dumps(char_terms, ensure_ascii=False))
    char_idf = char.idf_ if char is not None else np.zeros(0)
    weights = np.concatenate([word.idf_, char_idf, lr.coef_.ravel(), lr.intercept_]).astype(np.float32)
    weights.tofile(OUT / "weights.bin")
    meta = {"n_word": len(word_terms), "n_char": len(char_terms), "n_classes": int(lr.coef_.shape[0]), "labels": config.LABELS,
            "word_ngram_range": list(word.ngram_range),
            "char_ngram_range": list(char.ngram_range) if char is not None else None,
            "files": ["vocab_word.json", "vocab_char.json", "weights.bin"]}
    meta["total_mb"] = sum((OUT / f).stat().st_size for f in meta["files"]) / 2**20
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"B0 export: {len(word_terms):,} word + {len(char_terms):,} char features, {meta['total_mb']:.1f} MB")

    # Reference probabilities for verify_tfidf.mjs
    val_docs = load_split("val").head(300)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tfidf_check.json").write_text(json.dumps(
        {"texts": val_docs.text.tolist(), "probs": model.predict_proba(val_docs.text).tolist()}, ensure_ascii=False))
    print(f"wrote {FIXTURES / 'tfidf_check.json'} (300 val docs)")


if __name__ == "__main__":
    main()
