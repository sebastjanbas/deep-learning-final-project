// The TF-IDF + logistic regression baseline (B0), reimplemented in plain JavaScript.
//
// It reproduces the sklearn pipeline from baseline/tfidf_lr.py exactly:
//   1. lowercase the text
//   2. word 1-2-grams and character 3-5-grams (inside word boundaries)
//   3. for each feature block: (1 + ln count) * idf, then L2-normalize the block
//   4. logistic regression: logits = W x + b, then softmax
// The model files (vocabularies, idf, weights) are written by baseline/export_tfidf_js.py.
// Works in the browser and in Node (see verify_tfidf.mjs).

// sklearn's default token pattern (?u)\b\w\w+\b: runs of 2 or more letters, digits or underscores.
const WORD_PATTERN = /[\p{L}\p{N}_]{2,}/gu;

// Word n-grams, e.g. "a b c" with n = 1..2 -> ["a", "b", "c", "a b", "b c"].
function wordNgrams(text, minN, maxN) {
  const words = text.match(WORD_PATTERN) || [];
  const grams = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i + n <= words.length; i++) {
      grams.push(words.slice(i, i + n).join(" "));
    }
  }
  return grams;
}

// Character n-grams within words, padded with one space on each side (sklearn's "char_wb").
// Characters are counted as Unicode code points, like Python strings.
function charNgrams(text, minN, maxN) {
  const grams = [];
  const words = text.split(/\s+/u).filter((w) => w.length > 0);
  for (const word of words) {
    const chars = Array.from(" " + word + " ");
    for (let n = minN; n <= maxN; n++) {
      const lastStart = Math.max(chars.length - n, 0);
      for (let start = 0; start <= lastStart; start++) {
        grams.push(chars.slice(start, start + n).join(""));
      }
      // A word no longer than n gives a single n-gram (the whole word), and sklearn
      // then skips the longer n so the word is counted only once.
      if (lastStart === 0) break;
    }
  }
  return grams;
}

// Turn a list of n-grams into a sparse, L2-normalized TF-IDF vector: Map(featureIndex -> value).
function tfidfVector(grams, vocab, idf) {
  const counts = new Map();
  for (const gram of grams) {
    const index = vocab.get(gram);
    if (index !== undefined) counts.set(index, (counts.get(index) || 0) + 1);
  }

  const vector = new Map();
  let sumOfSquares = 0;
  for (const [index, count] of counts) {
    const value = (1 + Math.log(count)) * idf[index];
    vector.set(index, value);
    sumOfSquares += value * value;
  }

  const norm = Math.sqrt(sumOfSquares);
  if (norm > 0) {
    for (const [index, value] of vector) vector.set(index, value / norm);
  }
  return vector;
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

export class TfidfLR {
  // weights.bin layout (float32): idf_word | idf_char | coef (numClasses x numFeatures, row-major) | intercept
  constructor(meta, wordVocab, charVocab, weights) {
    this.meta = meta;
    this.wordVocab = new Map(wordVocab.map((gram, i) => [gram, i]));
    this.charVocab = new Map(charVocab.map((gram, i) => [gram, i]));

    const numWord = meta.n_word;
    const numFeatures = meta.n_word + meta.n_char;
    const numClasses = meta.n_classes;
    this.numWord = numWord;
    this.numFeatures = numFeatures;
    this.numClasses = numClasses;

    let pos = 0;
    const take = (length) => weights.subarray(pos, (pos += length));
    this.wordIdf = take(numWord);
    this.charIdf = take(meta.n_char);
    this.coef = take(numClasses * numFeatures);
    this.intercept = take(numClasses);
  }

  // Load the model files from a URL (browser) folder.
  static async load(baseUrl) {
    const fetchJson = (file) => fetch(`${baseUrl}/${file}`).then((r) => r.json());
    const [meta, wordVocab, charVocab, buffer] = await Promise.all([
      fetchJson("meta.json"),
      fetchJson("vocab_word.json"),
      fetchJson("vocab_char.json"),
      fetch(`${baseUrl}/weights.bin`).then((r) => r.arrayBuffer()),
    ]);
    return new TfidfLR(meta, wordVocab, charVocab, new Float32Array(buffer));
  }

  // Class probabilities [negative, neutral, positive] for one document.
  predictProba(text) {
    const lower = text.toLowerCase();
    const [wMin, wMax] = this.meta.word_ngram_range;
    const [cMin, cMax] = this.meta.char_ngram_range;
    const wordVector = tfidfVector(wordNgrams(lower, wMin, wMax), this.wordVocab, this.wordIdf);
    const charVector = tfidfVector(charNgrams(lower, cMin, cMax), this.charVocab, this.charIdf);

    // logits = intercept + coef . x, where char features come after the word features
    const logits = Array.from(this.intercept);
    for (let k = 0; k < this.numClasses; k++) {
      const row = k * this.numFeatures;
      for (const [i, value] of wordVector) logits[k] += this.coef[row + i] * value;
      for (const [i, value] of charVector) logits[k] += this.coef[row + this.numWord + i] * value;
    }
    return softmax(logits);
  }
}
