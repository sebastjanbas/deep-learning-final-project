// Check that the JavaScript TF-IDF baseline (tfidf.js) gives the same probabilities as sklearn.
// The reference probabilities for 300 val docs come from baseline/export_tfidf_js.py.
// Run from source/:  node bench/verify_tfidf.mjs
import { readFileSync } from "node:fs";
import { TfidfLR } from "./tfidf.js";

const readJson = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));

// Load the model from disk (in the browser, TfidfLR.load fetches the same files).
const weightsFile = readFileSync(new URL("./models/tfidf/weights.bin", import.meta.url));
const weights = new Float32Array(weightsFile.buffer, weightsFile.byteOffset, weightsFile.byteLength / 4);
const model = new TfidfLR(
  readJson("./models/tfidf/meta.json"),
  readJson("./models/tfidf/vocab_word.json"),
  readJson("./models/tfidf/vocab_char.json"),
  weights,
);

const { texts, probs: expected } = readJson("./fixtures/tfidf_check.json");
const argmax = (p) => p.indexOf(Math.max(...p));

let maxDiff = 0;
let sameClass = 0;
for (let i = 0; i < texts.length; i++) {
  const p = model.predictProba(texts[i]);
  for (let k = 0; k < p.length; k++) maxDiff = Math.max(maxDiff, Math.abs(p[k] - expected[i][k]));
  if (argmax(p) === argmax(expected[i])) sameClass++;
}

console.log(`${texts.length} docs: same predicted class for ${sameClass}, max probability difference ${maxDiff.toExponential(2)}`);
if (sameClass !== texts.length || maxDiff > 1e-3) {
  console.error("MISMATCH: the JS baseline differs from sklearn");
  process.exit(1);
}
console.log("JS TF-IDF matches sklearn ✔");
