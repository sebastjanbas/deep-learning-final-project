// Check that the browser tokenizer (transformers.js + encode.js) gives exactly the same token ids
// as the Python tokenizer used in training. The reference ids come from bench/prepare_tokenizer.py.
// Run from source/:  node bench/verify_tokenizer.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { AutoTokenizer, env } from "@huggingface/transformers";
import { encode } from "./encode.js";

env.allowRemoteModels = false;
env.localModelPath = fileURLToPath(new URL("./models/", import.meta.url));
const tokenizer = await AutoTokenizer.from_pretrained("sloberta-tokenizer");

const { texts, ids: expected } = JSON.parse(readFileSync(new URL("./fixtures/tok_check.json", import.meta.url)));
const sameIds = (a, b) => a.length === b.length && a.every((id, i) => id === b[i]);

const mismatches = [];
for (let i = 0; i < texts.length; i++) {
  if (!sameIds(encode(tokenizer, texts[i]), expected[i])) mismatches.push(i);
}

console.log(`${texts.length - mismatches.length}/${texts.length} docs tokenized identically to Python`);
if (mismatches.length > 0) {
  const i = mismatches[0];
  console.error(`first mismatch: doc ${i} (js length ${encode(tokenizer, texts[i]).length}, python length ${expected[i].length})`);
  process.exit(1);
}
console.log("transformers.js tokenizer matches Python ✔");
