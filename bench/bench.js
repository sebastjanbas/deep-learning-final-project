// Browser latency benchmark.
//
// For every model in manifest.json, classify the same documents one at a time (batch size 1) and time:
//   tokenize : text -> token ids (transformers.js + encode.js)
//   model    : token ids -> logits (onnxruntime-web, WebAssembly)
//   e2e      : tokenize + model
// For the TF-IDF baseline the whole prediction counts as "model" time (it does its own text processing).
//
// Options come from the URL, e.g. /bench/?threads=4&n=200&warmup=20&models=B0-tfidf,X4-int8&autostart=1
// Results are shown in a table and POSTed to serve.py, which saves them to bench/results/raw/.
import * as ort from "/bench/node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";
import { AutoTokenizer, env } from "/bench/node_modules/@huggingface/transformers/dist/transformers.web.min.js";
import { encode } from "./encode.js";
import { TfidfLR } from "./tfidf.js";

// ---------------------------------------------------------------- options

const params = new URLSearchParams(location.search);
const options = {
  threads: Number(params.get("threads") ?? 1),
  warmup: Number(params.get("warmup") ?? 20),           // untimed runs before measuring
  n: Number(params.get("n") ?? 200),                    // number of documents to time
  models: params.get("models")?.split(",") ?? null,     // null = every model in the manifest
};
options.label = params.get("label") ?? `threads${options.threads}`;

// onnxruntime-web: load its WebAssembly files from node_modules
ort.env.wasm.wasmPaths = "/bench/node_modules/onnxruntime-web/dist/";
ort.env.wasm.numThreads = options.threads;
ort.env.wasm.simd = true;

// transformers.js: only load the tokenizer from bench/models/, never from the internet
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.useBrowserCache = false;
env.localModelPath = "/bench/models/";

// ---------------------------------------------------------------- helpers

const now = () => performance.now();

function log(message) {
  document.querySelector("#log").textContent += message + "\n";
  console.log(message);
}

// Linear-interpolated quantile, same as numpy.quantile.
function quantile(values, q) {
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function summarize(times) {
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  return { median: quantile(times, 0.5), p90: quantile(times, 0.9), mean, n: times.length };
}

const format = (ms) => (ms == null ? "—" : ms < 10 ? ms.toFixed(2) : ms.toFixed(1));

function addTableRow(model, result) {
  const cells = [
    model.label, format(model.size_mb), format(model.params / 1e6), format(result.load_ms),
    format(result.tokenize?.median), format(result.model.median), format(result.model.p90),
    format(result.e2e.median), format(result.e2e.p90),
  ];
  const row = document.createElement("tr");
  row.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
  document.querySelector("#table tbody").appendChild(row);
}

// ---------------------------------------------------------------- benchmarks

async function benchmarkOnnx(model, docs, tokenizer) {
  const loadStart = now();
  const session = await ort.InferenceSession.create(model.url, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  const load_ms = now() - loadStart;

  // Classify one document and return [tokenize ms, model ms].
  async function classify(text) {
    const t0 = now();
    const ids = encode(tokenizer, text);
    const t1 = now();
    const shape = [1, ids.length];
    const output = await session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
    });
    output.logits.data;   // read the output so the work is really done
    const t2 = now();
    return [t1 - t0, t2 - t1];
  }

  for (let i = 0; i < options.warmup; i++) await classify(docs[i % docs.length]);

  const tokenizeTimes = [];
  const modelTimes = [];
  const totalTimes = [];
  for (const text of docs) {
    const [tokenizeMs, modelMs] = await classify(text);
    tokenizeTimes.push(tokenizeMs);
    modelTimes.push(modelMs);
    totalTimes.push(tokenizeMs + modelMs);
  }
  await session.release();

  return { load_ms, tokenize: summarize(tokenizeTimes), model: summarize(modelTimes), e2e: summarize(totalTimes) };
}

async function benchmarkTfidf(model, docs) {
  const loadStart = now();
  const tfidf = await TfidfLR.load(model.url);
  const load_ms = now() - loadStart;

  for (let i = 0; i < options.warmup; i++) tfidf.predictProba(docs[i % docs.length]);

  const times = [];
  for (const text of docs) {
    const t0 = now();
    tfidf.predictProba(text);
    times.push(now() - t0);
  }
  const stats = summarize(times);
  return { load_ms, tokenize: null, model: stats, e2e: stats };
}

// ---------------------------------------------------------------- main

async function main() {
  document.querySelector("#start").disabled = true;

  const manifest = await fetch("/bench/manifest.json").then((r) => r.json());
  const allDocs = await fetch(manifest.docs).then((r) => r.json());
  const docs = allDocs.slice(0, options.n);
  const tokenizer = await AutoTokenizer.from_pretrained("sloberta-tokenizer");

  const environment = {
    ...options,
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency,
    crossOriginIsolated: self.crossOriginIsolated,   // must be true for multi-threading (use serve.py)
    ortVersion: ort.env.versions?.web,
    started: new Date().toISOString(),
  };
  document.querySelector("#env").textContent =
    `${environment.userAgent} | threads=${options.threads}, warmup=${options.warmup}, docs=${docs.length}, ` +
    `crossOriginIsolated=${environment.crossOriginIsolated}`;

  const models = manifest.models.filter((m) => options.models === null || options.models.includes(m.label));
  const results = [];
  for (const model of models) {
    log(`… ${model.label}`);
    const result = model.type === "tfidf"
      ? await benchmarkTfidf(model, docs)
      : await benchmarkOnnx(model, docs, tokenizer);
    results.push({ ...model, ...result });
    addTableRow(model, result);
    log(`   ${model.label}: model median ${format(result.model.median)} ms, end-to-end median ${format(result.e2e.median)} ms`);
  }

  environment.finished = new Date().toISOString();
  const payload = { label: options.label, env: environment, results };
  const response = await fetch("/save_results", { method: "POST", body: JSON.stringify(payload) });
  log(`saved -> ${(await response.json()).saved}`);

  log("DONE");
  document.title = "DONE — " + document.title;   // run_bench.mjs waits for this
}

document.querySelector("#start").onclick = () =>
  main().catch((error) => {
    log("ERROR " + (error.stack || error));
    document.title = "ERROR";
  });

if (params.get("autostart") === "1") document.querySelector("#start").click();
