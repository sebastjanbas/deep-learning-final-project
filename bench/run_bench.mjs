// Run the benchmark page in a headless Chromium-based browser and wait until it finishes.
//
// Start the server first (from source/):  .venv/bin/python bench/serve.py
// Then:  node bench/run_bench.mjs --threads 1 [--models B0-tfidf,X4-int8] [--n 200] [--label name] [--headed]
// The page saves its results through the server to bench/results/raw/<timestamp>_<label>.json.
//
// Uses Brave on macOS by default. Set BENCH_BROWSER=/path/to/chrome to use another Chromium browser.
import { parseArgs } from "node:util";
import { chromium } from "playwright-core";

const { values: args } = parseArgs({
  options: {
    threads: { type: "string", default: "1" },
    warmup: { type: "string", default: "20" },
    n: { type: "string", default: "200" },
    models: { type: "string" },
    label: { type: "string" },
    port: { type: "string", default: "8000" },
    headed: { type: "boolean", default: false },
  },
});

const query = new URLSearchParams({
  autostart: "1",
  threads: args.threads,
  warmup: args.warmup,
  n: args.n,
  label: args.label ?? `threads${args.threads}`,
});
if (args.models) query.set("models", args.models);
const url = `http://localhost:${args.port}/bench/?${query}`;

const browserPath = process.env.BENCH_BROWSER ?? "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser";
const browser = await chromium.launch({ executablePath: browserPath, headless: !args.headed });
const page = await browser.newPage();
page.on("console", (message) => console.log("  [page]", message.text()));
page.on("pageerror", (error) => console.error("  [page error]", error.message));

console.log(`${await browser.version()} -> ${url}`);
await page.goto(url);

// The page sets its title to "DONE ..." or "ERROR" at the end. Allow up to an hour.
await page.waitForFunction(
  () => document.title.startsWith("DONE") || document.title.startsWith("ERROR"),
  null,
  { timeout: 60 * 60 * 1000, polling: 2000 },
);
const failed = (await page.title()).startsWith("ERROR");
await browser.close();

if (failed) {
  console.error("benchmark failed");
  process.exit(1);
}
