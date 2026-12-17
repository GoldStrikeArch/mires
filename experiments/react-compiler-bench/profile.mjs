import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// 1. Dissect mires-size JS output by category
const miresSizePath = path.join(__dirname, "dist", "mires-size", "react_compiler_bench_rust.mjs");
const code = fs.readFileSync(miresSizePath, "utf8");
const rtEnd = code.indexOf("const __rt=");
const rtDeclEnd = code.indexOf(";\n", rtEnd) + 2;
const preamble = code.slice(0, rtDeclEnd);
const body = code.slice(rtDeclEnd);

const bodyLines = body.split("\n");
const categories = {
  runtime_preamble: preamble.length,
  imports_exports: 0,
  sort_driftsort: 0,
  fmt_and_strings: 0,
  vec_alloc_helpers: 0,
  react_components_and_rsx: 0,
  hostbox_and_closures: 0,
  other_functions: 0,
};

for (const line of bodyLines) {
  const len = line.length + 1;
  if (line.startsWith("import ") || line.startsWith("export ")) {
    categories.imports_exports += len;
  } else if (
    line.includes("Reflect.set") ||
    line.includes("className") ||
    line.includes("data-testid") ||
    line.includes("data-action") ||
    line.includes("__miresRefreshRegister")
  ) {
    categories.react_components_and_rsx += len;
  } else if (line.includes("HostBox") || line.includes("__p") || line.includes(".strong")) {
    categories.hostbox_and_closures += len;
  } else if (
    line.includes("nv_with_cap") ||
    line.includes("realloc") ||
    line.includes("dealloc") ||
    line.includes("capacity overflow")
  ) {
    categories.vec_alloc_helpers += len;
  } else if (
    line.includes("to_ascii_lowercase") ||
    line.includes("bstr_") ||
    line.includes("fromCharCode") ||
    line.includes("charCodeAt") ||
    line.includes("String(")
  ) {
    categories.fmt_and_strings += len;
  } else if (len > 900 && (line.includes("while") || line.includes("for(;;)"))) {
    categories.sort_driftsort += len;
  } else {
    categories.other_functions += len;
  }
}

console.log("=== MIRES-SIZE (138.8 KB raw) CATEGORY BREAKDOWN ===");
const total = code.length;
for (const [k, v] of Object.entries(categories)) {
  console.log(`  ${k.padEnd(26)} ${(v / 1024).toFixed(2).padStart(7)} KB  (${((v * 100) / total).toFixed(1)}%)`);
}

// 2. Compare exact emitted size of StatCard + DataRow across plain, react-compiler, mires-size
const plain = fs.readFileSync(path.join(__dirname, "dist", "plain-react.mjs"), "utf8");
const rc = fs.readFileSync(path.join(__dirname, "dist", "react-compiler.mjs"), "utf8");

function extractJsFn(src, sig) {
  const s = src.indexOf(sig);
  const e1 = src.indexOf("\nfunction ", s + 10);
  const e2 = src.indexOf("\nexport function ", s + 10);
  const stop = Math.min(e1 === -1 ? src.length : e1, e2 === -1 ? src.length : e2);
  return src.slice(s, stop);
}

console.log("\n=== PER-COMPONENT CODE SIZE (raw chars) ===");
for (const [label, jsSig, miresNeedle] of [
  ["StatCard", "function StatCard", '"stat-card"'],
  ["DataRow", "function DataRow", '"data-row is-selected"'],
  ["TreeNode", "function TreeNode", '"tree-node is-dir"'],
  ["SheetCell", "function SheetCell", '"sheet-cell is-active"'],
  ["InvoiceSummary", "function InvoiceSummary", '"invoice-summary"'],
]) {
  const pLen = extractJsFn(plain, jsSig).length;
  const rcLen = extractJsFn(rc, jsSig).length;
  const mLine = bodyLines.find((l) => l.includes(miresNeedle)) || "";
  const reflectSets = (mLine.match(/Reflect\.set/g) || []).length;
  const newObjs = (mLine.match(/new Object\(\)/g) || []).length;
  console.log(
    `  ${label.padEnd(16)} plain=${String(pLen).padStart(5)} B  ` +
      `react-compiler=${String(rcLen).padStart(5)} B (${(rcLen / pLen).toFixed(2)}x)  ` +
      `mires=${String(mLine.length).padStart(5)} B (${(mLine.length / pLen).toFixed(2)}x)  ` +
      `[new Object()=${newObjs}, Reflect.set=${reflectSets}]`,
  );
}

// 3. Measure isolated JS vs Mires SSR latency with 25-iteration warmed steady state
const plainMod = await import("./dist/plain-react.mjs");
const rcMod = await import("./dist/react-compiler.mjs");
const miresMod = await import("./dist/mires-speed/react_compiler_bench_rust.mjs");

function median(a) {
  const s = a.slice().sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}
function bench(fn, warm = 10, iters = 20, rounds = 9) {
  for (let i = 0; i < warm; i++) fn();
  const res = [];
  for (let r = 0; r < rounds; r++) {
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    res.push((performance.now() - t0) / iters);
  }
  return median(res);
}

console.log("\n=== CLEAN STEADY-STATE SSR TIMINGS (ms/render, median of 9x20) ===");
for (const [label, fn] of [
  ["S1-SSR (500 rows, 208 KB HTML)", "renderS1"],
  ["S2-SSR (341-node tree, 70 KB HTML)", "renderS2"],
  ["S3-SSR (300-cell sheet, 19 KB HTML)", "renderS3"],
  ["S4-SSR (checkout+context, 1.8 KB)", "renderS4"],
]) {
  const p = bench(() => plainMod[fn]());
  const c = bench(() => rcMod[fn]());
  const m = bench(() => miresMod[fn]());
  console.log(
    `  ${label.padEnd(36)} plain=${p.toFixed(3)}ms  rc=${c.toFixed(3)}ms  mires=${m.toFixed(3)}ms  (mires/plain=${(m / p).toFixed(2)}x, mires/rc=${(m / c).toFixed(2)}x)`,
  );
}
