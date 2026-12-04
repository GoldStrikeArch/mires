import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { Window } from "happy-dom";
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { minify } from "terser";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(__dirname, "dist");

// Setup global DOM for React 19 client mounting & event dispatch
const win = new Window({ url: "http://localhost:3000/" });
globalThis.window = win;
globalThis.document = win.document;
globalThis.HTMLElement = win.HTMLElement;
globalThis.Element = win.Element;
globalThis.Node = win.Node;
globalThis.Event = win.Event;
globalThis.MouseEvent = win.MouseEvent;
globalThis.CustomEvent = win.CustomEvent;
globalThis.MutationObserver = win.MutationObserver;
globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
globalThis.IS_REACT_ACT_ENVIRONMENT = false;

// Load all 4 compiled ESM modules
const plain = await import("./dist/plain-react.mjs");
const compiler = await import("./dist/react-compiler.mjs");
const miresSpeed = await import("./dist/mires-speed/react_compiler_bench_rust.mjs");
const miresMemo = await import("./dist/mires-memo/react_compiler_bench_rust.mjs");

const VARIANTS = [
  { id: "plain-react", mod: plain, file: path.join(distDir, "plain-react.mjs") },
  { id: "react-compiler", mod: compiler, file: path.join(distDir, "react-compiler.mjs") },
  {
    id: "mires-speed",
    mod: miresSpeed,
    file: path.join(distDir, "mires-speed", "react_compiler_bench_rust.mjs"),
  },
  {
    id: "mires-memo",
    mod: miresMemo,
    file: path.join(distDir, "mires-memo", "react_compiler_bench_rust.mjs"),
  },
];

// ============================================================================
// 1. Bundle Size Breakdown (raw, terser-min, gzip)
// ============================================================================

console.log("\n=== 1. BUNDLE SIZE COMPARISON (all 4 scenarios combined) ===");
const sizeRows = [];
for (const entry of [
  ...VARIANTS,
  {
    id: "mires-size",
    file: path.join(distDir, "mires-size", "react_compiler_bench_rust.mjs"),
  },
]) {
  const raw = fs.readFileSync(entry.file, "utf8");
  const min = await minify(raw, { module: true, compress: true, mangle: true });
  const rawB = Buffer.byteLength(raw, "utf8");
  const minB = Buffer.byteLength(min.code, "utf8");
  const gzRawB = zlib.gzipSync(raw).length;
  const gzMinB = zlib.gzipSync(min.code).length;
  sizeRows.push({ id: entry.id, rawB, minB, gzRawB, gzMinB });
  console.log(
    `  ${entry.id.padEnd(16)} raw=${(rawB / 1024).toFixed(2).padStart(7)} KB  ` +
      `terser-min=${(minB / 1024).toFixed(2).padStart(7)} KB  ` +
      `gzip(raw)=${(gzRawB / 1024).toFixed(2).padStart(6)} KB  ` +
      `gzip(min)=${(gzMinB / 1024).toFixed(2).padStart(6)} KB`,
  );
}

// ============================================================================
// 2. Exact SSR + Client DOM Parity Check
// ============================================================================

console.log("\n=== 2. SSR & CLIENT INTERACTION PARITY ===");

function normalizeHtml(html) {
  // Strip React SSR comment markers `<!-- -->` if any differ in empty slots
  return html.replace(/<!-- -->/g, "");
}

for (const [label, fnName] of [
  ["S1 AnalyticsDashboard", "renderS1"],
  ["S2 FileTreeExplorer", "renderS2"],
  ["S3 SpreadsheetGrid", "renderS3"],
  ["S4 CheckoutValidator", "renderS4"],
]) {
  const refHtml = normalizeHtml(plain[fnName]());
  for (const v of VARIANTS.slice(1)) {
    const got = normalizeHtml(v.mod[fnName]());
    if (got !== refHtml) {
      // Find first differing index for quick diagnostics
      let idx = 0;
      while (idx < refHtml.length && idx < got.length && refHtml[idx] === got[idx]) idx++;
      console.error(`PARITY MISMATCH in ${label} for ${v.id} at char ${idx}:`);
      console.error(`  expected: ${JSON.stringify(refHtml.slice(Math.max(0, idx - 40), idx + 80))}`);
      console.error(`  got     : ${JSON.stringify(got.slice(Math.max(0, idx - 40), idx + 80))}`);
      process.exit(1);
    }
  }
  console.log(`  [PASS] ${label.padEnd(24)} byte-for-byte SSR HTML parity (${refHtml.length} chars)`);
}

function mountComp(Comp) {
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root = createRoot(container);
  flushSync(() => {
    root.render(React.createElement(Comp));
  });
  return {
    container,
    click(selector) {
      const btn = container.querySelector(selector);
      if (!btn) throw new Error(`Missing selector: ${selector}`);
      flushSync(() => {
        btn.click();
      });
    },
    unmount() {
      flushSync(() => {
        root.unmount();
      });
      container.remove();
    },
  };
}

// Interactive DOM parity across clicks for every scenario
const INTERACTION_SCRIPTS = [
  {
    name: "S1 AnalyticsDashboard",
    comp: "AnalyticsDashboard",
    steps: [
      '[data-action="toggle-theme"]',
      '[data-action="toggle-sidebar"]',
      '[data-action="sort-latency"]',
      '[data-action="region-us"]',
      '[data-action="query-ai"]',
      '[data-select-id]',
    ],
  },
  {
    name: "S2 FileTreeExplorer",
    comp: "FileTreeExplorer",
    steps: [
      '[data-action="tick"]',
      '[data-action="filter-mod2"]',
      '[data-action="collapse-2"]',
      '[data-action="filter-clear"]',
      '[data-action="expand-all"]',
    ],
  },
  {
    name: "S3 SpreadsheetGrid",
    comp: "SpreadsheetGrid",
    steps: [
      '[data-action="move-cursor"]',
      '[data-action="recalc"]',
      '[data-action="move-cursor"]',
    ],
  },
  {
    name: "S4 CheckoutValidator",
    comp: "CheckoutValidator",
    steps: [
      '[data-action="toggle-currency"]',
      '[data-action="cycle-coupon"]',
      '[data-action="toggle-express"]',
      '[data-action="cycle-country"]',
      '[data-action="bump-item-0"]',
    ],
  },
];

for (const script of INTERACTION_SCRIPTS) {
  const snapshots = {};
  for (const v of VARIANTS) {
    v.mod.setRenderCounters(null);
    const app = mountComp(v.mod[script.comp]);
    for (const sel of script.steps) {
      app.click(sel);
    }
    snapshots[v.id] = app.container.innerHTML;
    app.unmount();
  }
  const ref = snapshots["plain-react"];
  for (const v of VARIANTS.slice(1)) {
    if (snapshots[v.id] !== ref) {
      let idx = 0;
      while (idx < ref.length && idx < snapshots[v.id].length && ref[idx] === snapshots[v.id][idx]) idx++;
      console.error(`CLIENT DOM MISMATCH in ${script.name} for ${v.id} at char ${idx}:`);
      console.error(`  expected: ${JSON.stringify(ref.slice(Math.max(0, idx - 40), idx + 80))}`);
      console.error(`  got     : ${JSON.stringify(snapshots[v.id].slice(Math.max(0, idx - 40), idx + 80))}`);
      process.exit(1);
    }
  }
  console.log(`  [PASS] ${script.name.padEnd(24)} interactive client DOM parity after ${script.steps.length} clicks`);
}

// ============================================================================
// 3. Component Render-Count Telemetry (Cache-Hit vs Cache-Miss!)
// ============================================================================

console.log("\n=== 3. CHILD COMPONENT RENDER COUNTS (after initial mount, during updates) ===");

function measureCounts(variant, compName, updateFn) {
  variant.mod.setRenderCounters(null);
  const app = mountComp(variant.mod[compName]);
  const counters = {};
  variant.mod.setRenderCounters(counters);
  updateFn(app);
  variant.mod.setRenderCounters(null);
  app.unmount();
  return counters;
}

const COUNT_SCENARIOS = [
  {
    label: "S1 ChromeToggle (10x theme+sidebar — unrelated to 500 rows)",
    comp: "AnalyticsDashboard",
    run(app) {
      for (let i = 0; i < 5; i++) {
        app.click('[data-action="toggle-theme"]');
        app.click('[data-action="toggle-sidebar"]');
      }
    },
    focus: ["AnalyticsDashboard", "DataRow", "StatCard", "RegionBreakdown"],
  },
  {
    label: "S1 FilterSort (6x sort+region — invalidates 500 rows)",
    comp: "AnalyticsDashboard",
    run(app) {
      app.click('[data-action="sort-latency"]');
      app.click('[data-action="sort-score"]');
      app.click('[data-action="region-us"]');
      app.click('[data-action="region-eu"]');
      app.click('[data-action="region-all"]');
      app.click('[data-action="sort-amount"]');
    },
    focus: ["AnalyticsDashboard", "DataRow", "StatCard", "RegionBreakdown"],
  },
  {
    label: "S2 StatusTick (10x tick — unrelated to 341-node tree)",
    comp: "FileTreeExplorer",
    run(app) {
      for (let i = 0; i < 10; i++) app.click('[data-action="tick"]');
    },
    focus: ["FileTreeExplorer", "StatusBar", "TreeNode"],
  },
  {
    label: "S3 CursorMove (10x cursor — formula values unchanged)",
    comp: "SpreadsheetGrid",
    run(app) {
      for (let i = 0; i < 10; i++) app.click('[data-action="move-cursor"]');
    },
    focus: ["SpreadsheetGrid", "FormulaBar", "SheetRow", "SheetCell"],
  },
  {
    label: "S4 ContextSwitch (10x USD<->EUR — form rules unchanged)",
    comp: "CheckoutValidator",
    run(app) {
      for (let i = 0; i < 10; i++) app.click('[data-action="toggle-currency"]');
    },
    focus: ["CheckoutValidator", "LineItemRow", "InvoiceSummary"],
  },
];

const countReport = {};
for (const sc of COUNT_SCENARIOS) {
  console.log(`\n  ${sc.label}:`);
  countReport[sc.label] = {};
  for (const v of VARIANTS) {
    const c = measureCounts(v, sc.comp, sc.run);
    countReport[sc.label][v.id] = c;
    const summary = sc.focus.map((k) => `${k}=${c[k] || 0}`).join(", ");
    console.log(`    ${v.id.padEnd(16)} ${summary}`);
  }
}

// ============================================================================
// 4. Runtime Performance Benchmarks (warmed-up median of 7 rounds)
// ============================================================================

for (const v of VARIANTS) v.mod.setRenderCounters(null);

function median(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function measureOneSync(fn, iters) {
  if (typeof globalThis.gc === "function") globalThis.gc();
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) fn();
  return (performance.now() - t0) / iters;
}

function runInterleavedSync(getFn, warmupIters, measureIters, rounds = 9) {
  // Warm up all variants first so react/react-dom JIT is fully tiered
  for (const v of VARIANTS) {
    const fn = getFn(v.mod);
    for (let i = 0; i < warmupIters; i++) fn();
  }
  const perVariant = Object.fromEntries(VARIANTS.map((v) => [v.id, []]));
  for (let r = 0; r < rounds; r++) {
    // Rotate starting order each round to cancel thermal/GC ordering bias
    for (let k = 0; k < VARIANTS.length; k++) {
      const v = VARIANTS[(r + k) % VARIANTS.length];
      perVariant[v.id].push(measureOneSync(getFn(v.mod), measureIters));
    }
  }
  return Object.fromEntries(VARIANTS.map((v) => [v.id, median(perVariant[v.id])]));
}

function runInterleavedMounted(compName, stepFn, warmupIters, measureIters, rounds = 9) {
  const apps = {};
  for (const v of VARIANTS) {
    apps[v.id] = mountComp(v.mod[compName]);
    for (let i = 0; i < warmupIters; i++) stepFn(apps[v.id], i);
  }
  const perVariant = Object.fromEntries(VARIANTS.map((v) => [v.id, []]));
  for (let r = 0; r < rounds; r++) {
    for (let k = 0; k < VARIANTS.length; k++) {
      const v = VARIANTS[(r + k) % VARIANTS.length];
      if (typeof globalThis.gc === "function") globalThis.gc();
      const t0 = performance.now();
      for (let i = 0; i < measureIters; i++) stepFn(apps[v.id], i);
      perVariant[v.id].push((performance.now() - t0) / measureIters);
    }
  }
  for (const v of VARIANTS) apps[v.id].unmount();
  return Object.fromEntries(VARIANTS.map((v) => [v.id, median(perVariant[v.id])]));
}

const BENCHMARKS = [
  // Scenario 1: AnalyticsDashboard (500 rows)
  {
    name: "S1-SSR (500 rows renderToString)",
    kind: "cache-miss",
    runAll: () => runInterleavedSync((mod) => () => mod.renderS1(), 5, 10),
  },
  {
    name: "S1-Mount (500 rows createRoot)",
    kind: "mount",
    runAll: () =>
      runInterleavedSync(
        (mod) => () => {
          const app = mountComp(mod.AnalyticsDashboard);
          app.unmount();
        },
        2,
        3,
        7,
      ),
  },
  {
    name: "S1-ChromeToggle (theme+sidebar — CACHE HIT)",
    kind: "cache-hit",
    runAll: () =>
      runInterleavedMounted(
        "AnalyticsDashboard",
        (app, i) => {
          app.click(i % 2 === 0 ? '[data-action="toggle-theme"]' : '[data-action="toggle-sidebar"]');
        },
        6,
        20,
      ),
  },
  {
    name: "S1-FilterSort (sort+region — CACHE MISS)",
    kind: "cache-miss",
    runAll: () => {
      const actions = [
        '[data-action="sort-latency"]',
        '[data-action="sort-score"]',
        '[data-action="region-us"]',
        '[data-action="region-eu"]',
        '[data-action="region-all"]',
        '[data-action="sort-amount"]',
      ];
      return runInterleavedMounted(
        "AnalyticsDashboard",
        (app, i) => app.click(actions[i % actions.length]),
        6,
        12,
      );
    },
  },

  // Scenario 2: FileTreeExplorer (341 nodes, 4 levels deep)
  {
    name: "S2-SSR (341-node tree renderToString)",
    kind: "cache-miss",
    runAll: () => runInterleavedSync((mod) => () => mod.renderS2(), 6, 15),
  },
  {
    name: "S2-Mount (341-node tree createRoot)",
    kind: "mount",
    runAll: () =>
      runInterleavedSync(
        (mod) => () => {
          const app = mountComp(mod.FileTreeExplorer);
          app.unmount();
        },
        2,
        3,
        7,
      ),
  },
  {
    name: "S2-StatusTick (tick — CACHE HIT)",
    kind: "cache-hit",
    runAll: () =>
      runInterleavedMounted("FileTreeExplorer", (app) => app.click('[data-action="tick"]'), 8, 25),
  },
  {
    name: "S2-SearchCollapse (filter+collapse — CACHE MISS)",
    kind: "cache-miss",
    runAll: () => {
      const actions = [
        '[data-action="filter-mod2"]',
        '[data-action="filter-rs"]',
        '[data-action="filter-clear"]',
        '[data-action="collapse-2"]',
        '[data-action="expand-all"]',
      ];
      return runInterleavedMounted(
        "FileTreeExplorer",
        (app, i) => app.click(actions[i % actions.length]),
        5,
        15,
      );
    },
  },

  // Scenario 3: SpreadsheetGrid (300 cells + formula engine)
  {
    name: "S3-SSR (300-cell sheet renderToString)",
    kind: "cache-miss",
    runAll: () => runInterleavedSync((mod) => () => mod.renderS3(), 6, 15),
  },
  {
    name: "S3-Mount (300-cell sheet createRoot)",
    kind: "mount",
    runAll: () =>
      runInterleavedSync(
        (mod) => () => {
          const app = mountComp(mod.SpreadsheetGrid);
          app.unmount();
        },
        2,
        4,
        7,
      ),
  },
  {
    name: "S3-CursorMove (active cell — PARTIAL HIT)",
    kind: "cache-hit",
    runAll: () =>
      runInterleavedMounted("SpreadsheetGrid", (app) => app.click('[data-action="move-cursor"]'), 6, 20),
  },
  {
    name: "S3-Recalc (300-cell formula eval — CACHE MISS)",
    kind: "cache-miss",
    runAll: () =>
      runInterleavedMounted("SpreadsheetGrid", (app) => app.click('[data-action="recalc"]'), 6, 15),
  },

  // Scenario 4: CheckoutValidator (rules + Context)
  {
    name: "S4-SSR (checkout form renderToString)",
    kind: "cache-miss",
    runAll: () => runInterleavedSync((mod) => () => mod.renderS4(), 25, 80),
  },
  {
    name: "S4-EditField (coupon/qty/country — CACHE MISS)",
    kind: "cache-miss",
    runAll: () => {
      const actions = [
        '[data-action="cycle-coupon"]',
        '[data-action="toggle-express"]',
        '[data-action="cycle-country"]',
        '[data-action="bump-item-0"]',
      ];
      return runInterleavedMounted(
        "CheckoutValidator",
        (app, i) => app.click(actions[i % actions.length]),
        15,
        40,
      );
    },
  },
  {
    name: "S4-ContextSwitch (USD<->EUR — CONTEXT)",
    kind: "context",
    runAll: () =>
      runInterleavedMounted(
        "CheckoutValidator",
        (app) => app.click('[data-action="toggle-currency"]'),
        15,
        40,
      ),
  },
];

console.log("\n=== 4. RUNTIME PERFORMANCE (interleaved + --expose-gc, ms/op, lower is faster) ===");
console.log(
  "  " +
    "Benchmark".padEnd(50) +
    "plain".padStart(9) +
    "rc-1.0".padStart(9) +
    "mires".padStart(9) +
    "m-memo".padStart(9) +
    "  mires/rc  memo/rc",
);
console.log("  " + "-".repeat(104));

const results = [];
for (const b of BENCHMARKS) {
  const ms = b.runAll();
  const row = { name: b.name, kind: b.kind, ms };
  const rc = row.ms["react-compiler"];
  const rMires = row.ms["mires-speed"] / rc;
  const rMemo = row.ms["mires-memo"] / rc;
  console.log(
    "  " +
      b.name.padEnd(50) +
      row.ms["plain-react"].toFixed(3).padStart(9) +
      rc.toFixed(3).padStart(9) +
      row.ms["mires-speed"].toFixed(3).padStart(9) +
      row.ms["mires-memo"].toFixed(3).padStart(9) +
      `  ${rMires.toFixed(2).padStart(6)}x   ${rMemo.toFixed(2).padStart(6)}x`,
  );
  results.push(row);
}

fs.writeFileSync(
  path.join(distDir, "results.json"),
  JSON.stringify({ sizes: sizeRows, counts: countReport, benchmarks: results }, null, 2),
);
console.log(`\nWrote detailed results to ${path.join(distDir, "results.json")}`);
