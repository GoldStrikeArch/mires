import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Window } from "happy-dom";
import { balancedOrders, summarize, mulberry32 } from "../library-matrix/tools/lib/protocol.mjs";
import { minify } from "terser";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(__dirname, "dist");

// React selects its build and checks for a DOM when imported.
process.env.NODE_ENV = "production";
const { default: React } = await import("react");
const { renderToString } = await import("react-dom/server");
const renderReact = (component) => renderToString(React.createElement(component));

const CHECKED = [
  { id: "plain-react", file: path.join(distDir, "plain-react.mjs") },
  { id: "react-compiler", file: path.join(distDir, "react-compiler.mjs") },
  ...["speed", "memo", "size"].map(profile => ({
    id: "mires-" + profile,
    file: path.join(distDir, "mires-" + profile, "react_compiler_bench_rust.mjs"),
  })),
];
const checkOnly = process.argv.includes("--check");
const VARIANTS = CHECKED.filter(v => v.id !== "mires-size");
const seed = 17;
const order = balancedOrders(VARIANTS.length, 8, mulberry32(seed));

async function loadVariants(phase) {
  for (const variant of CHECKED) {
    const url = pathToFileURL(variant.file);
    url.searchParams.set("phase", phase);
    variant.mod = await import(url.href);
    variant.mod.setRenderCounters(null);
  }
}

// ============================================================================
// 1. Bundle Size Breakdown (raw, terser-min, gzip)
// ============================================================================

console.log("\n=== 1. BUNDLE SIZE COMPARISON (all 4 scenarios combined) ===");
const sizeRows = [];
for (const entry of CHECKED) {
  const raw = fs.readFileSync(entry.file, "utf8");
  const min = await minify(raw, { module: true, compress: true, mangle: true });
  const rawB = Buffer.byteLength(raw, "utf8");
  const minB = Buffer.byteLength(min.code, "utf8");
  const gzRawB = zlib.gzipSync(raw).length;
  const gzMinB = zlib.gzipSync(min.code).length;
  sizeRows.push({
    id: entry.id, file: path.relative(distDir, entry.file),
    sha256: createHash("sha256").update(raw).digest("hex"),
    rawB, minB, gzRawB, gzMinB,
  });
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

function checkEqual(expected, actual, label) {
  if (expected === actual) return;
  let i = 0;
  while (i < expected.length && expected[i] === actual[i]) i++;
  const excerpt = (text) => JSON.stringify(text.slice(Math.max(0, i - 40), i + 80));
  throw Error(`${label} differs at ${i}: expected ${excerpt(expected)}, got ${excerpt(actual)}`);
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
      '[data-action="sort-score"]',
      '[data-action="region-us"]',
      '[data-action="region-eu"]',
      '[data-action="region-all"]',
      '[data-action="sort-amount"]',
      '[data-action="query-ai"]',
      '[data-select-id]',
      '[data-action="query-clear"]',
    ],
  },
  {
    name: "S2 FileTreeExplorer",
    comp: "FileTreeExplorer",
    steps: [
      '[data-action="tick"]',
      '[data-action="filter-mod2"]',
      '[data-action="filter-rs"]',
      '[data-action="filter-clear"]',
      '[data-action="collapse-2"]',
      '[data-action="expand-all"]',
      '[data-toggle-node="2"]',
      '[data-toggle-node="2"]',
    ],
  },
  {
    name: "S3 SpreadsheetGrid",
    comp: "SpreadsheetGrid",
    steps: [
      '[data-action="move-cursor"]',
      '[data-action="recalc"]',
      '[data-cell-id="299"]',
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
      '[data-inc-sku="EDGE-2"]',
      '[data-action="cycle-coupon"]',
      '[data-action="cycle-country"]',
    ],
  },
];

// DOM capability is cached at module scope. Server and client must load independent modules.
await loadVariants("server");
for (const [index, { name, comp }] of INTERACTION_SCRIPTS.entries()) {
  const render = "renderS" + (index + 1);
  const html = renderReact(CHECKED[0].mod[comp]);
  for (const { id, mod } of CHECKED) {
    checkEqual(html, renderReact(mod[comp]), name + " React DOM SSR " + id);
    checkEqual(html, mod[render](), name + " exported SSR " + id);
  }
  console.log(`  [PASS] ${name} both SSR paths`);
}

const serverResults = checkOnly ? [] : [
  ...ssrBenchmarks(1, 5, 10),
  ...ssrBenchmarks(2, 6, 15),
  ...ssrBenchmarks(3, 6, 15),
  ...ssrBenchmarks(4, 25, 80),
].map(({ name, kind, runAll }) => ({ name, kind, ...runAll() }));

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

const { createRoot } = await import("react-dom/client");
const { flushSync } = await import("react-dom");

await loadVariants("client");
for (const { name, comp, steps } of INTERACTION_SCRIPTS) {
  const expected = [];
  for (const variant of CHECKED) {
    const mod = variant.mod;
    const app = mountComp(mod[comp]);
    try {
      for (const [i, selector] of [null, ...steps].entries()) {
        if (selector) app.click(selector);
        const snapshot = app.container.innerHTML;
        if (variant === CHECKED[0]) expected.push(snapshot);
        else checkEqual(expected[i], snapshot, `${name} ${variant.id} step ${i} ${selector ?? "mount"}`);
      }
    } finally {
      app.unmount();
    }
  }
  console.log(`  [PASS] ${name} mount and each of ${steps.length} clicks`);
}

if (checkOnly) process.exit(0);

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
// 4. Runtime Performance Benchmarks (two balanced blocks)
// ============================================================================

for (const v of VARIANTS) v.mod.setRenderCounters(null);

function measure(getFn, warmupIters, measureIters) {
  const samples = Object.fromEntries(VARIANTS.map(v => [v.id, []]));
  const operations = VARIANTS.map(v => getFn(v));
  for (const fn of operations) {
    for (let i = 0; i < warmupIters; i++) fn(i);
  }
  for (const round of order) {
    for (const index of round) {
      const fn = operations[index];
      globalThis.gc?.();
      const start = performance.now();
      for (let i = 0; i < measureIters; i++) fn(i);
      const elapsed = performance.now() - start;
      samples[VARIANTS[index].id].push(elapsed / measureIters);
    }
  }
  const ms = Object.fromEntries(Object.entries(samples).map(([id, values]) => [id, summarize(values).p50]));
  return { ms, samples, warmupIters, measureIters };
}

function runInterleavedSync(getFn, warmupIters, measureIters) {
  return measure(v => getFn(v.mod), warmupIters, measureIters);
}

function runInterleavedMounted(compName, stepFn, warmupIters, measureIters) {
  const apps = new Map();
  try {
    const result = measure(v => {
      const app = mountComp(v.mod[compName]);
      apps.set(v.id, app);
      return i => stepFn(app, i);
    }, warmupIters, measureIters);
    const expected = apps.get("plain-react").container.innerHTML;
    for (const [id, app] of apps) checkEqual(expected, app.container.innerHTML, compName + " after timing " + id);
    return result;
  } finally {
    for (const app of apps.values()) app.unmount();
  }
}

function ssrBenchmarks(index, warmup, iterations) {
  const { name, comp } = INTERACTION_SCRIPTS[index - 1];
  const expected = renderReact(CHECKED[0].mod[comp]);
  return ["React DOM", "exported renderer"].map(renderer => ({
    name: `${name} SSR (${renderer})`,
    kind: "ssr",
    runAll() {
      const last = new Map();
      const result = runInterleavedSync(mod => {
        const render = renderer === "React DOM" ? () => renderReact(mod[comp]) : mod["renderS" + index];
        return () => last.set(mod, render());
      }, warmup, iterations);
      for (const v of VARIANTS) checkEqual(expected, last.get(v.mod), name + " after timing " + v.id);
      return result;
    },
  }));
}

const BENCHMARKS = [
  // Scenario 1: AnalyticsDashboard (500 rows)
  {
    name: "S1-Mount+Unmount (500 rows)",
    kind: "mount",
    runAll: () =>
      runInterleavedSync(
        (mod) => () => {
          const app = mountComp(mod.AnalyticsDashboard);
          app.unmount();
        },
        2,
        3,
      ),
  },
  {
    name: "S1-ChromeToggle (theme+sidebar)",
    kind: "update",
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
    name: "S1-FilterSort (sort+region)",
    kind: "update",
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
    name: "S2-Mount+Unmount (341-node tree)",
    kind: "mount",
    runAll: () =>
      runInterleavedSync(
        (mod) => () => {
          const app = mountComp(mod.FileTreeExplorer);
          app.unmount();
        },
        2,
        3,
      ),
  },
  {
    name: "S2-StatusTick (tick)",
    kind: "update",
    runAll: () =>
      runInterleavedMounted("FileTreeExplorer", (app) => app.click('[data-action="tick"]'), 8, 25),
  },
  {
    name: "S2-SearchCollapse (filter+collapse)",
    kind: "update",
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
    name: "S3-Mount+Unmount (300-cell sheet)",
    kind: "mount",
    runAll: () =>
      runInterleavedSync(
        (mod) => () => {
          const app = mountComp(mod.SpreadsheetGrid);
          app.unmount();
        },
        2,
        4,
      ),
  },
  {
    name: "S3-CursorMove (active cell)",
    kind: "update",
    runAll: () =>
      runInterleavedMounted("SpreadsheetGrid", (app) => app.click('[data-action="move-cursor"]'), 6, 20),
  },
  {
    name: "S3-Recalc (300-cell formula eval)",
    kind: "update",
    runAll: () =>
      runInterleavedMounted("SpreadsheetGrid", (app) => app.click('[data-action="recalc"]'), 6, 15),
  },

  // Scenario 4: CheckoutValidator (rules + Context)
  {
    name: "S4-EditField (coupon/qty/country)",
    kind: "update",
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
    name: "S4-ContextSwitch (USD<->EUR)",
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

console.log("\n=== 4. RUNTIME PERFORMANCE (production, balanced order, ms/op, lower is faster) ===");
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

const results = [...serverResults, ...BENCHMARKS.map(({ name, kind, runAll }) => ({ name, kind, ...runAll() }))];
for (const row of results) {
  const rc = row.ms["react-compiler"];
  const rMires = row.ms["mires-speed"] / rc;
  const rMemo = row.ms["mires-memo"] / rc;
  console.log(
    "  " +
      row.name.padEnd(50) +
      row.ms["plain-react"].toFixed(3).padStart(9) +
      rc.toFixed(3).padStart(9) +
      row.ms["mires-speed"].toFixed(3).padStart(9) +
      row.ms["mires-memo"].toFixed(3).padStart(9) +
      `  ${rMires.toFixed(2).padStart(6)}x   ${rMemo.toFixed(2).padStart(6)}x`,
  );
}

fs.writeFileSync(
  path.join(distDir, "results.json"),
  JSON.stringify({
    node: process.version, react: React.version, mode: process.env.NODE_ENV,
    gc: !!globalThis.gc, seed, order: order.map(round => round.map(i => VARIANTS[i].id)),
    sizes: sizeRows, counts: countReport, benchmarks: results,
  }, null, 2),
);
console.log(`\nWrote detailed results to ${path.join(distDir, "results.json")}`);
