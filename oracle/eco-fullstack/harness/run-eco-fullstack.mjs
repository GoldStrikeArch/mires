#!/usr/bin/env node
// Cross-engine (Node / Bun / Deno) zero-network benchmark harness for `eco-fullstack`.
// Exercises all four Mires ecosystem crates (`mires-react`, `mires-react-macro`, `mires-web`,
// `mires-bindgen`) with deterministic 32-bit FNV-1a verification across SSR, interactive client
// mounting/events, DOM/Storage host calls, and generated TypeScript bindings.

import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";

const [entryPathArg, warmupStr = "3", samplesStr = "9", batchStr = "25"] = process.argv.slice(2);
if (!entryPathArg) {
  throw new Error(
    "Usage: run-eco-fullstack.mjs <entryPath> <warmup> <samples> <batch>",
  );
}

const entryPath = path.resolve(entryPathArg);
const warmup = Number(warmupStr);
const samples = Number(samplesStr);
const batch = Number(batchStr);

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const hostRuntimeDir = path.resolve(__dirname, "..", "host", "react-runtime");
const entryDir = path.dirname(entryPath);
const siblingNodeModules = path.join(entryDir, "node_modules");

// Ensure zero-network sibling `node_modules` resolves react, react-dom, and metrics-kit in
// Node, Bun, and Deno (`--node-modules-dir=manual`). When already staged (e.g. by Node or the
// runner), perform zero filesystem writes so Deno `--allow-read` runs cleanly.
if (!fs.existsSync(siblingNodeModules)) {
  try {
    fs.symlinkSync(hostRuntimeDir, siblingNodeModules, "dir");
  } catch (symlinkErr) {
    try {
      fs.cpSync(hostRuntimeDir, siblingNodeModules, { recursive: true });
    } catch {
      throw new Error(
        `Missing ${siblingNodeModules} and unable to stage from ${hostRuntimeDir}: ${symlinkErr.message}`,
      );
    }
  }
}

// Install minimal deterministic DOM / Window / Storage host shims for `mires-web`.
function createMockElement(tagName) {
  const upperTag = String(tagName).toUpperCase();
  const attrs = new Map();
  let text = "";
  const el = {
    nodeType: 1,
    tagName: upperTag,
    nodeName: upperTag,
    children: [],
    setAttribute(name, value) {
      attrs.set(String(name), String(value));
    },
    getAttribute(name) {
      const key = String(name);
      return attrs.has(key) ? attrs.get(key) : null;
    },
    removeAttribute(name) {
      attrs.delete(String(name));
    },
    hasAttribute(name) {
      return attrs.has(String(name));
    },
    appendChild(child) {
      el.children.push(child);
      return child;
    },
    get textContent() {
      return text;
    },
    set textContent(value) {
      text = value === null || value === undefined ? "" : String(value);
    },
    _attrs: attrs,
  };
  return el;
}

function createMockStorage() {
  const store = new Map();
  return {
    get length() {
      return store.size;
    },
    key(index) {
      const keys = Array.from(store.keys());
      return index >= 0 && index < keys.length ? keys[index] : null;
    },
    getItem(key) {
      const k = String(key);
      return store.has(k) ? store.get(k) : null;
    },
    setItem(key, value) {
      store.set(String(key), String(value));
    },
    removeItem(key) {
      store.delete(String(key));
    },
    clear() {
      store.clear();
    },
  };
}

const mockStorage = createMockStorage();
const mockDocument = {
  title: "Mires Eco Fullstack",
  createElement(tag) {
    return createMockElement(tag);
  },
};
const mockWindow = {
  innerWidth: 1280,
  innerHeight: 720,
  devicePixelRatio: 2,
  document: mockDocument,
  localStorage: mockStorage,
};

Object.defineProperty(globalThis, "localStorage", {
  value: mockStorage,
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, "document", {
  value: mockDocument,
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, "window", {
  value: mockWindow,
  configurable: true,
  writable: true,
});

const mod = await import(pathToFileURL(entryPath).href);
for (const fnName of ["renderDashboardSsr", "mountDashboard", "runWebAndBindgenPipeline"]) {
  if (typeof mod[fnName] !== "function") {
    throw new Error(
      `Expected export '${fnName}' from ${entryPath}; got: ${Object.keys(mod).join(", ")}`,
    );
  }
}

const enc = new TextEncoder();

function fnv1aStr(h, str) {
  const bytes = enc.encode(String(str));
  for (let i = 0; i < bytes.length; i += 1) {
    h = Math.imul((h ^ bytes[i]) >>> 0, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function fnv1aNum(h, num) {
  const n = Number(num);
  return fnv1aStr(h, Number.isFinite(n) ? String(n) : "NaN");
}

function findAll(node, predicate, out = []) {
  if (!node) return out;
  if (node.kind === "element" && predicate(node)) {
    out.push(node);
  }
  if (Array.isArray(node.children)) {
    for (let i = 0; i < node.children.length; i += 1) {
      findAll(node.children[i], predicate, out);
    }
  }
  return out;
}

function byTestId(container, testId) {
  const matches = findAll(container, (n) => n.props && n.props["data-testid"] === testId);
  if (matches.length !== 1) {
    throw new Error(`Expected 1 node with data-testid="${testId}", found ${matches.length}`);
  }
  return matches[0];
}

function textContentOf(node) {
  if (!node) return "";
  if (node.kind === "text") return node.text;
  if (Array.isArray(node.children)) {
    let out = "";
    for (let i = 0; i < node.children.length; i += 1) {
      out += textContentOf(node.children[i]);
    }
    return out;
  }
  return "";
}

function makeSyntheticEvent(overrides = {}) {
  let defaultPrevented = false;
  let propagationStopped = false;
  return {
    target: {},
    currentTarget: {},
    preventDefault() {
      defaultPrevented = true;
    },
    stopPropagation() {
      propagationStopped = true;
    },
    get defaultPrevented() {
      return defaultPrevented;
    },
    get propagationStopped() {
      return propagationStopped;
    },
    ...overrides,
  };
}

function fireEvent(container, node, propName, event = makeSyntheticEvent()) {
  const handler = node.props?.[propName];
  if (typeof handler !== "function") {
    throw new Error(
      `Expected ${propName} handler on <${node.tag} data-testid="${node.props?.["data-testid"]}">`,
    );
  }
  const batchFn = container.__miresBatch;
  if (typeof batchFn === "function") {
    batchFn(() => handler(event));
  } else {
    handler(event);
  }
  return event;
}

function serializeVdom(nodes) {
  if (!Array.isArray(nodes)) return "";
  let out = "";
  for (let i = 0; i < nodes.length; i += 1) {
    const n = nodes[i];
    if (n.kind === "text") {
      out += n.text;
      continue;
    }
    const keys = Object.keys(n.props ?? {}).sort();
    let attrs = "";
    for (let j = 0; j < keys.length; j += 1) {
      const k = keys[j];
      const v = n.props[k];
      if (k === "children" || k === "key" || k === "ref" || typeof v === "function" || v == null) {
        continue;
      }
      attrs += ` ${k}=${String(v)}`;
    }
    out += `<${n.tag}${attrs}>${serializeVdom(n.children)}</${n.tag}>`;
  }
  return out;
}

let verifiedOnce = false;

function ecoOnce() {
  let h = 0x811c9dc5 >>> 0;

  // (a) React SSR (16 rows): #[component], rsx!, fragments, conditional rendering, attribute normalization.
  const ssrHtml = mod.renderDashboardSsr(16);
  if (!verifiedOnce) {
    if (
      !ssrHtml.includes('data-testid="eco-dashboard"') ||
      !ssrHtml.includes('data-testid="task-row-16"') ||
      !ssrHtml.includes('class="task-row is-done"') ||
      !ssrHtml.includes('aria-checked="true"') ||
      !ssrHtml.includes('for="task-draft-input"')
    ) {
      throw new Error(`Unexpected SSR HTML structure: ${ssrHtml.slice(0, 400)}`);
    }
  }
  h = fnv1aStr(h, ssrHtml);

  // (b) Interactive React client mount + 4 state-mutating events.
  const rootEl = mockDocument.createElement("div");
  const root = mod.mountDashboard(rootEl);

  // Event 1: Add a task via controlled input + form submit (preventDefault).
  fireEvent(
    rootEl,
    byTestId(rootEl, "task-input"),
    "onChange",
    makeSyntheticEvent({ target: { value: "Verify cross-engine parity" } }),
  );
  const submitEv = fireEvent(rootEl, byTestId(rootEl, "task-form"), "onSubmit");
  if (!verifiedOnce && !submitEv.defaultPrevented) {
    throw new Error("Expected form onSubmit to call preventDefault()");
  }

  // Event 2: Toggle two keyed TaskRow checkboxes via Callback<u32>.
  fireEvent(rootEl, byTestId(rootEl, "task-toggle-2"), "onChange");
  fireEvent(rootEl, byTestId(rootEl, "task-toggle-5"), "onChange");

  // Event 3: Increment counter twice (exercising use_state + use_memo + use_ref).
  fireEvent(rootEl, byTestId(rootEl, "counter-inc"), "onClick");
  fireEvent(rootEl, byTestId(rootEl, "counter-inc"), "onClick");

  // Event 4: Switch filter to Done.
  fireEvent(rootEl, byTestId(rootEl, "filter-done"), "onClick");

  if (!verifiedOnce) {
    const counterVal = textContentOf(byTestId(rootEl, "counter-value"));
    const boostedVal = textContentOf(byTestId(rootEl, "counter-boosted"));
    const rendersVal = textContentOf(byTestId(rootEl, "dashboard-renders"));
    if (counterVal !== "2" || boostedVal !== "13" || Number(rendersVal) < 6) {
      throw new Error(
        `Unexpected interactive React state: counter=${counterVal}, boosted=${boostedVal}, renders=${rendersVal}`,
      );
    }
    byTestId(rootEl, "task-row-5");
  }

  const clientTree = serializeVdom(rootEl.children);
  h = fnv1aStr(h, clientTree);
  root.unmount();

  // (c) mires-web + mires-bindgen pipeline.
  mockStorage.clear();
  const hostEl = mockDocument.createElement("section");
  const report = mod.runWebAndBindgenPipeline(hostEl);
  if (!verifiedOnce) {
    if (
      report.viewportWidth !== 1280 ||
      report.createdTag !== "ARTICLE" ||
      report.createdRole !== "telemetry-card" ||
      report.createdText !== "Mires Web DOM active" ||
      report.storedValue !== "bucket=prod-telemetry;w=1280" ||
      report.hostLastMetric !== "ffi=9.5" ||
      report.recorderName !== "fullstack-recorder" ||
      report.recorderVersion !== "2.4.0-kit" ||
      report.defaultBucket !== "prod-telemetry" ||
      report.sampleCount !== 3 ||
      report.recordTotal !== 6 ||
      report.firstTag !== "eco:prod-telemetry:ssr" ||
      (report.missingTag !== undefined && report.missingTag !== null) ||
      report.badge !== "ECO[react/web/bindgen]" ||
      report.callbackSum !== 40 ||
      hostEl.children.length !== 1
    ) {
      throw new Error(`Unexpected EcosystemReport: ${JSON.stringify(report)}`);
    }
    verifiedOnce = true;
  }

  h = fnv1aNum(h, report.viewportWidth);
  h = fnv1aStr(h, report.createdTag);
  h = fnv1aStr(h, report.createdRole);
  h = fnv1aStr(h, report.createdText);
  h = fnv1aStr(h, report.storedValue);
  h = fnv1aStr(h, report.hostLastMetric);
  h = fnv1aStr(h, report.recorderName);
  h = fnv1aStr(h, report.recorderVersion);
  h = fnv1aStr(h, report.defaultBucket);
  h = fnv1aNum(h, report.sampleCount);
  h = fnv1aNum(h, report.recordTotal);
  h = fnv1aStr(h, report.firstTag ?? "null");
  h = fnv1aStr(h, report.missingTag ?? "null");
  h = fnv1aStr(h, report.badge);
  h = fnv1aNum(h, report.callbackSum);
  h = fnv1aNum(h, report.weightedScore);
  h = fnv1aNum(h, hostEl.children.length);
  h = fnv1aStr(h, hostEl.getAttribute("data-last-metric") ?? "");
  return h >>> 0;
}

function runIters(n) {
  let acc = 0;
  for (let i = 0; i < n; i += 1) {
    acc = (acc + ((ecoOnce() ^ i) >>> 0)) >>> 0;
  }
  return acc >>> 0;
}

const checksum = ecoOnce();
for (let i = 0; i < warmup; i += 1) {
  runIters(batch);
}
let batchChecksum = 0;
const perIter = [];
for (let i = 0; i < samples; i += 1) {
  const t0 = performance.now();
  batchChecksum = runIters(batch);
  const elapsed = performance.now() - t0;
  perIter.push(elapsed / batch);
}
perIter.sort((a, b) => a - b);
const pct = (p) => perIter[Math.min(perIter.length - 1, Math.round((perIter.length - 1) * p))];
const median_ms = pct(0.5);
const p95_ms = pct(0.95);
const ops_per_sec = median_ms > 0 ? 1000 / median_ms : 0;
console.log(
  JSON.stringify({
    checksum,
    batch_checksum: batchChecksum,
    batch_iters: batch,
    median_ms,
    p95_ms,
    ops_per_sec,
  }),
);
