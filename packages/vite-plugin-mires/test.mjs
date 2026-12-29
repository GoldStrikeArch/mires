import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import defaultMiresPlugin, {
  extractErrorLocation,
  extractMiresComponentFactories,
  extractReactComponentExports,
  miresPlugin,
  renderVirtualDtsShim,
  runCargoMiresBuild,
  wrapWithReactRefresh,
} from "./index.mjs";
import {
  computeNonComponentExportFingerprints,
  extractModuleExports,
  nonComponentFingerprintsEqual,
} from "../unplugin-mires/react-refresh.mjs";

function createFixtureDir(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-test-"));
  t.after(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  const srcDir = path.join(root, "src");
  const outDir = path.join(root, "dist");
  fs.mkdirSync(srcDir, { recursive: true });
  fs.mkdirSync(outDir, { recursive: true });

  const cargoToml = path.join(root, "Cargo.toml");
  const libRs = path.join(srcDir, "lib.rs");
  fs.writeFileSync(cargoToml, '[package]\nname = "demo"\nversion = "0.1.0"\n');
  fs.writeFileSync(libRs, "pub fn answer() -> i32 { 42 }\n");

  const entryPath = path.join(outDir, "demo.mjs");
  const entryMapPath = path.join(outDir, "demo.mjs.map");
  const entryDtsPath = path.join(outDir, "demo.d.mts");
  const counterPath = path.join(outDir, "counter.mjs");
  const counterMapPath = path.join(outDir, "counter.mjs.map");
  const counterDtsPath = path.join(outDir, "counter.d.mts");
  const sharedPath = path.join(outDir, "shared.mjs");
  const sharedMapPath = path.join(outDir, "shared.mjs.map");
  const runtimePath = path.join(outDir, "shim.mjs");

  const entryMap = {
    version: 3,
    file: "demo.mjs",
    sources: ["src/lib.rs"],
    names: ["answer"],
    mappings: "AAAA,SAAS",
  };
  const counterMap = {
    version: 3,
    file: "counter.mjs",
    sources: ["src/lib.rs"],
    names: ["mountCounter"],
    mappings: "AACA,SAAS",
  };
  const sharedMap = {
    version: 3,
    file: "shared.mjs",
    sources: ["src/lib.rs"],
    names: ["sharedHelper"],
    mappings: "AAEA",
  };

  fs.writeFileSync(
    entryPath,
    [
      'import { createSignal } from "solid-js";',
      'import { helper } from "./shared.mjs";',
      'const literal = "//# sourceMappingURL=keep_me_in_string.map";',
      "export function answer() { return createSignal(helper() + literal.length); }",
      "//# sourceMappingURL=demo.mjs.map",
      "",
    ].join("\n")
  );
  fs.writeFileSync(entryMapPath, JSON.stringify(entryMap));
  fs.writeFileSync(entryDtsPath, "export declare function answer(): unknown;\n");

  fs.writeFileSync(
    counterPath,
    [
      'import { helper } from "./shared.mjs";',
      "export function mountCounter() { return helper(); }",
      "//# sourceMappingURL=counter.mjs.map",
    ].join("\n")
  );
  fs.writeFileSync(counterMapPath, JSON.stringify(counterMap));
  fs.writeFileSync(counterDtsPath, "export declare function mountCounter(): number;\n");

  fs.writeFileSync(
    sharedPath,
    ["export function helper() { return 42; }", "//# sourceMappingURL=shared.mjs.map\n"].join("\n")
  );
  fs.writeFileSync(sharedMapPath, JSON.stringify(sharedMap));
  fs.writeFileSync(runtimePath, "export const __rt = {};\n");

  const report = {
    schema: 2,
    package: "demo",
    profile: "dev",
    format: "esm",
    runtime: "external",
    out_dir: outDir,
    program: entryPath,
    source_map: entryMapPath,
    dts: entryDtsPath,
    runtime_file: runtimePath,
    package_json: null,
    manifest_path: path.join(outDir, "demo.artifacts.json"),
    manifest: {
      artifacts: {
        "demo.mjs": { source_map: "demo.mjs.map", declarations: "demo.d.mts" },
        "counter.mjs": { source_map: "counter.mjs.map", declarations: "counter.d.mts" },
        "shared.mjs": { source_map: "shared.mjs.map" },
      },
      entries: {
        counter: { program: "counter.mjs", kind: "entry" },
      },
    },
    chunks: [
      {
        name: "counter",
        kind: "entry",
        path: counterPath,
        source_map: counterMapPath,
        dts: counterDtsPath,
        sha256: "a".repeat(64),
        bytes: 128,
      },
    ],
    external_imports: ["solid-js", "react"],
    dep_files: [cargoToml, srcDir, libRs],
    elapsed_secs: 0.12,
  };

  return {
    root,
    srcDir,
    outDir,
    cargoToml,
    libRs,
    entryPath,
    entryMap,
    counterPath,
    counterMap,
    sharedPath,
    sharedMap,
    runtimePath,
    report,
  };
}

test("default export and named export reference the same factory", () => {
  assert.strictEqual(defaultMiresPlugin, miresPlugin);
  const plugin = miresPlugin();
  assert.equal(plugin.name, "vite-plugin-mires");
});

test("buildStart runs cargo-mires JSON build, registers dep_files, resolves virtual IDs and external imports", async (t) => {
  const fx = createFixtureDir(t);
  const invocations = [];
  const watchedFiles = [];

  const plugin = miresPlugin({
    crateDir: fx.root,
    package: "demo",
    outDir: fx.outDir,
    cfgs: ["client_hydration"],
    extraArgs: ["--runtime", "external"],
    execBuild: async (inv) => {
      invocations.push(inv);
      return JSON.stringify(fx.report);
    },
  });

  plugin.configResolved({ command: "serve" });
  await plugin.buildStart.call({
    addWatchFile(file) {
      watchedFiles.push(file);
    },
  });

  assert.equal(invocations.length, 1);
  assert.equal(invocations[0].profile, "dev");
  assert.equal(invocations[0].cwd, fx.root);
  assert.ok(invocations[0].args.includes("--message-format"));
  assert.ok(invocations[0].args.includes("json"));
  assert.ok(invocations[0].args.includes("--package"));
  assert.ok(invocations[0].args.includes("demo"));
  assert.ok(invocations[0].args.includes("--cfg"));
  assert.ok(invocations[0].args.includes("client_hydration"));
  assert.ok(invocations[0].args.includes("--dts"));
  assert.ok(invocations[0].args.includes("--source-map"));

  // Every dep_file reported by cargo-mires is registered with Rollup/Vite watch mode.
  assert.deepEqual(watchedFiles, fx.report.dep_files);

  // Virtual entry & chunk resolution.
  assert.equal(await plugin.resolveId("virtual:mires"), fx.entryPath);
  assert.equal(await plugin.resolveId("virtual:mires/counter"), fx.counterPath);

  // Local relative imports from emitted chunks resolve to tracked artifacts.
  assert.equal(await plugin.resolveId("./shared.mjs", fx.counterPath), fx.sharedPath);

  // External npm specifiers are left untouched (return null) so Vite resolves from node_modules.
  assert.equal(await plugin.resolveId("solid-js", fx.entryPath), null);
  assert.equal(await plugin.resolveId("react", fx.entryPath), null);
  assert.equal(await plugin.resolveId("./unrelated.ts", "/some/app/main.ts"), null);

  // Unknown chunk throws a helpful diagnostic listing available chunks.
  await assert.rejects(
    () => plugin.resolveId("virtual:mires/missing"),
    /unknown chunk "missing".*available chunks: counter/
  );
});

test("load reads entry, chunks, shared artifacts, and runtime shim while composing Rust source maps", async (t) => {
  const fx = createFixtureDir(t);
  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => fx.report,
  });

  await plugin.buildStart.call({});

  // Entry module: strips trailing //# sourceMappingURL= without disturbing string literals.
  const loadedEntry = await plugin.load(`${fx.entryPath}?import`);
  assert.ok(loadedEntry, "entry should be loaded");
  assert.ok(loadedEntry.code.includes('const literal = "//# sourceMappingURL=keep_me_in_string.map";'));
  assert.ok(!loadedEntry.code.trimEnd().endsWith("//# sourceMappingURL=demo.mjs.map"));
  assert.deepEqual(loadedEntry.map, fx.entryMap);

  // Code-split chunk module.
  const loadedChunk = await plugin.load(fx.counterPath);
  assert.ok(loadedChunk, "chunk should be loaded");
  assert.ok(loadedChunk.code.includes("export function mountCounter()"));
  assert.ok(!loadedChunk.code.includes("//# sourceMappingURL=counter.mjs.map"));
  assert.deepEqual(loadedChunk.map, fx.counterMap);

  // Extra manifest artifact (shared.mjs).
  const loadedShared = await plugin.load(fx.sharedPath);
  assert.ok(loadedShared, "shared chunk should be loaded");
  assert.deepEqual(loadedShared.map, fx.sharedMap);

  // External runtime shim (no .map file -> map: null).
  const loadedShim = await plugin.load(fx.runtimePath);
  assert.ok(loadedShim, "runtime shim should be loaded");
  assert.equal(loadedShim.code, "export const __rt = {};\n");
  assert.equal(loadedShim.map, null);

  // Unrelated file is ignored.
  assert.equal(await plugin.load(path.join(fx.root, "other.js")), null);
});

test("configResolved selects dev for serve, release-speed for build, and respects pinned profile", async (t) => {
  const fx = createFixtureDir(t);

  const seenAuto = [];
  const autoPlugin = miresPlugin({
    crateDir: fx.root,
    emitDts: false,
    sourceMap: false,
    execBuild: async (inv) => {
      seenAuto.push({ profile: inv.profile, args: inv.args });
      return fx.report;
    },
  });

  autoPlugin.configResolved({ command: "serve" });
  await autoPlugin.buildStart.call({});
  autoPlugin.configResolved({ command: "build" });
  await autoPlugin.buildStart.call({});

  assert.equal(seenAuto[0].profile, "dev");
  assert.equal(seenAuto[1].profile, "release-speed");
  assert.ok(seenAuto[0].args.includes("--no-dts"));
  assert.ok(seenAuto[0].args.includes("--no-source-map"));

  const seenPinned = [];
  const pinnedPlugin = miresPlugin({
    crateDir: fx.root,
    profile: "release-size",
    execBuild: async (inv) => {
      seenPinned.push(inv.profile);
      return fx.report;
    },
  });

  pinnedPlugin.configResolved({ command: "serve" });
  await pinnedPlugin.buildStart.call({});
  pinnedPlugin.configResolved({ command: "build" });
  await pinnedPlugin.buildStart.call({});

  assert.deepEqual(seenPinned, ["release-size", "release-size"]);
});

test("configureServer watches dep_files, debounces edits, rebuilds, invalidates modules, and triggers full-reload", async (t) => {
  const fx = createFixtureDir(t);
  let buildCount = 0;

  const plugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 15,
    execBuild: async () => {
      buildCount += 1;
      return fx.report;
    },
  });

  const watcher = new EventEmitter();
  const addedWatchPaths = [];
  watcher.add = (paths) => {
    if (Array.isArray(paths)) {
      addedWatchPaths.push(...paths);
    } else {
      addedWatchPaths.push(paths);
    }
  };

  const modules = new Map([
    [fx.entryPath, { id: fx.entryPath, file: fx.entryPath }],
    [fx.counterPath, { id: fx.counterPath, file: fx.counterPath }],
    ["virtual:mires", { id: "virtual:mires" }],
  ]);
  const invalidatedIds = [];
  const wsPayloads = [];
  const httpServer = new EventEmitter();

  const server = {
    watcher,
    httpServer,
    moduleGraph: {
      getModuleById(id) {
        return modules.get(id);
      },
      getModulesByFile(file) {
        const mod = modules.get(file);
        return mod ? new Set([mod]) : undefined;
      },
      invalidateModule(mod) {
        invalidatedIds.push(mod.id);
      },
    },
    ws: {
      send(payload) {
        wsPayloads.push(payload);
      },
    },
    config: {
      logger: {
        error() {},
      },
    },
  };

  plugin.configResolved({ command: "serve" });
  plugin.configureServer(server);
  await plugin.buildStart.call({});
  assert.equal(buildCount, 1);

  // Initial build registers all dep_files with server.watcher.
  for (const dep of fx.report.dep_files) {
    assert.ok(addedWatchPaths.includes(dep), `expected watcher.add to receive ${dep}`);
  }

  // Changes inside out_dir must NOT trigger a rebuild loop.
  watcher.emit("change", fx.entryPath);
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(buildCount, 1);

  // Burst of rapid edits to tracked Rust files debounces into a single rebuild.
  watcher.emit("change", fx.libRs);
  watcher.emit("change", fx.cargoToml);
  watcher.emit("change", path.join(fx.srcDir, "new_mod.rs"));

  await new Promise((r) => setTimeout(r, 60));

  assert.equal(buildCount, 2, "debounced burst should trigger exactly one rebuild");
  assert.ok(invalidatedIds.includes(fx.entryPath), "entry module should be invalidated");
  assert.ok(invalidatedIds.includes(fx.counterPath), "chunk module should be invalidated");
  assert.ok(invalidatedIds.includes("virtual:mires"), "virtual entry should be invalidated");
  assert.deepEqual(wsPayloads, [{ type: "full-reload", path: "*" }]);

  httpServer.emit("close");
});

test("surfaces clear errors when cargo-mires fails or returns malformed JSON", async (t) => {
  const fx = createFixtureDir(t);

  // 1. Malformed JSON stdout.
  await assert.rejects(
    () =>
      runCargoMiresBuild({
        crateDir: fx.root,
        execBuild: async () => "not valid json at all",
      }),
    /Failed to parse JSON build report/
  );

  // 2. Valid JSON object missing required `program` field.
  await assert.rejects(
    () =>
      runCargoMiresBuild({
        crateDir: fx.root,
        execBuild: async () => ({ schema: 2, package: "demo" }),
      }),
    /missing non-empty string field "program"/
  );

  // 3. Real process invocation failing with non-zero exit code surfaces stderr cleanly.
  await assert.rejects(
    () =>
      runCargoMiresBuild({
        crateDir: fx.root,
        cargoMiresBin: [process.execPath, "-e", 'console.error("simulated rustc error"); process.exit(1);'],
      }),
    /failed \(exit code 1\):[\s\S]*simulated rustc error/
  );

  // 4. Dev server rebuild failure sends Vite error overlay instead of crashing.
  let shouldFail = false;
  const errors = [];
  const wsPayloads = [];
  const watcher = new EventEmitter();
  watcher.add = () => {};

  const plugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 10,
    execBuild: async () => {
      if (shouldFail) {
        throw new Error("rustc borrow check failed");
      }
      return fx.report;
    },
  });

  plugin.configureServer({
    watcher,
    moduleGraph: {
      getModuleById: () => undefined,
      invalidateModule: () => {},
    },
    ws: {
      send(payload) {
        wsPayloads.push(payload);
      },
    },
    config: {
      logger: {
        error(msg) {
          errors.push(msg);
        },
      },
    },
  });

  await plugin.buildStart.call({});
  shouldFail = true;
  watcher.emit("change", fx.libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(errors.length, 1);
  assert.match(errors[0], /rustc borrow check failed/);
  assert.equal(wsPayloads.length, 1);
  assert.equal(wsPayloads[0].type, "error");
  assert.match(wsPayloads[0].err.message, /rustc borrow check failed/);
  plugin.closeBundle();
});

test("supports custom virtualId and extracts JSON report after non-JSON stdout lines", async (t) => {
  const fx = createFixtureDir(t);
  const reportJson = JSON.stringify(fx.report);

  const built = await runCargoMiresBuild({
    crateDir: fx.root,
    cargoMiresBin: [
      process.execPath,
      "-e",
      `console.log("note: cargo build info"); console.log(${JSON.stringify(reportJson)});`,
    ],
  });
  assert.equal(built.program, fx.entryPath);
  assert.deepEqual(built.external_imports, ["solid-js", "react"]);

  const plugin = miresPlugin({
    crateDir: fx.root,
    virtualId: "virtual:rust-ui/",
    execBuild: async () => fx.report,
  });

  // Lazily builds if resolveId is invoked before buildStart.
  assert.equal(await plugin.resolveId("virtual:rust-ui"), fx.entryPath);
  assert.equal(await plugin.resolveId("virtual:rust-ui/counter"), fx.counterPath);
  assert.equal(await plugin.resolveId("virtual:mires"), null);
});

test("extractReactComponentExports detects PascalCase exports and ignores lowercase utilities, re-exports, and comments/strings", () => {
  const sample = `
import { jsx } from "react/jsx-runtime";

// export function CommentedOut() { return null; }
/* export const BlockCommented = () => null; */
const str = "export function InsideString() {}";
const tpl = \`export function InsideTemplate() { \${(() => "}")()} }\`;
const re = /export function InsideRegex()/;
const obj = { export: 1 };
void obj.export;

export function App() {
  return jsx("div", {});
}

export async function AsyncPanel() {
  return jsx("section", {});
}

export const Counter = () => jsx("button", {}),
  helperValue = 42,
  Toolbar = () => jsx("header", {});

export let Sidebar = () => jsx("aside", {});
export function renderSsr() { return "<div/>"; }
export function add(a, b) { return a + b; }
export const version = "1.0.0";

function internalWidget() { return jsx("span", {}); }
function MainView() { return jsx("main", {}); }
function __mires_default$RootApp() { return jsx("div", {}); }
function __mires_default$boot() { return 0; }
const Card = () => jsx("article", {});

export { internalWidget as MyWidget, Card, renderSsr as ssr, __mires_default$RootApp as default };
export{MainView as default,__mires_default$boot as default};
export { RemoteButton, RemoteCard as AliasedCard } from "./remote.mjs";
export * from "./all.mjs";

export default function DefaultApp() {
  return jsx("div", {});
}
`;

  assert.deepEqual(extractReactComponentExports(sample), [
    { localName: "App", exportName: "App" },
    { localName: "AsyncPanel", exportName: "AsyncPanel" },
    { localName: "Counter", exportName: "Counter" },
    { localName: "Toolbar", exportName: "Toolbar" },
    { localName: "Sidebar", exportName: "Sidebar" },
    { localName: "internalWidget", exportName: "MyWidget" },
    { localName: "Card", exportName: "Card" },
    { localName: "__mires_default$RootApp", exportName: "default" },
    { localName: "MainView", exportName: "default" },
    { localName: "DefaultApp", exportName: "DefaultApp" },
  ]);

  // Anonymous `export default function()` has no local binding and must not emit invalid identifier.
  assert.deepEqual(
    extractReactComponentExports("export default function() { return null; }\nexport function add(a, b) { return a + b; }\n"),
    []
  );

  // Bare `export default Home;` identifier export registers local `Home` under `default`.
  assert.deepEqual(
    extractReactComponentExports("function Home() { return null; }\nexport default Home;\n"),
    [{ localName: "Home", exportName: "default" }]
  );

  // `export default Home()` is a call expression, not exporting `Home` directly.
  assert.deepEqual(
    extractReactComponentExports("export default Home();\n"),
    []
  );

  // ASI without semicolons does not bleed into the next statement.
  assert.deepEqual(
    extractReactComponentExports("export const First = () => null\nfoo(), NotAnExport()\nexport function Second() {}\n"),
    [
      { localName: "First", exportName: "First" },
      { localName: "Second", exportName: "Second" },
    ]
  );
});

test("wrapWithReactRefresh preserves source-map line numbers, emits valid ESM, and wires Fast Refresh hooks", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-refresh-esm-"));
  t.after(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const original = [
    "export function App() { return 'app'; }",
    "const inner = () => 'widget';",
    "export { inner as MyWidget };",
    "export function add(a, b) { return a + b; } // trailing comment without newline",
  ].join("\n");

  const wrappedDefault = wrapWithReactRefresh(original, "/dist/app.mjs");

  // Original lines 0..3 are preserved verbatim with ZERO prepended lines before original code.
  const originalLines = original.split("\n");
  const wrappedLines = wrappedDefault.split("\n");
  assert.deepEqual(wrappedLines.slice(0, originalLines.length), originalLines);

  // Footer contains hoisted namespace import, __miresRefreshRegister, component registrations, and hot.accept.
  assert.ok(wrappedDefault.includes('import * as __miresRefreshNs from "/@react-refresh";'));
  assert.ok(wrappedDefault.includes("globalThis.__miresRefreshRegister = (type, id) => {"));
  assert.ok(wrappedDefault.includes('__miresDirectReg(App, "/dist/app.mjs App");'));
  assert.ok(wrappedDefault.includes('__miresScopedReg(App, "App");'));
  assert.ok(wrappedDefault.includes('__miresDirectReg(inner, "/dist/app.mjs MyWidget");'));
  assert.ok(!wrappedDefault.includes('"/dist/app.mjs add"'), "lowercase utility must not be registered");
  assert.ok(wrappedDefault.includes("import.meta.hot.accept((__nextExports) => {"));
  assert.ok(wrappedDefault.includes("__miresRefreshRuntime.performReactRefresh();"));
  assert.ok(wrappedDefault.includes("__miresRefreshRuntime.validateRefreshBoundaryAndEnqueueUpdate("));

  // Verify the generated ESM actually parses and evaluates cleanly in Node (including trailing import hoisting).
  const mockRuntimePath = path.join(dir, "mock-refresh-runtime.mjs");
  const wrappedModulePath = path.join(dir, "wrapped-app.mjs");
  fs.writeFileSync(
    mockRuntimePath,
    [
      "export default {",
      "  registrations: [],",
      "  refreshCount: 0,",
      "  register(type, id) { this.registrations.push({ type, id }); },",
      "  performReactRefresh() { this.refreshCount += 1; },",
      "};",
      "",
    ].join("\n")
  );

  const wrappedForNode = wrapWithReactRefresh(original, "/dist/app.mjs", {
    refreshRuntimeId: "./mock-refresh-runtime.mjs",
  });
  fs.writeFileSync(wrappedModulePath, wrappedForNode);

  const loaded = await import(pathToFileURL(wrappedModulePath).href);
  assert.equal(loaded.App(), "app");
  assert.equal(loaded.MyWidget(), "widget");
  assert.equal(loaded.add(2, 3), 5);

  // Also execute the footer with a simulated `import.meta.hot` to verify registration & performReactRefresh behavior.
  const simulatedHotPath = path.join(dir, "simulated-hot.mjs");
  const mockHotCode = [
    "let __acceptCb = null;",
    "const __mockHot = { accept(cb) { __acceptCb = cb; } };",
    "export function __triggerAccept(next) { if (__acceptCb) __acceptCb(next); }",
    wrappedForNode.replaceAll("import.meta.hot", "__mockHot"),
  ].join("\n");
  fs.writeFileSync(simulatedHotPath, mockHotCode);

  const prevReg = globalThis.__miresRefreshRegister;
  t.after(() => {
    if (prevReg === undefined) {
      delete globalThis.__miresRefreshRegister;
    } else {
      globalThis.__miresRefreshRegister = prevReg;
    }
  });

  const runtime = (await import(pathToFileURL(mockRuntimePath).href)).default;
  const simMod = await import(pathToFileURL(simulatedHotPath).href);
  assert.equal(typeof globalThis.__miresRefreshRegister, "function");
  assert.deepEqual(
    runtime.registrations.map((r) => [r.type, r.id]),
    [
      [simMod.App, "/dist/app.mjs App"],
      [simMod.MyWidget, "/dist/app.mjs MyWidget"],
    ]
  );

  // Lazy internal component registration via globalThis.__miresRefreshRegister forwards to runtime.register.
  function LazyInternal() {}
  globalThis.__miresRefreshRegister(LazyInternal, "internal LazyInternal");
  assert.equal(runtime.registrations.length, 3);
  assert.equal(runtime.registrations[2].type, LazyInternal);
  assert.equal(runtime.registrations[2].id, "internal LazyInternal");

  // HMR accept callback triggers performReactRefresh only when __nextExports is truthy.
  simMod.__triggerAccept(undefined);
  assert.equal(runtime.refreshCount, 0);
  simMod.__triggerAccept({ App: simMod.App });
  assert.equal(runtime.refreshCount, 1);
});

test("reactRefresh auto-detection, explicit true/false, and serve vs build mode gating", async (t) => {
  const fx = createFixtureDir(t);
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export function App() { return jsx('div', {}); }",
      "export function renderSsr() { return '<div/>'; }",
      "//# sourceMappingURL=demo.mjs.map",
      "",
    ].join("\n")
  );
  fs.writeFileSync(
    fx.counterPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export const Counter = () => jsx('button', {});",
      "//# sourceMappingURL=counter.mjs.map",
    ].join("\n")
  );

  const reactReport = {
    ...fx.report,
    external_imports: ["react", "react/jsx-runtime"],
  };
  const reactDevRuntimeReport = {
    ...fx.report,
    external_imports: ["react", "react/jsx-dev-runtime"],
  };

  // 1. Default `reactRefresh: "auto"` + `"react/jsx-runtime"` in `serve` mode -> ACTIVE for entry/chunks, OFF for runtime shim.
  const autoServe = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  autoServe.configResolved({ command: "serve" });
  await autoServe.buildStart.call({});

  const loadedEntry = await autoServe.load(fx.entryPath);
  assert.ok(loadedEntry.code.includes('import * as __miresRefreshNs from "/@react-refresh";'));
  assert.ok(loadedEntry.code.includes(`__miresDirectReg(App, ${JSON.stringify(`${fx.entryPath} App`)})`));
  assert.ok(!loadedEntry.code.includes(`${fx.entryPath} renderSsr`));
  // Source map preserved with zero line shift on original lines.
  assert.deepEqual(loadedEntry.map, fx.entryMap);
  assert.equal(loadedEntry.code.split("\n")[0], 'import { jsx } from "react/jsx-runtime";');
  assert.equal(loadedEntry.code.split("\n")[1], "export function App() { return jsx('div', {}); }");

  const loadedChunk = await autoServe.load(fx.counterPath);
  assert.ok(loadedChunk.code.includes(`__miresDirectReg(Counter, ${JSON.stringify(`${fx.counterPath} Counter`)})`));
  assert.deepEqual(loadedChunk.map, fx.counterMap);

  const loadedRuntime = await autoServe.load(fx.runtimePath);
  assert.equal(loadedRuntime.code, "export const __rt = {};\n");
  assert.ok(!loadedRuntime.code.includes("__miresRefreshRuntime"), "runtime shim must never be wrapped");

  // 2. Auto-detection also activates on `"react/jsx-dev-runtime"`.
  const autoDevRuntime = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactDevRuntimeReport,
  });
  autoDevRuntime.configResolved({ command: "serve" });
  await autoDevRuntime.buildStart.call({});
  const loadedDevEntry = await autoDevRuntime.load(fx.entryPath);
  assert.ok(loadedDevEntry.code.includes("__miresRefreshRuntime"));

  // 3. `build` mode -> NEVER active even with `"react/jsx-runtime"` OR `reactRefresh: true`.
  const autoBuild = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  autoBuild.configResolved({ command: "build" });
  await autoBuild.buildStart.call({});
  const builtEntry = await autoBuild.load(fx.entryPath);
  assert.ok(!builtEntry.code.includes("__miresRefreshRuntime"));
  assert.equal(autoBuild.transformIndexHtml("<html><head></head></html>"), "<html><head></head></html>");

  const forcedInBuild = miresPlugin({
    crateDir: fx.root,
    reactRefresh: true,
    execBuild: async () => reactReport,
  });
  forcedInBuild.configResolved({ command: "build" });
  await forcedInBuild.buildStart.call({});
  const forcedBuildEntry = await forcedInBuild.load(fx.entryPath);
  assert.ok(!forcedBuildEntry.code.includes("__miresRefreshRuntime"));
  assert.equal(forcedInBuild.transformIndexHtml("<html><head></head></html>"), "<html><head></head></html>");

  // 4. `reactRefresh: false` -> NEVER active even in `serve` mode with `"react/jsx-runtime"`.
  const disabledServe = miresPlugin({
    crateDir: fx.root,
    reactRefresh: false,
    execBuild: async () => reactReport,
  });
  disabledServe.configResolved({ command: "serve" });
  await disabledServe.buildStart.call({});
  const disabledEntry = await disabledServe.load(fx.entryPath);
  assert.ok(!disabledEntry.code.includes("__miresRefreshRuntime"));
  assert.equal(disabledServe.transformIndexHtml("<html><head></head></html>"), "<html><head></head></html>");

  // 5. `reactRefresh: true` -> ALWAYS active in `serve` mode even without `react/jsx-runtime`.
  const forcedServe = miresPlugin({
    crateDir: fx.root,
    reactRefresh: true,
    execBuild: async () => fx.report, // external_imports: ["solid-js", "react"]
  });
  forcedServe.configResolved({ command: "serve" });
  await forcedServe.buildStart.call({});
  const forcedEntry = await forcedServe.load(fx.entryPath);
  assert.ok(forcedEntry.code.includes("__miresRefreshRuntime"));

  // 6. Invalid option values throw clear diagnostics.
  assert.throws(() => miresPlugin({ reactRefresh: "invalid" }), /reactRefresh/);
  assert.throws(() => miresPlugin({ refreshRuntimeId: "   " }), /refreshRuntimeId/);
});

test("transformIndexHtml injects React Fast Refresh preamble once and coexists with @vitejs/plugin-react", async (t) => {
  const fx = createFixtureDir(t);
  const reactReport = {
    ...fx.report,
    external_imports: ["react", "react/jsx-runtime"],
  };

  const baseHtml = '<!doctype html><html><head lang="en"><title>App</title></head><body><div id="root"></div></body></html>';

  // Auto mode with react/jsx-runtime in serve mode.
  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  plugin.configResolved({ command: "serve" });
  await plugin.buildStart.call({});

  const injected = plugin.transformIndexHtml(baseHtml);
  assert.ok(injected.includes('<head lang="en">\n<script type="module">'));
  assert.ok(injected.includes('import * as __RefreshNs from "/@react-refresh";'));
  assert.ok(injected.includes("RefreshRuntime.injectIntoGlobalHook(window);"));
  assert.ok(injected.includes("window.$RefreshReg$ = () => {};"));
  assert.ok(injected.includes("RefreshRuntime.createSignatureFunctionForTransform"));
  assert.ok(injected.includes("window.__vite_plugin_react_preamble_installed__ = true;"));
  assert.ok(injected.includes("window.__miresRefreshRegister = (type, id) => {"));
  assert.ok(injected.includes("window.__miresRefreshSig = (type, key, forceReset = false) => {"));
  assert.ok(injected.includes("RefreshRuntime.register(type, id);"));

  // Idempotent when invoked again on already-transformed HTML.
  assert.equal(plugin.transformIndexHtml(injected), injected);

  // Coexists cleanly when `@vitejs/plugin-react` already injected `$RefreshReg$`.
  const withPluginReact =
    '<html><head><script type="module">window.$RefreshReg$ = () => {}</script></head><body></body></html>';
  assert.equal(plugin.transformIndexHtml(withPluginReact), withPluginReact);

  // When `@vitejs/plugin-react` is in `config.plugins`, `miresVitePlugin` (`enforce: "pre"`)
  // defers preamble injection so the page does not receive a duplicate `/@react-refresh` preamble.
  const withExternalRefresh = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  withExternalRefresh.configResolved({
    command: "serve",
    root: fx.root,
    plugins: [{ name: "vite-plugin-mires" }, { name: "vite:react-refresh" }],
  });
  await withExternalRefresh.buildStart.call({});
  assert.equal(withExternalRefresh.transformIndexHtml(baseHtml), baseHtml);

  // `reactRefresh: true` in serve mode works even before `buildStart` and respects custom `refreshRuntimeId`.
  const customRuntimePlugin = miresPlugin({
    crateDir: fx.root,
    reactRefresh: true,
    refreshRuntimeId: "/@custom-refresh",
    execBuild: async () => fx.report,
  });
  customRuntimePlugin.configResolved({ command: "serve" });
  const customHtml = customRuntimePlugin.transformIndexHtml("<div>fragment</div>");
  assert.ok(customHtml.startsWith('<script type="module">\nimport * as __RefreshNs from "/@custom-refresh";'));
  assert.ok(customHtml.endsWith("<div>fragment</div>"));

  // Inactive when `auto` sees non-React external_imports.
  const nonReactPlugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => fx.report,
  });
  nonReactPlugin.configResolved({ command: "serve" });
  await nonReactPlugin.buildStart.call({});
  assert.equal(nonReactPlugin.transformIndexHtml(baseHtml), baseHtml);
});

test("triggerDevRebuild dispatches targeted js-update HMR payloads when React Fast Refresh is active, and falls back to full-reload otherwise", async (t) => {
  const fx = createFixtureDir(t);
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export function App() { return jsx('div', {}); }",
      "//# sourceMappingURL=demo.mjs.map",
      "",
    ].join("\n")
  );
  fs.writeFileSync(
    fx.counterPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export function Counter() { return jsx('button', {}); }",
      "//# sourceMappingURL=counter.mjs.map",
      "",
    ].join("\n")
  );
  const reactReport = {
    ...fx.report,
    external_imports: ["react", "react/jsx-runtime"],
  };

  function createMockServer(moduleEntries) {
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const modules = new Map(moduleEntries);
    const invalidatedIds = [];
    const wsPayloads = [];
    const httpServer = new EventEmitter();
    return {
      watcher,
      httpServer,
      invalidatedIds,
      wsPayloads,
      server: {
        watcher,
        httpServer,
        moduleGraph: {
          getModuleById(id) {
            return modules.get(id);
          },
          getModulesByFile(file) {
            const mod = modules.get(file);
            return mod ? new Set([mod]) : undefined;
          },
          invalidateModule(mod) {
            invalidatedIds.push(mod.id);
          },
        },
        ws: {
          send(payload) {
            wsPayloads.push(payload);
          },
        },
        config: { logger: { error() {} } },
      },
    };
  }

  // 1. Active Fast Refresh with loaded entry, chunk, runtime shim, and virtual ID in moduleGraph.
  const mock1 = createMockServer([
    [fx.entryPath, { id: fx.entryPath, file: fx.entryPath, url: "/@fs/dist/demo.mjs" }],
    // Minimal mock without `.url` verifies fallback to `mod.id`.
    [fx.counterPath, { id: fx.counterPath, file: fx.counterPath }],
    [fx.runtimePath, { id: fx.runtimePath, file: fx.runtimePath, url: "/@fs/dist/shim.mjs" }],
    ["virtual:mires", { id: "virtual:mires" }],
  ]);

  const reactPlugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 10,
    execBuild: async () => reactReport,
  });
  reactPlugin.configResolved({ command: "serve" });
  reactPlugin.configureServer(mock1.server);
  await reactPlugin.buildStart.call({});

  mock1.watcher.emit("change", fx.libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(mock1.wsPayloads.length, 1);
  assert.equal(mock1.wsPayloads[0].type, "update");
  assert.equal(mock1.wsPayloads[0].updates.length, 2);

  const byPath = new Map(mock1.wsPayloads[0].updates.map((u) => [u.path, u]));
  assert.ok(byPath.has("/@fs/dist/demo.mjs"), "entry update should prefer mod.url");
  assert.ok(byPath.has(fx.counterPath), "chunk update should fall back to mod.id when mod.url is absent");
  assert.ok(!byPath.has("/@fs/dist/shim.mjs"), "runtime shim must not be sent as self-accepting js-update");
  assert.ok(!byPath.has("virtual:mires"), "virtual alias must not duplicate entry js-update");
  for (const update of mock1.wsPayloads[0].updates) {
    assert.equal(update.type, "js-update");
    assert.equal(update.acceptedPath, update.path);
    assert.equal(typeof update.timestamp, "number");
  }
  assert.ok(
    !mock1.invalidatedIds.includes(fx.runtimePath),
    "unchanged runtime shim must remain cached in moduleGraph to preserve live runtime symbols"
  );

  // When runtime shim changes on disk, it MUST be invalidated and trigger a full-reload.
  fs.writeFileSync(fx.runtimePath, "export const __rt = { version: 2 };\n");
  mock1.watcher.emit("change", fx.libRs);
  await new Promise((r) => setTimeout(r, 45));
  assert.equal(mock1.wsPayloads.length, 2);
  assert.deepEqual(mock1.wsPayloads[1], { type: "full-reload", path: "*" });
  assert.ok(
    mock1.invalidatedIds.includes(fx.runtimePath),
    "changed runtime shim must be invalidated in moduleGraph"
  );
  mock1.httpServer.emit("close");

  // 2. Active Fast Refresh with empty moduleGraph falls back to full-reload.
  const mockEmpty = createMockServer([]);
  const emptyGraphPlugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 10,
    execBuild: async () => reactReport,
  });
  emptyGraphPlugin.configResolved({ command: "serve" });
  emptyGraphPlugin.configureServer(mockEmpty.server);
  await emptyGraphPlugin.buildStart.call({});

  mockEmpty.watcher.emit("change", fx.libRs);
  await new Promise((r) => setTimeout(r, 45));
  assert.deepEqual(mockEmpty.wsPayloads, [{ type: "full-reload", path: "*" }]);
  mockEmpty.httpServer.emit("close");

  // 3. Disabled Fast Refresh (`reactRefresh: false`) sends full-reload even with entry in moduleGraph.
  const mockDisabled = createMockServer([
    [fx.entryPath, { id: fx.entryPath, file: fx.entryPath, url: "/@fs/dist/demo.mjs" }],
  ]);
  const disabledPlugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 10,
    reactRefresh: false,
    execBuild: async () => reactReport,
  });
  disabledPlugin.configResolved({ command: "serve" });
  disabledPlugin.configureServer(mockDisabled.server);
  await disabledPlugin.buildStart.call({});

  mockDisabled.watcher.emit("change", fx.libRs);
  await new Promise((r) => setTimeout(r, 45));
  assert.deepEqual(mockDisabled.wsPayloads, [{ type: "full-reload", path: "*" }]);
  mockDisabled.httpServer.emit("close");
});

test("resolves crate-local copied JS assets in out_dir without Fast Refresh wrapping and rebuilds on tracked source edits", async (t) => {
  const fx = createFixtureDir(t);
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      'import { Helper } from "./helper.js";',
      "export function App() { return jsx('div', { children: Helper() }); }",
      "//# sourceMappingURL=demo.mjs.map",
      "",
    ].join("\n")
  );

  // Source crate-local JS assets tracked in `dep_files` (as produced by Wave 5A `cargo-mires`).
  const srcHelperPath = path.join(fx.srcDir, "helper.js");
  const outHelperPath = path.join(fx.outDir, "helper.js");
  const outSubDir = path.join(fx.outDir, "js");
  const outUtilsPath = path.join(outSubDir, "utils.mjs");
  const outNestedPath = path.join(outSubDir, "sub.js");
  const outsideSecretPath = path.join(fx.srcDir, "secret.js");

  fs.mkdirSync(outSubDir, { recursive: true });
  fs.writeFileSync(srcHelperPath, "export function Helper() { return 'v1'; }\n");
  fs.writeFileSync(outHelperPath, "export function Helper() { return 'v1'; }\n");
  fs.writeFileSync(outUtilsPath, 'import { sub } from "./sub.js";\nexport const util = () => sub();\n');
  fs.writeFileSync(outNestedPath, "export function sub() { return 7; }\n");
  fs.writeFileSync(outsideSecretPath, "export const secret = true;\n");

  let buildCount = 0;
  const reactReportWithLocalAsset = {
    ...fx.report,
    external_imports: ["react", "react/jsx-runtime"],
    dep_files: [...fx.report.dep_files, srcHelperPath],
  };

  const watcher = new EventEmitter();
  const addedWatchPaths = [];
  watcher.add = (paths) => {
    addedWatchPaths.push(...(Array.isArray(paths) ? paths : [paths]));
  };
  const invalidatedIds = [];
  const wsPayloads = [];
  const httpServer = new EventEmitter();
  const modules = new Map([
    [fx.entryPath, { id: fx.entryPath, file: fx.entryPath, url: "/@fs/dist/demo.mjs" }],
    [outHelperPath, { id: outHelperPath, file: outHelperPath, url: "/@fs/dist/helper.js" }],
  ]);

  const plugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 15,
    execBuild: async () => {
      buildCount += 1;
      // Simulate cargo-mires copying updated crate-local JS asset into out_dir on rebuild.
      fs.copyFileSync(srcHelperPath, outHelperPath);
      return reactReportWithLocalAsset;
    },
  });

  plugin.configResolved({ command: "serve" });
  plugin.configureServer({
    watcher,
    httpServer,
    moduleGraph: {
      getModuleById(id) {
        return modules.get(id);
      },
      getModulesByFile(file) {
        const mod = modules.get(file);
        return mod ? new Set([mod]) : undefined;
      },
      invalidateModule(mod) {
        invalidatedIds.push(mod.id);
      },
    },
    ws: {
      send(payload) {
        wsPayloads.push(payload);
      },
    },
    config: { logger: { error() {} } },
  });

  await plugin.buildStart.call({});
  assert.equal(buildCount, 1);
  assert.ok(addedWatchPaths.includes(srcHelperPath), "tracked crate-local JS source should be watched");

  // Vite's built-in resolver would otherwise pick outHelperPath before our hook runs.
  assert.equal(plugin.enforce, "pre");
  // Resolves crate-local source files directly against `crateDir/src` (so their own relative
  // imports and TSX/CSS transforms work), falling back to `out_dir` for emitted/copied assets.
  assert.equal(await plugin.resolveId("./helper.js", fx.entryPath), srcHelperPath);
  assert.equal(await plugin.resolveId("./helper", fx.entryPath), srcHelperPath);
  assert.equal(await plugin.resolveId("./js/utils.mjs", fx.entryPath), outUtilsPath);
  // Resolves nested relative imports between copied local JS assets inside out_dir.
  assert.equal(await plugin.resolveId("./sub.js", outUtilsPath), outNestedPath);
  assert.equal(await plugin.resolveId("../helper.js", outUtilsPath), outHelperPath);

  // Rejects path traversal outside out_dir, missing files, and directories.
  assert.equal(await plugin.resolveId("../src/secret.js", fx.entryPath), null);
  assert.equal(await plugin.resolveId("./does-not-exist.js", fx.entryPath), null);
  assert.equal(await plugin.resolveId("./js", fx.entryPath), null);

  // Loads out_dir local JS asset cleanly WITHOUT React Fast Refresh wrapping even though Fast Refresh is active.
  const loadedHelperV1 = await plugin.load(outHelperPath);
  assert.ok(loadedHelperV1);
  assert.equal(loadedHelperV1.code, "export function Helper() { return 'v1'; }\n");
  assert.equal(loadedHelperV1.map, null);
  assert.ok(!loadedHelperV1.code.includes("__miresRefreshRuntime"));

  // Editing the copied file inside out_dir must NOT trigger a rebuild loop.
  watcher.emit("change", outHelperPath);
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(buildCount, 1);

  // Editing the tracked source file in dep_files DOES trigger a rebuild, invalidates helper.js, and updates HMR.
  fs.writeFileSync(srcHelperPath, "export function Helper() { return 'v2'; }\n");
  watcher.emit("change", srcHelperPath);
  await new Promise((r) => setTimeout(r, 60));

  assert.equal(buildCount, 2, "edit to tracked crate-local JS asset should trigger rebuild");
  assert.ok(invalidatedIds.includes(outHelperPath), "copied local JS asset module should be invalidated");
  assert.equal(wsPayloads.length, 1);
  assert.equal(wsPayloads[0].type, "update");
  assert.deepEqual(
    wsPayloads[0].updates.map((u) => u.path),
    ["/@fs/dist/demo.mjs"],
    "only HMR-eligible entry/chunk module should be emitted as js-update, not plain helper.js"
  );

  // Direct load() after rebuild (without calling resolveId again) still serves updated helper.js unwrapped.
  const loadedHelperV2 = await plugin.load(outHelperPath);
  assert.ok(loadedHelperV2);
  assert.equal(loadedHelperV2.code, "export function Helper() { return 'v2'; }\n");
  assert.ok(!loadedHelperV2.code.includes("__miresRefreshRuntime"));

  httpServer.emit("close");
});

test("extractMiresComponentFactories warms internal #[component] factories before performReactRefresh", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-factories-"));
  t.after(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const sample = [
    "// function fake___mires_component$h1111111111111111() {}",
    "function vite_react_app$impl_16___mires_component$closure_0$h220a5a5455dbcd9e(_1) { return null; }",
    "function vite_react_app$impl_16___mires_component$h850f4d7e9af4d097() {",
    "  const fn = () => 'card';",
    "  globalThis.__miresRefreshRegister?.(fn, 'vite_react_app::Card');",
    "  return fn;",
    "}",
    "function vite_react_app$impl_19___mires_component$h4a0d2c2d56a4a090() {",
    "  const fn = () => 'counter';",
    "  globalThis.__miresRefreshRegister?.(fn, 'vite_react_app::CounterPanel');",
    "  return fn;",
    "}",
    "function hasArgs___mires_component$h1234567890abcdef(x) { return x; }",
    "function outer() { function nested___mires_component$h1234567890abcdef() {} return nested___mires_component$h1234567890abcdef; }",
    "export function App() { return 'app'; }",
    "",
  ].join("\n");

  assert.deepEqual(extractMiresComponentFactories(sample), [
    "vite_react_app$impl_16___mires_component$h850f4d7e9af4d097",
    "vite_react_app$impl_19___mires_component$h4a0d2c2d56a4a090",
  ]);

  const mockRuntimePath = path.join(dir, "mock-refresh.mjs");
  fs.writeFileSync(
    mockRuntimePath,
    [
      "export default {",
      "  registrations: [],",
      "  register(type, id) { this.registrations.push({ type, id }); },",
      "  performReactRefresh() {},",
      "};",
      "",
    ].join("\n")
  );

  const wrapped = wrapWithReactRefresh(sample, "/dist/app.mjs", {
    refreshRuntimeId: "./mock-refresh.mjs",
  });
  // Zero line shift on original lines.
  assert.deepEqual(
    wrapped.split("\n").slice(0, sample.trimEnd().split("\n").length),
    sample.trimEnd().split("\n")
  );

  const simPath = path.join(dir, "sim.mjs");
  fs.writeFileSync(
    simPath,
    [
      "const __mockHot = { accept() {} };",
      wrapped.replaceAll("import.meta.hot", "__mockHot"),
    ].join("\n")
  );

  const prevReg = globalThis.__miresRefreshRegister;
  t.after(() => {
    if (prevReg === undefined) delete globalThis.__miresRefreshRegister;
    else globalThis.__miresRefreshRegister = prevReg;
  });

  const runtime = (await import(pathToFileURL(mockRuntimePath).href)).default;
  await import(pathToFileURL(simPath).href);

  assert.deepEqual(
    runtime.registrations.map((r) => r.id),
    [
      "vite_react_app::Card",
      "vite_react_app::CounterPanel",
      "/dist/app.mjs App",
    ]
  );
});

test("dtsShim auto-generates virtual:mires declaration shim, handles default exports, custom paths, and opt-out", async (t) => {
  const fx = createFixtureDir(t);
  const autoShimPath = path.join(fx.srcDir, "mires-env.d.ts");

  // 1. Auto mode writes `src/mires-env.d.ts` with entry + entry chunks, omitting default export when absent.
  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => fx.report,
  });
  plugin.configResolved({ command: "serve", root: fx.root });
  await plugin.buildStart.call({});

  assert.ok(fs.existsSync(autoShimPath), "expected auto-generated src/mires-env.d.ts");
  const initialShim = fs.readFileSync(autoShimPath, "utf8");
  assert.ok(initialShim.startsWith("// Auto-generated by vite-plugin-mires."));
  assert.ok(initialShim.includes('declare module "virtual:mires" {'));
  assert.ok(initialShim.includes("// Source: ../dist/demo.d.mts"));
  assert.ok(initialShim.includes("  export function answer(): unknown;"));
  assert.ok(!initialShim.includes("export declare "), "ambient module must strip nested declare modifiers");
  assert.ok(!initialShim.includes("export default"), "must not emit default export without export default");
  assert.ok(initialShim.includes('declare module "virtual:mires/counter" {'));
  assert.ok(initialShim.includes("// Source: ../dist/counter.d.mts"));
  assert.ok(initialShim.includes("  export function mountCounter(): number;"));

  // 2. When entry `.d.mts` declares `export default`, the inlined shim preserves it and skips shared chunks.
  fs.appendFileSync(fx.report.dts, "export default function App(): unknown;\n");
  const renderedWithDefault = renderVirtualDtsShim({
    virtualId: "virtual:mires",
    shimPath: autoShimPath,
    entryDts: fx.report.dts,
    chunks: [
      ...fx.report.chunks,
      { name: "shared", kind: "shared", path: fx.sharedPath, source_map: null, dts: fx.report.dts, sha256: "b".repeat(64), bytes: 10 },
    ],
  });
  assert.ok(renderedWithDefault.includes("  export default function App(): unknown;"));
  assert.ok(!renderedWithDefault.includes("virtual:mires/shared"), "shared chunks must not get virtual module declarations");

  // 3. Rebuilding updates an auto-generated shim cleanly, and preserves hand-written shims in auto mode.
  await plugin.buildStart.call({});
  assert.ok(fs.readFileSync(autoShimPath, "utf8").includes("  export default function App(): unknown;"));

  const handwritten = 'declare module "virtual:mires" {\n  export const custom: true;\n}\n';
  fs.writeFileSync(autoShimPath, handwritten, "utf8");
  await plugin.buildStart.call({});
  assert.equal(
    fs.readFileSync(autoShimPath, "utf8"),
    handwritten,
    "auto mode must never clobber a user-authored mires-env.d.ts"
  );

  // 4. Custom `dtsShim` path creates parent directories and writes to the specified relative location.
  const customRel = path.join("types", "custom-mires.d.ts");
  const customAbs = path.join(fx.root, customRel);
  const customPlugin = miresPlugin({
    crateDir: fx.root,
    dtsShim: customRel,
    virtualId: "virtual:my-rust",
    execBuild: async () => fx.report,
  });
  customPlugin.configResolved({ command: "build", root: fx.root });
  await customPlugin.buildStart.call({});
  const customShim = fs.readFileSync(customAbs, "utf8");
  assert.ok(customShim.includes('declare module "virtual:my-rust" {'));
  assert.ok(customShim.includes("// Source: ../dist/demo.d.mts"));
  assert.ok(customShim.includes("  export function answer(): unknown;"));

  // 5. `dtsShim: false` writes nothing (even when Vite root has no `src/` dir).
  const rootWithoutSrc = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-nosrc-"));
  t.after(() => fs.rmSync(rootWithoutSrc, { recursive: true, force: true }));
  const disabledPlugin = miresPlugin({
    crateDir: fx.root,
    dtsShim: false,
    execBuild: async () => fx.report,
  });
  disabledPlugin.configResolved({ command: "serve", root: rootWithoutSrc });
  await disabledPlugin.buildStart.call({});
  assert.ok(!fs.existsSync(path.join(rootWithoutSrc, "mires-env.d.ts")));

  // 6. Auto mode without a `src/` dir writes `<root>/mires-env.d.ts`.
  const rootFallbackPlugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => fx.report,
  });
  rootFallbackPlugin.configResolved({ command: "serve", root: rootWithoutSrc });
  await rootFallbackPlugin.buildStart.call({});
  assert.ok(fs.existsSync(path.join(rootWithoutSrc, "mires-env.d.ts")));

  // 7. Invalid `dtsShim` option throws a clear error.
  assert.throws(() => miresPlugin({ dtsShim: "   " }), /dtsShim/);
  assert.throws(() => miresPlugin({ dtsShim: 123 }), /dtsShim/);
});

test("wrapWithReactRefresh supports @vitejs/plugin-react v4.7+ named exports and vite.mjs gracefully falls back without a provider", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-v47-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  // 1. Named-export-only `/@react-refresh` matching `@vitejs/plugin-react` v4.7+ (`export default { injectIntoGlobalHook }`).
  const v47RuntimePath = path.join(dir, "v47-refresh.mjs");
  fs.writeFileSync(
    v47RuntimePath,
    [
      "export const state = { registrations: [], updates: [], invalidations: [] };",
      "export function injectIntoGlobalHook() {}",
      "export function getRefreshReg(filename) {",
      '  return (type, id) => state.registrations.push({ type, id: `${filename} ${id}` });',
      "}",
      "export function validateRefreshBoundaryAndEnqueueUpdate(id, prevExports, nextExports) {",
      "  state.updates.push({ id, prevKeys: Object.keys(prevExports), nextKeys: Object.keys(nextExports) });",
      "  if (!('ReleaseModal' in nextExports)) return 'export removed';",
      "  return undefined;",
      "}",
      "export default { injectIntoGlobalHook };",
      "",
    ].join("\n")
  );

  const modSource = [
    "export function ReleaseModal() { return null; }",
    "export function helperUtil() { return 42; }",
  ].join("\n");

  const wrapped = wrapWithReactRefresh(modSource, "/dist/modal.mjs", {
    refreshRuntimeId: "./v47-refresh.mjs",
  });
  const simPath = path.join(dir, "sim-v47.mjs");
  fs.writeFileSync(
    simPath,
    [
      "let __acceptCb = null;",
      "export const __invalidations = [];",
      "const __mockHot = {",
      "  accept(cb) { __acceptCb = cb; },",
      "  invalidate(msg) { __invalidations.push(msg); },",
      "};",
      "export function __triggerAccept(next) { if (__acceptCb) __acceptCb(next); }",
      wrapped.replaceAll("import.meta.hot", "__mockHot"),
    ].join("\n")
  );

  const prevReg = globalThis.__miresRefreshRegister;
  t.after(() => {
    if (prevReg === undefined) delete globalThis.__miresRefreshRegister;
    else globalThis.__miresRefreshRegister = prevReg;
  });

  const rt = await import(pathToFileURL(v47RuntimePath).href);
  const sim = await import(pathToFileURL(simPath).href);
  assert.deepEqual(
    rt.state.registrations.map((r) => r.id),
    ["/dist/modal.mjs ReleaseModal"]
  );

  // Unchanged utility functions like `helperUtil` must NOT poison Fast Refresh boundary validation.
  sim.__triggerAccept({ ReleaseModal: () => null, helperUtil: sim.helperUtil });
  assert.equal(rt.state.updates.length, 1);
  assert.deepEqual(rt.state.updates[0].prevKeys, ["ReleaseModal"]);
  assert.deepEqual(rt.state.updates[0].nextKeys, ["ReleaseModal"]);
  assert.deepEqual(sim.__invalidations, []);

  // Changed non-component exports like `helperUtil` must be passed to boundary validation and trigger invalidation.
  sim.__triggerAccept({ ReleaseModal: () => null, helperUtil: () => 99 });
  assert.equal(rt.state.updates.length, 2);
  assert.deepEqual(rt.state.updates[1].prevKeys, ["ReleaseModal", "helperUtil"]);
  assert.deepEqual(rt.state.updates[1].nextKeys, ["ReleaseModal", "helperUtil"]);
  assert.equal(sim.__invalidations.length, 1);
  assert.match(sim.__invalidations[0], /helperUtil/);

  // Removing a component export triggers `import.meta.hot.invalidate`.
  sim.__invalidations.length = 0;
  sim.__triggerAccept({ helperUtil: sim.helperUtil });
  assert.deepEqual(sim.__invalidations, ["export removed"]);

  // 2. Real Vite `config.plugins` array with NO React refresh plugin and NO `react-refresh` package
  //    falls back cleanly in `reactRefresh: "auto"` instead of emitting a broken `/@react-refresh` import.
  const fx = createFixtureDir(t);
  const reactReport = { ...fx.report, external_imports: ["react", "react/jsx-runtime"] };
  const warnings = [];
  const noProvider = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  noProvider.configResolved({ command: "serve", root: fx.root, plugins: [{ name: "vite-plugin-mires" }] });
  noProvider.configureServer({
    watcher: { add() {}, on() {} },
    moduleGraph: {},
    ws: { send() {} },
    config: { logger: { warn: (m) => warnings.push(m) } },
  });
  await noProvider.buildStart.call({});
  const loaded = await noProvider.load(fx.entryPath);
  assert.ok(!loaded.code.includes("/@react-refresh"), "must not import missing /@react-refresh");
  assert.equal(noProvider.transformIndexHtml("<html><head></head></html>"), "<html><head></head></html>");
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /@vitejs\/plugin-react/);
});

test("wrapWithReactRefresh wires exported component hook signatures to __miresRefreshSig", () => {
  const sample = [
    "export function Counter() {",
    '  void "__mires_hook_sig:Counter:h:0123456789abcdef";',
    "  return null;",
    "}",
    "",
  ].join("\n");

  const wrapped = wrapWithReactRefresh(sample, "/dist/counter.mjs", {
    refreshRuntimeId: "/@react-refresh",
  });
  assert.ok(
    wrapped.includes('globalThis.__miresRefreshSig(Counter, "h:0123456789abcdef")'),
    wrapped
  );
});

test("Vite load skips React Fast Refresh during SSR (loadOptions.ssr and Vite 6 server environment)", async (t) => {
  const fx = createFixtureDir(t);
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export function App() { return jsx('div', {}); }",
      "",
    ].join("\n")
  );
  const reactReport = {
    ...fx.report,
    external_imports: ["react", "react/jsx-runtime"],
  };

  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  plugin.configResolved({ command: "serve", root: fx.root });
  await plugin.buildStart.call({});

  // Client load gets wrapped with Fast Refresh.
  const clientLoaded = await plugin.load(fx.entryPath, { ssr: false });
  assert.ok(clientLoaded.code.includes("/@react-refresh"));
  assert.ok(clientLoaded.code.includes("import.meta.hot"));

  // SSR load (`loadOptions.ssr === true`) must NEVER be wrapped with Fast Refresh!
  const ssrLoaded = await plugin.load(fx.entryPath, { ssr: true });
  assert.ok(!ssrLoaded.code.includes("/@react-refresh"));
  assert.ok(!ssrLoaded.code.includes("import.meta.hot"));

  // Vite 6 Environment API server consumer must ALSO never be wrapped with Fast Refresh!
  const envSsrLoaded = await plugin.load.call(
    { environment: { config: { consumer: "server" } } },
    fx.entryPath
  );
  assert.ok(!envSsrLoaded.code.includes("/@react-refresh"));
  assert.ok(!envSsrLoaded.code.includes("import.meta.hot"));
});

test("builtin refresh runtime exports createSignatureFunctionForTransform without @vitejs/plugin-react", async (t) => {
  const fx = createFixtureDir(t);
  // Install a local stub `node_modules/react-refresh/runtime.js` inside the temp fixture.
  const rrDir = path.join(fx.root, "node_modules", "react-refresh");
  fs.mkdirSync(rrDir, { recursive: true });
  fs.writeFileSync(
    path.join(rrDir, "package.json"),
    JSON.stringify({ name: "react-refresh", main: "runtime.js" }),
    "utf8"
  );
  fs.writeFileSync(
    path.join(rrDir, "runtime.js"),
    "module.exports = { injectIntoGlobalHook() {}, register() {}, performReactRefresh() {}, createSignatureFunctionForTransform() { return () => {}; } };\n",
    "utf8"
  );

  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => ({
      ...fx.report,
      external_imports: ["react", "react/jsx-runtime"],
    }),
  });
  plugin.configResolved({
    command: "serve",
    root: fx.root,
    plugins: [{ name: "vite-plugin-mires" }],
  });

  const resolvedId = await plugin.resolveId("/@react-refresh");
  assert.equal(resolvedId, "\0mires:react-refresh-runtime");

  const virtualCode = await plugin.load(resolvedId);
  assert.equal(typeof virtualCode, "string");
  assert.ok(virtualCode.includes("export const injectIntoGlobalHook = RefreshRuntime.injectIntoGlobalHook;"));
  assert.ok(virtualCode.includes("export const register = RefreshRuntime.register;"));
  assert.ok(virtualCode.includes("export const performReactRefresh = RefreshRuntime.performReactRefresh;"));
  assert.ok(
    virtualCode.includes(
      "export const createSignatureFunctionForTransform = RefreshRuntime.createSignatureFunctionForTransform;"
    ),
    `builtin refresh runtime must export createSignatureFunctionForTransform:\n${virtualCode}`
  );
});

test("config() automatically allows out-of-root crateDir, target, and outDir in server.fs.allow", async (t) => {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-fs-allow-"));
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));

  fs.writeFileSync(
    path.join(workspace, "package.json"),
    JSON.stringify({ name: "mono", workspaces: ["web"] }),
    "utf8"
  );
  const webRoot = path.join(workspace, "web");
  const rustCrate = path.join(workspace, "rust-crate");
  const customOut = path.join(workspace, "artifacts", "mires");
  fs.mkdirSync(webRoot, { recursive: true });
  fs.mkdirSync(rustCrate, { recursive: true });

  // 1. Out-of-root crateDir without existing `server.fs.allow` populates workspace root, vite root, crateDir, target, and outDir.
  const plugin = miresPlugin({
    crateDir: rustCrate,
    outDir: customOut,
  });
  const patch = plugin.config({ root: webRoot });
  assert.ok(patch && patch.server && patch.server.fs && Array.isArray(patch.server.fs.allow));
  const allowed = patch.server.fs.allow;
  assert.ok(allowed.includes(workspace), "workspace root should remain allowed");
  assert.ok(allowed.includes(webRoot), "Vite root should remain allowed");
  assert.ok(allowed.includes(rustCrate), "crateDir should be allowed");
  assert.ok(allowed.includes(path.join(rustCrate, "target")), "crateDir/target should be allowed");
  assert.ok(allowed.includes(customOut), "outDir should be allowed");

  // 2. Existing `server.fs.allow` is preserved and merged.
  const existingExtra = path.join(workspace, "shared");
  const merged = plugin.config({ root: webRoot, server: { fs: { allow: [existingExtra] } } });
  assert.ok(merged.server.fs.allow.includes(existingExtra));
  assert.ok(merged.server.fs.allow.includes(rustCrate));

  // 3. Crate inside Vite root with no custom `server.fs.allow` omits `server.fs` while still configuring `server.watch.ignored`.
  const insidePlugin = miresPlugin({ crateDir: webRoot });
  const insidePatch = insidePlugin.config({ root: webRoot });
  assert.equal(insidePatch?.server?.fs, undefined);
  assert.ok(Array.isArray(insidePatch?.server?.watch?.ignored));
  assert.ok(insidePatch.server.watch.ignored.includes("**/target/mires/**"));
  assert.ok(
    insidePatch.server.watch.ignored.includes(
      `${path.join(webRoot, "target", "mires").split(path.sep).join("/")}/**`
    )
  );
});

test("React Fast Refresh skips non-component PascalCase classes and registers only functions and React class components", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-classes-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  const sample = [
    "export class User { constructor(name) { this.name = name; } }",
    "export default class AppConfig {}",
    "class InternalModel {}",
    "export { InternalModel };",
    "export declare class DeclaredWidget {}",
    "export declare function DeclaredComp(): unknown;",
    "class FakeReactBase {}",
    "FakeReactBase.prototype.isReactComponent = {};",
    "class NonReactBase {}",
    "export class ClassComponent extends FakeReactBase { render() { return null; } }",
    "export class PlainSubClass extends NonReactBase {}",
    "export const DynamicPlainClass = class HiddenModel {};",
    "export function RealFuncComponent() { return null; }",
    "",
  ].join("\n");

  const extracted = extractReactComponentExports(sample);
  const extractedNames = extracted.map((e) => e.exportName);
  assert.ok(!extractedNames.includes("User"), "plain export class User must not be extracted");
  assert.ok(!extractedNames.includes("AppConfig"), "plain export default class must not be extracted");
  assert.ok(!extractedNames.includes("InternalModel"), "plain class exported via export {} must not be extracted");
  assert.ok(!extractedNames.includes("DeclaredWidget"), "export declare class must not be extracted");
  assert.ok(!extractedNames.includes("DeclaredComp"), "export declare function must not be extracted");
  assert.ok(extractedNames.includes("ClassComponent"));
  assert.ok(extractedNames.includes("RealFuncComponent"));

  // Runtime check: even classes with `extends` or assigned to `const` without `prototype.isReactComponent`
  // are filtered out at runtime so they never poison `validateRefreshBoundaryAndEnqueueUpdate`!
  const runtimePath = path.join(dir, "mock-rt.mjs");
  fs.writeFileSync(
    runtimePath,
    [
      "export const state = { registrations: [], updates: [] };",
      "export function getRefreshReg(filename) { return (type, id) => state.registrations.push({ type, id: `${filename} ${id}` }); }",
      "export function validateRefreshBoundaryAndEnqueueUpdate(id, prev, next) { state.updates.push({ prevKeys: Object.keys(prev), nextKeys: Object.keys(next) }); return undefined; }",
      "",
    ].join("\n")
  );

  const validJsSample = sample
    .split("\n")
    .filter((l) => !l.startsWith("export declare "))
    .join("\n");
  const wrapped = wrapWithReactRefresh(validJsSample, "/dist/models.mjs", {
    refreshRuntimeId: "./mock-rt.mjs",
  });
  const simPath = path.join(dir, "sim-classes.mjs");
  fs.writeFileSync(
    simPath,
    [
      "let __acceptCb = null;",
      "const __mockHot = { accept(cb) { __acceptCb = cb; } };",
      "export function __triggerAccept(next) { if (__acceptCb) __acceptCb(next); }",
      wrapped.replaceAll("import.meta.hot", "__mockHot"),
    ].join("\n")
  );

  const prevReg = globalThis.__miresRefreshRegister;
  const prevSig = globalThis.__miresRefreshSig;
  t.after(() => {
    if (prevReg === undefined) delete globalThis.__miresRefreshRegister;
    else globalThis.__miresRefreshRegister = prevReg;
    if (prevSig === undefined) delete globalThis.__miresRefreshSig;
    else globalThis.__miresRefreshSig = prevSig;
  });

  const rt = await import(pathToFileURL(runtimePath).href);
  const mod = await import(pathToFileURL(simPath).href);
  assert.deepEqual(
    rt.state.registrations.map((r) => r.id),
    [
      "/dist/models.mjs ClassComponent",
      "/dist/models.mjs RealFuncComponent",
    ]
  );

  mod.__triggerAccept({
    ClassComponent: mod.ClassComponent,
    RealFuncComponent: mod.RealFuncComponent,
    User: mod.User,
    PlainSubClass: mod.PlainSubClass,
    DynamicPlainClass: mod.DynamicPlainClass,
  });
  assert.deepEqual(rt.state.updates[0].prevKeys, ["ClassComponent", "RealFuncComponent"]);
});

test("React Fast Refresh supports --dev-esm .parts re-exports and indexes .parts/*.mjs modules", async (t) => {
  const fx = createFixtureDir(t);
  const partsDir = path.join(fx.outDir, "demo.parts");
  fs.mkdirSync(partsDir, { recursive: true });

  const partRuntimePath = path.join(partsDir, "runtime.mjs");
  const partCompPath = path.join(partsDir, "p_demo_00.mjs");
  const partCompMapPath = path.join(partsDir, "p_demo_00.mjs.map");
  fs.writeFileSync(partRuntimePath, "export const __rt = {};\n", "utf8");
  fs.writeFileSync(
    partCompPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export function DevPanel() {",
      '  void "__mires_hook_sig:DevPanel:h:deadbeef";',
      "  return jsx('div', {});",
      "}",
      "//# sourceMappingURL=p_demo_00.mjs.map",
      "",
    ].join("\n"),
    "utf8"
  );
  fs.writeFileSync(
    partCompMapPath,
    JSON.stringify({ version: 3, file: "p_demo_00.mjs", sources: ["src/lib.rs"], names: ["DevPanel"], mappings: "AAAA" }),
    "utf8"
  );
  fs.writeFileSync(
    fx.entryPath,
    [
      'export { DevPanel } from "./demo.parts/p_demo_00.mjs";',
      'export { RemoteWidget } from "./remote.mjs";',
      "",
    ].join("\n"),
    "utf8"
  );

  // 1. Static extractor picks up `.parts/` re-exports with `from`, while still ignoring `./remote.mjs`.
  const extracted = extractReactComponentExports(fs.readFileSync(fx.entryPath, "utf8"));
  assert.deepEqual(extracted, [
    { localName: "DevPanel", exportName: "DevPanel", from: "./demo.parts/p_demo_00.mjs" },
  ]);

  // 2. Vite plugin indexes `demo.parts/p_demo_00.mjs` (refresh-eligible + map) and `demo.parts/runtime.mjs` (NOT refresh-eligible).
  const reactReport = {
    ...fx.report,
    external_imports: ["react", "react/jsx-runtime"],
  };
  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => reactReport,
  });
  plugin.configResolved({ command: "serve", root: fx.root });
  await plugin.buildStart.call({});

  assert.equal(await plugin.resolveId("./demo.parts/p_demo_00.mjs", fx.entryPath), partCompPath);
  assert.equal(await plugin.resolveId("./demo.parts/runtime.mjs", fx.entryPath), partRuntimePath);

  const loadedEntry = await plugin.load(fx.entryPath);
  assert.ok(loadedEntry.code.includes('import { DevPanel as __miresReexp_0 } from "./demo.parts/p_demo_00.mjs";'));
  assert.ok(loadedEntry.code.includes(`__miresDirectReg(__miresReexp_0, ${JSON.stringify(`${fx.entryPath} DevPanel`)})`));

  const loadedPart = await plugin.load(partCompPath);
  assert.ok(loadedPart.code.includes(`__miresDirectReg(DevPanel, ${JSON.stringify(`${partCompPath} DevPanel`)})`));
  assert.ok(loadedPart.code.includes('globalThis.__miresRefreshSig(DevPanel, "h:deadbeef")'));
  assert.deepEqual(loadedPart.map.names, ["DevPanel"]);

  const loadedRuntimePart = await plugin.load(partRuntimePath);
  assert.ok(!loadedRuntimePart.code.includes("/@react-refresh"), ".parts/runtime.mjs must never be wrapped");
});

test("wrapWithReactRefresh scopes and restores globalThis.__miresRefreshRegister and __miresRefreshSig across multi-module loads", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-scope-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  const rtPath = path.join(dir, "scoped-rt.mjs");
  fs.writeFileSync(
    rtPath,
    [
      "export const events = [];",
      "export function getRefreshReg(filename) {",
      "  return (type, id) => events.push({ filename, id, name: type.name });",
      "}",
      "export function createSignatureFunctionForTransform() { return () => {}; }",
      "",
    ].join("\n")
  );

  const modACode = wrapWithReactRefresh(
    "export function Alpha() { return null; }\n",
    "/crate-a/alpha.mjs",
    { refreshRuntimeId: "./scoped-rt.mjs" }
  );
  const modBCode = wrapWithReactRefresh(
    "export function Beta() { return null; }\n",
    "/crate-b/beta.mjs",
    { refreshRuntimeId: "./scoped-rt.mjs" }
  );

  const simAPath = path.join(dir, "sim-a.mjs");
  const simBPath = path.join(dir, "sim-b.mjs");
  fs.writeFileSync(simAPath, `const __h = { accept() {} };\n${modACode.replaceAll("import.meta.hot", "__h")}`);
  fs.writeFileSync(simBPath, `const __h = { accept() {} };\n${modBCode.replaceAll("import.meta.hot", "__h")}`);

  const prevReg = globalThis.__miresRefreshRegister;
  const prevSig = globalThis.__miresRefreshSig;
  const sentinelReg = () => {};
  const sentinelSig = (t) => t;
  globalThis.__miresRefreshRegister = sentinelReg;
  globalThis.__miresRefreshSig = sentinelSig;
  t.after(() => {
    if (prevReg === undefined) delete globalThis.__miresRefreshRegister;
    else globalThis.__miresRefreshRegister = prevReg;
    if (prevSig === undefined) delete globalThis.__miresRefreshSig;
    else globalThis.__miresRefreshSig = prevSig;
  });

  const rt = await import(pathToFileURL(rtPath).href);
  await import(pathToFileURL(simAPath).href);
  assert.strictEqual(globalThis.__miresRefreshRegister, sentinelReg, "must restore prior __miresRefreshRegister after module A");
  assert.strictEqual(globalThis.__miresRefreshSig, sentinelSig, "must restore prior __miresRefreshSig after module A");

  await import(pathToFileURL(simBPath).href);
  assert.strictEqual(globalThis.__miresRefreshRegister, sentinelReg, "must restore prior __miresRefreshRegister after module B");
  assert.strictEqual(globalThis.__miresRefreshSig, sentinelSig, "must restore prior __miresRefreshSig after module B");

  assert.deepEqual(rt.events, [
    { filename: "/crate-a/alpha.mjs", id: "Alpha", name: "Alpha" },
    { filename: "/crate-b/beta.mjs", id: "Beta", name: "Beta" },
  ]);
});

test("Vite error overlay parses rustc spans, Windows paths, structured JSON, and mires-link file:line diagnostics", async (t) => {
  const fx = createFixtureDir(t);

  // 1. rustc caret arrow
  const rustcLoc = extractErrorLocation(
    "error[E0308]: mismatched types\n  --> src/lib.rs:14:9\n   |\n14 |     let x: i32 = \"hi\";",
    fx.root
  );
  assert.deepEqual(rustcLoc, {
    file: path.resolve(fx.root, "src/lib.rs"),
    line: 14,
    column: 9,
  });

  // 2. Windows drive-letter rustc span
  const winLoc = extractErrorLocation("  --> C:\\proj\\src\\lib.rs:22:5\n", fx.root);
  assert.deepEqual(winLoc, {
    file: "C:\\proj\\src\\lib.rs",
    line: 22,
    column: 5,
  });

  // 3. mires-link structured JSON diagnostic
  const jsonDiag = JSON.stringify({
    level: "error",
    message: "unsupported FFI export",
    file: "src/api.rs",
    line: 31,
    column: 4,
  });
  const jsonLoc = extractErrorLocation(`mires-link failed:\n${jsonDiag}\n`, fx.root);
  assert.deepEqual(jsonLoc, {
    file: path.resolve(fx.root, "src/api.rs"),
    line: 31,
    column: 4,
  });

  // 4. rustc structured JSON diagnostic
  const rustcJson = JSON.stringify({
    reason: "compiler-message",
    message: {
      spans: [{ file_name: "src/app.rs", line_start: 8, column_start: 12, is_primary: true }],
    },
  });
  assert.deepEqual(extractErrorLocation(rustcJson, fx.root), {
    file: path.resolve(fx.root, "src/app.rs"),
    line: 8,
    column: 12,
  });

  // 5. plain `file:line` diagnostic
  const plainLoc = extractErrorLocation("error: failed lowering at src/widget.rs:55", fx.root);
  assert.deepEqual(plainLoc, {
    file: path.resolve(fx.root, "src/widget.rs"),
    line: 55,
    column: 1,
  });

  // 6. Verify buildStart dev startup error also populates `err.loc` on the Vite WebSocket overlay.
  const wsPayloads = [];
  const plugin = miresPlugin({
    crateDir: fx.root,
    execBuild: async () => {
      throw new Error(`error: invalid export at src/lib.rs:9:3`);
    },
  });
  plugin.configResolved({ command: "serve", root: fx.root });
  plugin.configureServer({
    watcher: { add() {}, on() {} },
    moduleGraph: {},
    ws: { send: (p) => wsPayloads.push(p) },
    config: { logger: { error() {} } },
  });
  await plugin.buildStart.call({});
  assert.equal(wsPayloads.length, 1);
  assert.equal(wsPayloads[0].type, "error");
  assert.deepEqual(wsPayloads[0].err.loc, {
    file: path.resolve(fx.root, "src/lib.rs"),
    line: 9,
    column: 3,
  });
  plugin.closeWatcher();
});

test("config() adds Mires output globs to server.watch.ignored while preserving user matchers and handleHotUpdate suppresses emitted outputs", async (t) => {
  const fx = createFixtureDir(t);
  const customOut = path.join(fx.root, "custom-out");
  const customTarget = path.join(fx.root, "custom-target");
  const plugin = miresPlugin({
    crateDir: fx.root,
    outDir: customOut,
    targetDir: customTarget,
    execBuild: async () => fx.report,
  });

  const expectedOutGlob = `${customOut.split(path.sep).join("/")}/**`;
  const expectedTargetGlob = `${path.join(customTarget, "mires").split(path.sep).join("/")}/**`;
  const expectedDefaultGlob = `${path.join(fx.root, "target", "mires").split(path.sep).join("/")}/**`;

  // 1. Default (no user `server.watch.ignored`).
  const basePatch = plugin.config({ root: fx.root });
  assert.ok(basePatch.server.watch.ignored.includes(expectedOutGlob));
  assert.ok(basePatch.server.watch.ignored.includes(expectedTargetGlob));
  assert.ok(basePatch.server.watch.ignored.includes(expectedDefaultGlob));
  assert.ok(basePatch.server.watch.ignored.includes("**/target/mires/**"));

  // 2. Preserves string, RegExp, function, and mixed array matchers without duplicating strings.
  const strPatch = plugin.config({
    root: fx.root,
    server: { watch: { ignored: "**/dist/**" } },
  });
  assert.equal(strPatch.server.watch.ignored[0], "**/dist/**");
  assert.ok(strPatch.server.watch.ignored.includes("**/target/mires/**"));

  const regexMatcher = /\.bak$/;
  const regexPatch = plugin.config({
    root: fx.root,
    server: { watch: { ignored: regexMatcher } },
  });
  assert.strictEqual(regexPatch.server.watch.ignored[0], regexMatcher);
  assert.ok(regexPatch.server.watch.ignored.includes("**/target/mires/**"));

  const fnMatcher = (p) => p.endsWith(".tmp");
  const fnPatch = plugin.config({
    root: fx.root,
    server: { watch: { ignored: fnMatcher } },
  });
  assert.strictEqual(fnPatch.server.watch.ignored[0], fnMatcher);
  assert.ok(fnPatch.server.watch.ignored.includes("**/target/mires/**"));

  const arrPatch = plugin.config({
    root: fx.root,
    server: { watch: { ignored: ["**/target/mires/**", regexMatcher, fnMatcher] } },
  });
  assert.equal(
    arrPatch.server.watch.ignored.filter((x) => x === "**/target/mires/**").length,
    1,
    "duplicate string globs should be deduplicated"
  );
  assert.ok(arrPatch.server.watch.ignored.includes(regexMatcher));
  assert.ok(arrPatch.server.watch.ignored.includes(fnMatcher));

  // 3. `handleHotUpdate` returns `[]` for emitted artifacts, out_dir files, and auto-generated mires-env.d.ts,
  //    and passes through (`undefined`) for user source files.
  plugin.configResolved({ command: "serve", root: fx.root });
  await plugin.buildStart.call({});

  assert.deepEqual(plugin.handleHotUpdate({ file: fx.entryPath }), []);
  assert.deepEqual(plugin.handleHotUpdate({ file: fx.sharedPath }), []);
  assert.deepEqual(plugin.handleHotUpdate({ file: fx.runtimePath }), []);
  assert.deepEqual(plugin.handleHotUpdate({ file: `${fx.entryPath}.map` }), []);
  assert.deepEqual(plugin.handleHotUpdate({ file: path.join(fx.outDir, "demo.d.mts") }), []);
  assert.deepEqual(plugin.handleHotUpdate({ file: path.join(fx.srcDir, "mires-env.d.ts") }), []);
  assert.equal(plugin.handleHotUpdate({ file: path.join(fx.srcDir, "App.tsx") }), undefined);
  assert.equal(plugin.handleHotUpdate({ file: path.join(fx.root, "styles.css") }), undefined);
});

test("split React app HMR excludes shared/runtime chunks from Fast Refresh and sends one targeted js-update for component and shared-helper edits", async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-split-hmr-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));

  const srcDir = path.join(root, "src");
  const outDir = path.join(root, "target", "mires");
  fs.mkdirSync(srcDir, { recursive: true });
  fs.mkdirSync(outDir, { recursive: true });

  const cargoToml = path.join(root, "Cargo.toml");
  const libRs = path.join(srcDir, "lib.rs");
  fs.writeFileSync(cargoToml, '[package]\nname = "native_card"\nversion = "0.1.0"\n');
  fs.writeFileSync(libRs, "// initial\n");

  const entryPath = path.join(outDir, "native_card.mjs");
  const sharedPath = path.join(outDir, "shared.mjs");
  const sharedRuntimePath = path.join(outDir, "shared.runtime.mjs");
  const ssrPath = path.join(outDir, "ssr.mjs");
  const extraSharedPath = path.join(outDir, "extra_shared.mjs");

  fs.writeFileSync(
    entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      'import { click_summary } from "./shared.mjs";',
      'import * as rt from "./shared.runtime.mjs";',
      'export function GreetingCard() { return jsx("button", { children: click_summary(rt.read()) }); }',
      "",
    ].join("\n")
  );
  fs.writeFileSync(
    sharedPath,
    [
      'import * as rt from "./shared.runtime.mjs";',
      'export function click_summary(n) { return rt ? `Clicked ${n} times` : ""; }',
      "",
    ].join("\n")
  );
  fs.writeFileSync(sharedRuntimePath, "export function read() { return 2; }\n");
  fs.writeFileSync(
    ssrPath,
    [
      'import { click_summary } from "./shared.mjs";',
      "export function renderGreetingHtml() { return click_summary(0); }",
      "",
    ].join("\n")
  );
  fs.writeFileSync(extraSharedPath, "export function extraHelper() { return 1; }\n");

  const report = {
    schema: 2,
    package: "native_card",
    profile: "dev",
    format: "esm",
    runtime: "inline",
    out_dir: outDir,
    program: entryPath,
    source_map: null,
    dts: null,
    runtime_file: null,
    package_json: null,
    manifest_path: path.join(outDir, "native_card.artifacts.json"),
    manifest: {
      entries: {
        shared: { kind: "shared", program: "shared.mjs" },
        "shared.runtime": { kind: "shared", program: "shared.runtime.mjs" },
        ssr: { kind: "entry", program: "ssr.mjs" },
      },
      artifacts: {
        "native_card.mjs": { kind: "program", source_map: null },
        "shared.mjs": { kind: "program", source_map: null },
        "shared.runtime.mjs": { kind: "program", source_map: null },
        "ssr.mjs": { kind: "program", source_map: null },
        "extra_shared.mjs": { kind: "program", source_map: null },
      },
    },
    chunks: [
      { name: "shared", kind: "shared", path: sharedPath, source_map: null, dts: null, sha256: "a".repeat(64), bytes: 80 },
      { name: "shared.runtime", kind: "shared", path: sharedRuntimePath, source_map: null, dts: null, sha256: "b".repeat(64), bytes: 40 },
      { name: "ssr", kind: "entry", path: ssrPath, source_map: null, dts: null, sha256: "c".repeat(64), bytes: 80 },
    ],
    external_imports: ["react", "react/jsx-runtime", "react-dom/server"],
    dep_files: [cargoToml, srcDir, libRs],
  };

  const plugin = miresPlugin({
    crateDir: root,
    debounceMs: 10,
    execBuild: async () => report,
  });

  const watcher = new EventEmitter();
  watcher.add = () => {};
  const httpServer = new EventEmitter();
  const invalidatedIds = [];
  const wsPayloads = [];

  const appMod = { id: path.join(srcDir, "App.tsx"), file: path.join(srcDir, "App.tsx"), url: "/src/App.tsx", importers: new Set() };
  const entryMod = { id: entryPath, file: entryPath, url: "/target/mires/native_card.mjs", importers: new Set([appMod]), transformResult: { code: "" } };
  const ssrMod = { id: ssrPath, file: ssrPath, url: "/target/mires/ssr.mjs", importers: new Set(), transformResult: null, ssrTransformResult: { code: "" } };
  const sharedMod = { id: sharedPath, file: sharedPath, url: "/target/mires/shared.mjs", importers: new Set([entryMod, ssrMod]), transformResult: { code: "" } };
  const runtimeMod = { id: sharedRuntimePath, file: sharedRuntimePath, url: "/target/mires/shared.runtime.mjs", importers: new Set([entryMod, sharedMod, ssrMod]), transformResult: { code: "" } };

  const modules = new Map([
    [entryPath, entryMod],
    [sharedPath, sharedMod],
    [sharedRuntimePath, runtimeMod],
    [ssrPath, ssrMod],
  ]);

  plugin.configResolved({ command: "serve", root });
  plugin.configureServer({
    watcher,
    httpServer,
    moduleGraph: {
      getModuleById: (id) => modules.get(id),
      getModulesByFile: (file) => (modules.has(file) ? new Set([modules.get(file)]) : undefined),
      invalidateModule: (mod) => invalidatedIds.push(mod.id),
    },
    ws: { send: (payload) => wsPayloads.push(payload) },
    config: { logger: { error() {} } },
  });
  await plugin.buildStart.call({});

  // Load modules just as Vite does during initial SSR + client hydration.
  const loadedEntry = await plugin.load(entryPath, { ssr: false });
  const loadedShared = await plugin.load(sharedPath, { ssr: false });
  const loadedRuntime = await plugin.load(sharedRuntimePath, { ssr: false });
  const loadedExtraShared = await plugin.load(extraSharedPath, { ssr: false });
  const loadedSsr = await plugin.load(ssrPath, { ssr: true });

  assert.ok(loadedEntry.code.includes("import.meta.hot.accept"), "component entry must be Fast Refresh wrapped");
  assert.ok(!loadedShared.code.includes("import.meta.hot"), "shared chunk must NEVER be Fast Refresh wrapped");
  assert.ok(!loadedRuntime.code.includes("import.meta.hot"), "shared.runtime chunk must NEVER be Fast Refresh wrapped");
  assert.ok(!loadedExtraShared.code.includes("import.meta.hot"), "extra shared manifest artifact must NEVER be Fast Refresh wrapped");
  assert.ok(!loadedSsr.code.includes("import.meta.hot"), "SSR load must NEVER be Fast Refresh wrapped");

  // 1. Edit component label in `native_card.mjs` -> exactly 1 targeted `js-update` for `native_card.mjs`.
  fs.writeFileSync(
    entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      'import { click_summary } from "./shared.mjs";',
      'import * as rt from "./shared.runtime.mjs";',
      'export function GreetingCard() { return jsx("button", { title: "Contact host", children: click_summary(rt.read()) }); }',
      "",
    ].join("\n")
  );
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 1);
  assert.equal(wsPayloads[0].type, "update");
  assert.deepEqual(
    wsPayloads[0].updates.map((u) => u.path),
    ["/target/mires/native_card.mjs"],
    "only the Refresh-wrapped component entry should receive a js-update"
  );
  assert.ok(invalidatedIds.includes(entryPath));
  assert.ok(invalidatedIds.includes(sharedPath));
  assert.ok(invalidatedIds.includes(ssrPath), "SSR chunk is still invalidated for the next server render");
  assert.ok(!invalidatedIds.includes(sharedRuntimePath), "unchanged shared.runtime.mjs must stay cached");

  // 2. Edit shared helper in `shared.mjs` (`Clicked` -> `Pressed`) -> still exactly 1 targeted `js-update` for `native_card.mjs`.
  invalidatedIds.length = 0;
  fs.writeFileSync(
    sharedPath,
    [
      'import * as rt from "./shared.runtime.mjs";',
      'export function click_summary(n) { return rt ? `Pressed ${n} times` : ""; }',
      "",
    ].join("\n")
  );
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 2);
  assert.equal(wsPayloads[1].type, "update");
  assert.deepEqual(wsPayloads[1].updates.map((u) => u.path), ["/target/mires/native_card.mjs"]);
  assert.ok(invalidatedIds.includes(sharedPath), "shared.mjs must be invalidated so entry re-imports fresh helper");
  assert.ok(!invalidatedIds.includes(sharedRuntimePath), "unchanged shared.runtime.mjs must stay cached");

  // 3. Edit that changes `shared.runtime.mjs` -> invalidates runtime and falls back to `full-reload`.
  invalidatedIds.length = 0;
  fs.writeFileSync(sharedRuntimePath, "export function read() { return 3; }\nexport const extra = true;\n");
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 3);
  assert.deepEqual(wsPayloads[2], { type: "full-reload", path: "*" });
  assert.ok(invalidatedIds.includes(sharedRuntimePath), "changed shared.runtime.mjs must be invalidated");

  httpServer.emit("close");
});

test("Vite HMR fails closed to full-reload for non-React logic chunks, removed chunks, removed components, and non-boundary shared importers", async (t) => {
  function setupSplitScenario(name) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), `vite-plugin-mires-fallback-${name}-`));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const srcDir = path.join(root, "src");
    const outDir = path.join(root, "target", "mires");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(outDir, { recursive: true });

    const cargoToml = path.join(root, "Cargo.toml");
    const libRs = path.join(srcDir, "lib.rs");
    fs.writeFileSync(cargoToml, '[package]\nname = "app"\nversion = "0.1.0"\n');
    fs.writeFileSync(libRs, "// rust\n");

    const entryPath = path.join(outDir, "app.mjs");
    const logicPath = path.join(outDir, "logic.mjs");
    const panelPath = path.join(outDir, "panel.mjs");
    const sharedPath = path.join(outDir, "shared.mjs");

    fs.writeFileSync(entryPath, 'import { jsx } from "react/jsx-runtime";\nexport function App() { return jsx("div", {}); }\n');
    fs.writeFileSync(logicPath, "export function add(a, b) { return a + b; }\n");
    fs.writeFileSync(panelPath, 'import { jsx } from "react/jsx-runtime";\nexport function Panel() { return jsx("section", {}); }\n');
    fs.writeFileSync(sharedPath, "export function fmt(n) { return String(n); }\n");

    return { root, srcDir, outDir, cargoToml, libRs, entryPath, logicPath, panelPath, sharedPath };
  }

  // 1. Pure-logic chunk (`virtual:mires/logic`, no React components) imported by user `main.ts`:
  //    must NOT be wrapped in Fast Refresh and must trigger `full-reload` on rebuild.
  {
    const fx = setupSplitScenario("logic");
    const report = {
      program: fx.entryPath,
      out_dir: fx.outDir,
      chunks: [{ name: "logic", kind: "entry", path: fx.logicPath }],
      external_imports: ["react", "react/jsx-runtime"],
      dep_files: [fx.cargoToml, fx.srcDir, fx.libRs],
    };
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const wsPayloads = [];
    const mainTs = { id: path.join(fx.srcDir, "main.ts"), file: path.join(fx.srcDir, "main.ts"), importers: new Set() };
    const entryMod = { id: fx.entryPath, file: fx.entryPath, url: "/target/mires/app.mjs", importers: new Set([mainTs]) };
    const logicMod = { id: fx.logicPath, file: fx.logicPath, url: "/target/mires/logic.mjs", importers: new Set([mainTs]) };
    const modules = new Map([
      [fx.entryPath, entryMod],
      [fx.logicPath, logicMod],
    ]);

    const plugin = miresPlugin({ crateDir: fx.root, debounceMs: 10, execBuild: async () => report });
    plugin.configResolved({ command: "serve", root: fx.root });
    plugin.configureServer({
      watcher,
      moduleGraph: {
        getModuleById: (id) => modules.get(id),
        getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
        invalidateModule() {},
      },
      ws: { send: (p) => wsPayloads.push(p) },
      config: { logger: { error() {} } },
    });
    await plugin.buildStart.call({});

    const loadedEntry = await plugin.load(fx.entryPath);
    const loadedLogic = await plugin.load(fx.logicPath);
    assert.ok(loadedEntry.code.includes("import.meta.hot.accept"));
    assert.ok(!loadedLogic.code.includes("import.meta.hot"), "pure-logic chunk without components must not be Refresh-wrapped");

    watcher.emit("change", fx.libRs);
    await new Promise((r) => setTimeout(r, 45));
    assert.deepEqual(wsPayloads, [{ type: "full-reload", path: "*" }]);
    plugin.closeWatcher();
  }

  // 2. Removed chunk (`panel.mjs` removed in build 2) -> falls back to `full-reload`.
  {
    const fx = setupSplitScenario("removed");
    let includePanel = true;
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const wsPayloads = [];
    const appTsx = { id: path.join(fx.srcDir, "App.tsx"), file: path.join(fx.srcDir, "App.tsx"), importers: new Set() };
    const entryMod = { id: fx.entryPath, file: fx.entryPath, url: "/target/mires/app.mjs", importers: new Set([appTsx]) };
    const panelMod = { id: fx.panelPath, file: fx.panelPath, url: "/target/mires/panel.mjs", importers: new Set([appTsx]) };
    const modules = new Map([
      [fx.entryPath, entryMod],
      [fx.panelPath, panelMod],
    ]);

    const plugin = miresPlugin({
      crateDir: fx.root,
      debounceMs: 10,
      execBuild: async () => ({
        program: fx.entryPath,
        out_dir: fx.outDir,
        chunks: includePanel ? [{ name: "panel", kind: "entry", path: fx.panelPath }] : [],
        external_imports: ["react", "react/jsx-runtime"],
        dep_files: [fx.cargoToml, fx.srcDir, fx.libRs],
      }),
    });
    plugin.configResolved({ command: "serve", root: fx.root });
    plugin.configureServer({
      watcher,
      moduleGraph: {
        getModuleById: (id) => modules.get(id),
        getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
        invalidateModule() {},
      },
      ws: { send: (p) => wsPayloads.push(p) },
      config: { logger: { error() {} } },
    });
    await plugin.buildStart.call({});
    await plugin.load(fx.entryPath);
    await plugin.load(fx.panelPath);

    includePanel = false;
    watcher.emit("change", fx.libRs);
    await new Promise((r) => setTimeout(r, 45));
    assert.deepEqual(wsPayloads, [{ type: "full-reload", path: "*" }]);
    plugin.closeWatcher();
  }

  // 3. Previously wrapped component entry loses all React components on rebuild -> falls back to `full-reload`.
  {
    const fx = setupSplitScenario("lost-component");
    const report = {
      program: fx.entryPath,
      out_dir: fx.outDir,
      chunks: [],
      external_imports: ["react", "react/jsx-runtime"],
      dep_files: [fx.cargoToml, fx.srcDir, fx.libRs],
    };
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const wsPayloads = [];
    const entryMod = { id: fx.entryPath, file: fx.entryPath, url: "/target/mires/app.mjs", importers: new Set() };
    const modules = new Map([[fx.entryPath, entryMod]]);

    const plugin = miresPlugin({ crateDir: fx.root, debounceMs: 10, execBuild: async () => report });
    plugin.configResolved({ command: "serve", root: fx.root });
    plugin.configureServer({
      watcher,
      moduleGraph: {
        getModuleById: (id) => modules.get(id),
        getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
        invalidateModule() {},
      },
      ws: { send: (p) => wsPayloads.push(p) },
      config: { logger: { error() {} } },
    });
    await plugin.buildStart.call({});
    const loadedV1 = await plugin.load(fx.entryPath);
    assert.ok(loadedV1.code.includes("import.meta.hot.accept"));

    fs.writeFileSync(fx.entryPath, "export function plainHelper() { return 1; }\n");
    watcher.emit("change", fx.libRs);
    await new Promise((r) => setTimeout(r, 45));
    assert.deepEqual(wsPayloads, [{ type: "full-reload", path: "*" }]);
    plugin.closeWatcher();
  }

  // 4. Shared chunk imported by a non-boundary user module (`src/direct.ts`) alongside `App` -> falls back to `full-reload`.
  {
    const fx = setupSplitScenario("shared-direct");
    const report = {
      program: fx.entryPath,
      out_dir: fx.outDir,
      chunks: [{ name: "shared", kind: "shared", path: fx.sharedPath }],
      external_imports: ["react", "react/jsx-runtime"],
      dep_files: [fx.cargoToml, fx.srcDir, fx.libRs],
    };
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const wsPayloads = [];
    const directTs = { id: path.join(fx.srcDir, "direct.ts"), file: path.join(fx.srcDir, "direct.ts"), importers: new Set() };
    const entryMod = { id: fx.entryPath, file: fx.entryPath, url: "/target/mires/app.mjs", importers: new Set() };
    const sharedMod = { id: fx.sharedPath, file: fx.sharedPath, url: "/target/mires/shared.mjs", importers: new Set([entryMod, directTs]) };
    const modules = new Map([
      [fx.entryPath, entryMod],
      [fx.sharedPath, sharedMod],
    ]);

    const plugin = miresPlugin({ crateDir: fx.root, debounceMs: 10, execBuild: async () => report });
    plugin.configResolved({ command: "serve", root: fx.root });
    plugin.configureServer({
      watcher,
      moduleGraph: {
        getModuleById: (id) => modules.get(id),
        getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
        invalidateModule() {},
      },
      ws: { send: (p) => wsPayloads.push(p) },
      config: { logger: { error() {} } },
    });
    await plugin.buildStart.call({});
    await plugin.load(fx.entryPath);
    await plugin.load(fx.sharedPath);

    watcher.emit("change", fx.libRs);
    await new Promise((r) => setTimeout(r, 45));
    assert.deepEqual(wsPayloads, [{ type: "full-reload", path: "*" }]);
    plugin.closeWatcher();
  }
});

test("sibling layout resolves relative crateDir against config.root, re-anchors bare/alias imports, and bounds resolveCrateSourceModule", async (t) => {
  const repo = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-sibling-"));
  t.after(() => {
    fs.rmSync(repo, { recursive: true, force: true });
  });

  const webDir = path.join(repo, "web");
  const webUiDir = path.join(webDir, "src", "components", "ui");
  const rustDir = path.join(repo, "rust");
  const rustSrc = path.join(rustDir, "src");
  const rustOut = path.join(rustDir, "target", "mires");
  fs.mkdirSync(path.join(repo, ".git"), { recursive: true });
  fs.mkdirSync(webUiDir, { recursive: true });
  fs.mkdirSync(rustSrc, { recursive: true });
  fs.mkdirSync(rustOut, { recursive: true });

  const buttonPath = path.join(webUiDir, "button.tsx");
  const bridgePath = path.join(rustSrc, "bridge.tsx");
  const secretSibling = path.join(repo, "secret.js");
  const entryPath = path.join(rustOut, "demo.mjs");
  const dtsPath = path.join(rustOut, "demo.d.mts");
  fs.writeFileSync(buttonPath, "export function Button() { return null; }\n");
  fs.writeFileSync(bridgePath, 'import { Check } from "lucide-react";\nexport { Check };\n');
  fs.writeFileSync(secretSibling, "export const secret = 1;\n");
  fs.writeFileSync(
    entryPath,
    'import { useState } from "react";\nimport { Button } from "../web/src/components/ui/button.tsx";\nexport { useState, Button };\n'
  );
  fs.writeFileSync(dtsPath, "export declare function hello(): void;\n");

  const report = {
    schema: 2,
    package: "demo",
    profile: "dev",
    format: "esm",
    runtime: "inline",
    out_dir: rustOut,
    program: entryPath,
    source_map: null,
    dts: dtsPath,
    runtime_file: null,
    package_json: null,
    manifest_path: null,
    manifest: null,
    chunks: [],
    external_imports: ["react", "lucide-react"],
    dep_files: [path.join(rustDir, "Cargo.toml"), bridgePath],
    elapsed_secs: 0.01,
  };

  for (const command of ["serve", "build"]) {
    const buildCalls = [];
    const plugin = miresPlugin({
      crateDir: "../rust",
      execBuild: async (inv) => {
        buildCalls.push(inv);
        return report;
      },
    });

    // 1. `config({ root: webDir })` resolves `../rust` against `webDir` (NOT `process.cwd()`).
    const patch = plugin.config({ root: webDir });
    const allow = patch?.server?.fs?.allow ?? [];
    assert.ok(allow.includes(rustDir), `expected ${rustDir} in server.fs.allow: ${allow}`);
    assert.ok(
      allow.includes(path.join(rustDir, "target")),
      `expected ${path.join(rustDir, "target")} in server.fs.allow: ${allow}`
    );

    plugin.configResolved({ command, root: webDir });
    await plugin.buildStart.call({});
    assert.equal(buildCalls.length, 1);
    assert.equal(buildCalls[0].cwd, rustDir, `execBuild cwd must resolve relative to config.root (${command})`);

    // 2. `resolveCrateSourceModule` resolves both `../web/src/components/ui/button.tsx` and `./src/bridge.tsx`,
    //    while rejecting traversal outside `{crateDir, projectRoot}`.
    assert.equal(
      await plugin.resolveId("../web/src/components/ui/button.tsx", entryPath),
      buttonPath
    );
    assert.equal(
      await plugin.resolveId("../web/src/components/ui/button", entryPath),
      buttonPath
    );
    assert.equal(
      await plugin.resolveId("./src/bridge.tsx", entryPath),
      bridgePath
    );
    assert.equal(await plugin.resolveId("../../etc/passwd", entryPath), null);
    assert.equal(await plugin.resolveId("../secret.js", entryPath), null);

    // 3. Bare specifiers and path aliases re-anchor to `<webDir>/__mires_resolve_anchor__.mjs`
    //    from both out-of-root emitted `.mjs` and crate-local `rust/src/bridge.tsx`.
    const resolveCalls = [];
    const anchorPath = path.join(webDir, "__mires_resolve_anchor__.mjs");
    const ctx = {
      async resolve(source, importer, opts) {
        resolveCalls.push({ source, importer, opts });
        return { id: `/resolved/${source}`, external: source === "react" && opts?.ssr === true };
      },
    };

    const fromArtifact = await plugin.resolveId.call(ctx, "react", entryPath, { ssr: true });
    assert.deepEqual(fromArtifact, { id: "/resolved/react", external: true });
    assert.equal(resolveCalls[0].importer, anchorPath);
    assert.equal(resolveCalls[0].opts.skipSelf, true);
    assert.equal(resolveCalls[0].opts.ssr, true);

    const fromBridgeBare = await plugin.resolveId.call(ctx, "lucide-react", bridgePath, {
      custom: { tag: "vite" },
    });
    assert.deepEqual(fromBridgeBare, { id: "/resolved/lucide-react", external: false });
    assert.equal(resolveCalls[1].importer, anchorPath);
    assert.equal(resolveCalls[1].opts.skipSelf, true);
    assert.deepEqual(resolveCalls[1].opts.custom, { tag: "vite" });

    const fromBridgeAlias = await plugin.resolveId.call(
      ctx,
      "@/components/ui/button",
      `/@fs${bridgePath.startsWith("/") ? "" : "/"}${bridgePath.replace(/\\/g, "/")}?import`
    );
    assert.deepEqual(fromBridgeAlias, {
      id: "/resolved/@/components/ui/button",
      external: false,
    });
    assert.equal(resolveCalls[2].importer, anchorPath);

    // Recursion guard + in-root non-Mires files + non-bare specifiers must NOT re-anchor.
    const countBefore = resolveCalls.length;
    assert.equal(await plugin.resolveId.call(ctx, "react", anchorPath), null);
    assert.equal(
      await plugin.resolveId.call(ctx, "react", path.join(webDir, "src", "App.tsx")),
      null
    );
    assert.equal(await plugin.resolveId.call(ctx, "node:fs", entryPath), null);
    assert.equal(await plugin.resolveId.call(ctx, "virtual:other", entryPath), null);
    assert.equal(await plugin.resolveId.call(ctx, "\0internal", entryPath), null);
    assert.equal(await plugin.resolveId.call(ctx, "/@vite/client", entryPath), null);
    assert.equal(await plugin.resolveId.call(ctx, "https://esm.sh/react", entryPath), null);
    assert.equal(resolveCalls.length, countBefore, "guarded specifiers/importers must not call this.resolve");
  }
});

test("mixed component + loader modules invalidate on non-component changes and propagate HMR or reload", async (t) => {
  // 1. Static extractor classifies components vs non-component exports (loader, clientLoader, action, helpers).
  const mixedSrc = [
    'import { jsx } from "react/jsx-runtime";',
    "export function HomePage() { return jsx('main', {}); }",
    "export async function loader() { return { items: [1, 2] }; }",
    "export const clientLoader = async () => ({ ok: true });",
    "export function action() { return null; }",
    "",
  ].join("\n");
  const parsed = extractModuleExports(mixedSrc);
  assert.equal(parsed.hasNonComponentExports, true);
  assert.deepEqual(
    parsed.components.map((e) => e.exportName),
    ["HomePage"]
  );
  assert.deepEqual(
    parsed.nonComponentExports.map((e) => e.exportName),
    ["loader", "clientLoader", "action"]
  );

  // 2. Runtime `wrapWithReactRefresh` with `performReactRefresh`:
  //    unchanged loader keeps Fast Refresh; changed loader calls `import.meta.hot.invalidate()`
  //    instead of silently swallowing the update with `performReactRefresh()`.
  const rtDir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-mixed-rt-"));
  t.after(() => fs.rmSync(rtDir, { recursive: true, force: true }));
  const mockRtPath = path.join(rtDir, "rt.mjs");
  fs.writeFileSync(
    mockRtPath,
    [
      "export default {",
      "  refreshCount: 0,",
      "  register() {},",
      "  performReactRefresh() { this.refreshCount += 1; },",
      "};",
      "",
    ].join("\n")
  );
  const wrappedMixed = wrapWithReactRefresh(
    [
      "export function HomePage() { return null; }",
      "export async function clientLoader() { return 1; }",
      "",
    ].join("\n"),
    "/dist/mixed.mjs",
    { refreshRuntimeId: "./rt.mjs" }
  );
  const simMixedPath = path.join(rtDir, "sim-mixed.mjs");
  fs.writeFileSync(
    simMixedPath,
    [
      "let __acceptCb = null;",
      "export const __invalidations = [];",
      "const __mockHot = {",
      "  accept(cb) { __acceptCb = cb; },",
      "  invalidate(msg) { __invalidations.push(msg); },",
      "};",
      "export function __triggerAccept(next) { if (__acceptCb) __acceptCb(next); }",
      wrappedMixed.replaceAll("import.meta.hot", "__mockHot"),
    ].join("\n")
  );
  const prevReg = globalThis.__miresRefreshRegister;
  t.after(() => {
    if (prevReg === undefined) delete globalThis.__miresRefreshRegister;
    else globalThis.__miresRefreshRegister = prevReg;
  });
  const rt = (await import(pathToFileURL(mockRtPath).href)).default;
  const simMixed = await import(pathToFileURL(simMixedPath).href);

  // Unchanged `clientLoader` reference -> Fast Refresh runs.
  simMixed.__triggerAccept({ HomePage: () => null, clientLoader: simMixed.clientLoader });
  assert.equal(rt.refreshCount, 1);
  assert.deepEqual(simMixed.__invalidations, []);

  // Changed `clientLoader` reference -> invalidates instead of swallowing with performReactRefresh.
  simMixed.__triggerAccept({ HomePage: () => null, clientLoader: async () => 2 });
  assert.equal(rt.refreshCount, 1, "must not call performReactRefresh when non-component export changed");
  assert.equal(simMixed.__invalidations.length, 1);
  assert.match(simMixed.__invalidations[0], /clientLoader/);

  // 3. Single-file mixed module in Vite:
  //    (a) Imported by a React Router v7 self-accepting route (`routes/home.tsx`, `isSelfAccepting: true`)
  //        -> propagates `js-update` to `routes/home.tsx` (NOT self-accepting `demo.mjs`) so route `revalidate()` runs.
  //    (b) Imported by plain `createBrowserRouter` (`router.tsx`, not self-accepting)
  //        -> fails closed to `full-reload` instead of serving stale loader data.
  for (const isRouteBoundary of [true, false]) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-mixed-vite-"));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const srcDir = path.join(root, "src");
    const outDir = path.join(root, "target", "mires");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(outDir, { recursive: true });

    const cargoToml = path.join(root, "Cargo.toml");
    const libRs = path.join(srcDir, "lib.rs");
    const entryPath = path.join(outDir, "app.mjs");
    fs.writeFileSync(cargoToml, '[package]\nname = "app"\nversion = "0.1.0"\n');
    fs.writeFileSync(libRs, "// v1\n");
    fs.writeFileSync(
      entryPath,
      [
        'import { jsx } from "react/jsx-runtime";',
        "export function HomePage() { return jsx('h1', { children: 'v1' }); }",
        "export async function clientLoader() { return { count: 1 }; }",
        "",
      ].join("\n")
    );

    const report = {
      program: entryPath,
      out_dir: outDir,
      chunks: [],
      external_imports: ["react", "react/jsx-runtime"],
      dep_files: [cargoToml, srcDir, libRs],
    };
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const wsPayloads = [];
    const invalidatedIds = [];

    const routePath = path.join(srcDir, isRouteBoundary ? "routes/home.tsx" : "router.tsx");
    const routeMod = {
      id: routePath,
      file: routePath,
      url: isRouteBoundary ? "/src/routes/home.tsx" : "/src/router.tsx",
      isSelfAccepting: isRouteBoundary,
      importers: new Set(),
    };
    const entryMod = {
      id: entryPath,
      file: entryPath,
      url: "/target/mires/app.mjs",
      importers: new Set([routeMod]),
    };
    const modules = new Map([[entryPath, entryMod]]);

    const plugin = miresPlugin({ crateDir: root, debounceMs: 10, execBuild: async () => report });
    plugin.configResolved({ command: "serve", root });
    plugin.configureServer({
      watcher,
      moduleGraph: {
        getModuleById: (id) => modules.get(id),
        getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
        invalidateModule: (mod) => invalidatedIds.push(mod.id),
      },
      ws: { send: (p) => wsPayloads.push(p) },
      config: { logger: { error() {} } },
    });
    await plugin.buildStart.call({});
    await plugin.load(entryPath);

    // Edit loader in app.mjs
    fs.writeFileSync(
      entryPath,
      [
        'import { jsx } from "react/jsx-runtime";',
        "export function HomePage() { return jsx('h1', { children: 'v1' }); }",
        "export async function clientLoader() { return { count: 2 }; }",
        "",
      ].join("\n")
    );
    watcher.emit("change", libRs);
    await new Promise((r) => setTimeout(r, 45));

    assert.equal(wsPayloads.length, 1);
    if (isRouteBoundary) {
      assert.equal(wsPayloads[0].type, "update");
      assert.deepEqual(
        wsPayloads[0].updates.map((u) => u.path),
        ["/src/routes/home.tsx"],
        "mixed module must propagate js-update to self-accepting route boundary, not swallow at app.mjs"
      );
      assert.ok(invalidatedIds.includes(entryPath));
      assert.ok(invalidatedIds.includes(routePath));
    } else {
      assert.deepEqual(wsPayloads[0], { type: "full-reload", path: "*" });
    }
    plugin.closeWatcher();
  }

  // 4. `--dev-esm` `.parts/` mixed barrel:
  //    - editing ONLY the component-only part keeps Fast Refresh without invalidating loader part
  //    - editing the loader part propagates to self-accepting route boundary (not component Fast Refresh)
  {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-mixed-parts-"));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const srcDir = path.join(root, "src");
    const outDir = path.join(root, "target", "mires");
    const partsDir = path.join(outDir, "app.parts");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(partsDir, { recursive: true });

    const cargoToml = path.join(root, "Cargo.toml");
    const libRs = path.join(srcDir, "lib.rs");
    const entryPath = path.join(outDir, "app.mjs");
    const partCompPath = path.join(partsDir, "p_home_00.mjs");
    const partLoaderPath = path.join(partsDir, "p_loader_01.mjs");

    fs.writeFileSync(cargoToml, '[package]\nname = "app"\nversion = "0.1.0"\n');
    fs.writeFileSync(libRs, "// v1\n");
    fs.writeFileSync(
      partCompPath,
      'import { jsx } from "react/jsx-runtime";\nexport function HomePage() { return jsx("div", { children: "v1" }); }\n'
    );
    fs.writeFileSync(partLoaderPath, "export async function loader() { return { v: 1 }; }\n");
    fs.writeFileSync(
      entryPath,
      [
        'export { HomePage } from "./app.parts/p_home_00.mjs";',
        'export { loader } from "./app.parts/p_loader_01.mjs";',
        "",
      ].join("\n")
    );

    const report = {
      program: entryPath,
      out_dir: outDir,
      chunks: [],
      external_imports: ["react", "react/jsx-runtime"],
      dep_files: [cargoToml, srcDir, libRs],
    };
    const watcher = new EventEmitter();
    watcher.add = () => {};
    const wsPayloads = [];
    const invalidatedIds = [];

    const routeMod = {
      id: path.join(srcDir, "routes", "home.tsx"),
      file: path.join(srcDir, "routes", "home.tsx"),
      url: "/src/routes/home.tsx",
      isSelfAccepting: true,
      importers: new Set(),
    };
    const entryMod = { id: entryPath, file: entryPath, url: "/target/mires/app.mjs", importers: new Set([routeMod]) };
    const partCompMod = { id: partCompPath, file: partCompPath, url: "/target/mires/app.parts/p_home_00.mjs", importers: new Set([entryMod]) };
    const partLoaderMod = { id: partLoaderPath, file: partLoaderPath, url: "/target/mires/app.parts/p_loader_01.mjs", importers: new Set([entryMod]) };
    const modules = new Map([
      [entryPath, entryMod],
      [partCompPath, partCompMod],
      [partLoaderPath, partLoaderMod],
    ]);

    const plugin = miresPlugin({ crateDir: root, debounceMs: 10, execBuild: async () => report });
    plugin.configResolved({ command: "serve", root });
    plugin.configureServer({
      watcher,
      moduleGraph: {
        getModuleById: (id) => modules.get(id),
        getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
        invalidateModule: (mod) => invalidatedIds.push(mod.id),
      },
      ws: { send: (p) => wsPayloads.push(p) },
      config: { logger: { error() {} } },
    });
    await plugin.buildStart.call({});
    await plugin.load(entryPath);
    await plugin.load(partCompPath);
    await plugin.load(partLoaderPath);

    // Edit ONLY component-only part -> targeted Fast Refresh for p_home_00.mjs, loader part untouched.
    fs.writeFileSync(
      partCompPath,
      'import { jsx } from "react/jsx-runtime";\nexport function HomePage() { return jsx("div", { children: "v2" }); }\n'
    );
    watcher.emit("change", libRs);
    await new Promise((r) => setTimeout(r, 45));

    assert.equal(wsPayloads.length, 1);
    assert.equal(wsPayloads[0].type, "update");
    assert.deepEqual(
      wsPayloads[0].updates.map((u) => u.path),
      ["/target/mires/app.parts/p_home_00.mjs"]
    );
    assert.ok(!invalidatedIds.includes(partLoaderPath), "unchanged loader part must stay cached");

    // Edit loader part -> propagates to self-accepting route boundary `/src/routes/home.tsx`.
    invalidatedIds.length = 0;
    fs.writeFileSync(partLoaderPath, "export async function loader() { return { v: 2 }; }\n");
    watcher.emit("change", libRs);
    await new Promise((r) => setTimeout(r, 45));

    assert.equal(wsPayloads.length, 2);
    assert.equal(wsPayloads[1].type, "update");
    assert.deepEqual(
      wsPayloads[1].updates.map((u) => u.path),
      ["/src/routes/home.tsx"]
    );
    assert.ok(invalidatedIds.includes(partLoaderPath));
    assert.ok(invalidatedIds.includes(routeMod.id));
    plugin.closeWatcher();
  }
});

test("SSR-only chunk HMR preserves Fast Refresh when unchanged, reloads when SSR chunk bytes change, and invalidates Vite 6 server.environments", async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-ssr-env-hmr-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));

  const srcDir = path.join(root, "src");
  const outDir = path.join(root, "target", "mires");
  fs.mkdirSync(srcDir, { recursive: true });
  fs.mkdirSync(outDir, { recursive: true });

  const cargoToml = path.join(root, "Cargo.toml");
  const libRs = path.join(srcDir, "lib.rs");
  const clientEntryPath = path.join(outDir, "app.mjs");
  const loadersPath = path.join(outDir, "loaders.mjs");

  fs.writeFileSync(cargoToml, '[package]\nname = "app"\nversion = "0.1.0"\n');
  fs.writeFileSync(libRs, "// v1\n");
  fs.writeFileSync(
    clientEntryPath,
    'import { jsx } from "react/jsx-runtime";\nexport function Dashboard() { return jsx("section", { children: "v1" }); }\n'
  );
  fs.writeFileSync(
    loadersPath,
    "export async function loadDashboard() { return { heading: 'v1' }; }\n"
  );

  const report = {
    program: clientEntryPath,
    out_dir: outDir,
    chunks: [{ name: "loaders", kind: "entry", path: loadersPath }],
    external_imports: ["react", "react/jsx-runtime"],
    dep_files: [cargoToml, srcDir, libRs],
  };

  // Vite 6/8 Environment API server (`server.environments.client` + `server.environments.ssr`,
  // without legacy `server.moduleGraph`).
  const watcher = new EventEmitter();
  watcher.add = () => {};
  const wsPayloads = [];
  const clientInvalidated = [];
  const ssrInvalidated = [];

  const appTsx = { id: path.join(srcDir, "App.tsx"), file: path.join(srcDir, "App.tsx"), importers: new Set() };
  const clientAppMod = { id: clientEntryPath, file: clientEntryPath, url: "/target/mires/app.mjs", importers: new Set([appTsx]) };
  const ssrAppShadowMod = { id: clientEntryPath, file: clientEntryPath, url: "/target/mires/app.mjs", importers: new Set() };
  const ssrLoadersMod = { id: loadersPath, file: loadersPath, url: "/target/mires/loaders.mjs", importers: new Set() };

  const clientModules = new Map([[clientEntryPath, clientAppMod]]);
  const ssrModules = new Map([
    [clientEntryPath, ssrAppShadowMod],
    [loadersPath, ssrLoadersMod],
  ]);

  const plugin = miresPlugin({ crateDir: root, debounceMs: 10, execBuild: async () => report });
  plugin.configResolved({ command: "serve", root });
  plugin.configureServer({
    watcher,
    environments: {
      client: {
        config: { consumer: "client" },
        moduleGraph: {
          getModuleById: (id) => clientModules.get(id),
          getModulesByFile: (f) => (clientModules.has(f) ? new Set([clientModules.get(f)]) : undefined),
          invalidateModule: (mod) => clientInvalidated.push(mod.id),
        },
      },
      ssr: {
        config: { consumer: "server" },
        moduleGraph: {
          getModuleById: (id) => ssrModules.get(id),
          getModulesByFile: (f) => (ssrModules.has(f) ? new Set([ssrModules.get(f)]) : undefined),
          invalidateModule: (mod) => ssrInvalidated.push(mod.id),
        },
      },
    },
    ws: { send: (p) => wsPayloads.push(p) },
    config: { logger: { error() {} } },
  });
  await plugin.buildStart.call({});

  // Initial client & Vite 6 server-environment loads.
  await plugin.load.call({ environment: { config: { consumer: "client" } } }, clientEntryPath);
  await plugin.load.call({ environment: { config: { consumer: "server" } } }, clientEntryPath);
  await plugin.load.call({ environment: { config: { consumer: "server" } } }, loadersPath);

  // 1. Edit ONLY client component (`loaders.mjs` bytes unchanged):
  //    invalidates both client and ssr environments, preserves targeted client Fast Refresh!
  fs.writeFileSync(
    clientEntryPath,
    'import { jsx } from "react/jsx-runtime";\nexport function Dashboard() { return jsx("section", { children: "v2" }); }\n'
  );
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 1);
  assert.equal(wsPayloads[0].type, "update");
  assert.deepEqual(
    wsPayloads[0].updates.map((u) => u.path),
    ["/target/mires/app.mjs"],
    "unchanged SSR-only loaders chunk must preserve client Fast Refresh"
  );
  assert.ok(clientInvalidated.includes(clientEntryPath), "Vite 6 client environment must be invalidated");
  assert.ok(ssrInvalidated.includes(clientEntryPath), "Vite 6 ssr environment must be invalidated");
  assert.ok(ssrInvalidated.includes(loadersPath), "Vite 6 ssr environment loaders chunk must be invalidated");

  // 2. Edit SSR-only server loader (`loaders.mjs` bytes CHANGED):
  //    invalidates `server.environments.ssr` AND triggers full-reload (NOT client-only Fast Refresh)!
  clientInvalidated.length = 0;
  ssrInvalidated.length = 0;
  fs.writeFileSync(
    loadersPath,
    "export async function loadDashboard() { return { heading: 'v2-from-rust-loader' }; }\n"
  );
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 2);
  assert.deepEqual(
    wsPayloads[1],
    { type: "full-reload", path: "*" },
    "changed SSR-only loader chunk must NOT be silently covered by client Refresh boundaries"
  );
  assert.ok(ssrInvalidated.includes(loadersPath), "changed SSR loader must be invalidated in server.environments.ssr");
  plugin.closeWatcher();
});

test("computeNonComponentExportFingerprints tracks two-phase static reassignments, cyclic Object.assign, and opaque top-level calls while ignoring harmless markers", () => {
  // 1. Direct two-phase static reassignment (`let S; S = 1;` -> `let S; S = 2;`).
  const v1 = [
    "let S;",
    "S = 1;",
    "__rt._bv_enable;",
    "export function getS() { return S; }",
    "export function App() { return 'v1'; }",
    "",
  ].join("\n");
  const v1CompEdit = [
    "let S;",
    "S = 1;",
    "__rt._bv_enable;",
    "export function getS() { return S; }",
    "export function App() { return 'v2'; }",
    "",
  ].join("\n");
  const v2 = [
    "let S;",
    "S = 2;",
    "__rt._bv_enable;",
    "export function getS() { return S; }",
    "export function App() { return 'v1'; }",
    "",
  ].join("\n");

  const fp1 = computeNonComponentExportFingerprints(v1);
  const fp1CompEdit = computeNonComponentExportFingerprints(v1CompEdit);
  const fp2 = computeNonComponentExportFingerprints(v2);
  assert.ok(nonComponentFingerprintsEqual(fp1, fp1CompEdit), "component-only edit should keep getS fingerprint identical");
  assert.ok(!nonComponentFingerprintsEqual(fp1, fp2), "editing top-level S = 1 -> S = 2 must change getS fingerprint");

  // 2. Member/index reassignment (`S.x = ...`, `S[0] = ...`) and two-phase cyclic `Object.assign`.
  const cyclicV1 = [
    "let A = {};",
    "let B = {};",
    "A.inner = {};",
    "Object.assign(A.inner, { v: 1 });",
    "Object.assign(A, { next: B, inner: A.inner });",
    "Object.assign(B, { next: A });",
    "export function readCyclic() { return A; }",
    "export function App() { return 'v1'; }",
    "",
  ].join("\n");
  const cyclicV2 = cyclicV1.replace("{ v: 1 }", "{ v: 2 }");
  const cyclicCompEdit = cyclicV1.replace("'v1'", "'v2'");
  const cfp1 = computeNonComponentExportFingerprints(cyclicV1);
  const cfp2 = computeNonComponentExportFingerprints(cyclicV2);
  const cfpComp = computeNonComponentExportFingerprints(cyclicCompEdit);
  assert.ok(nonComponentFingerprintsEqual(cfp1, cfpComp), "component-only edit must not invalidate readCyclic");
  assert.ok(!nonComponentFingerprintsEqual(cfp1, cfp2), "editing cyclic Object.assign target must invalidate readCyclic");

  // 3. Unrecognized top-level init call (`init_foo();`) fails closed on editing either the call or callee body.
  const opaqueV1 = [
    "let state = 0;",
    "function init_foo() { state = 1; }",
    "init_foo();",
    "export function loader() { return state; }",
    "export function App() { return 'v1'; }",
    "",
  ].join("\n");
  const opaqueCallEdit = opaqueV1.replace("init_foo();", "init_foo(1);");
  const opaqueCalleeEdit = opaqueV1.replace("state = 1;", "state = 2;");
  const opaqueCompEdit = opaqueV1.replace("'v1'", "'v2'");
  const ofp1 = computeNonComponentExportFingerprints(opaqueV1);
  assert.ok(
    nonComponentFingerprintsEqual(ofp1, computeNonComponentExportFingerprints(opaqueCompEdit)),
    "component-only edit preserves fingerprint even with opaque init statement"
  );
  assert.ok(
    !nonComponentFingerprintsEqual(ofp1, computeNonComponentExportFingerprints(opaqueCallEdit)),
    "editing unrecognized top-level call must change non-component export fingerprint"
  );
  assert.ok(
    !nonComponentFingerprintsEqual(ofp1, computeNonComponentExportFingerprints(opaqueCalleeEdit)),
    "editing body of function invoked by opaque top-level call must change non-component export fingerprint"
  );
});

test("wrapWithReactRefresh uses null-prototype maps so Object.prototype export names like toString do not collide", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-proto-key-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  const rtPath = path.join(dir, "rt.mjs");
  fs.writeFileSync(
    rtPath,
    [
      "export const state = { updates: [] };",
      "export function getRefreshReg() { return () => {}; }",
      "export function validateRefreshBoundaryAndEnqueueUpdate(id, prev, next) {",
      "  state.updates.push({",
      "    prevProto: Object.getPrototypeOf(prev),",
      "    nextProto: Object.getPrototypeOf(next),",
      "    prevKeys: Object.keys(prev),",
      "    nextKeys: Object.keys(next),",
      "  });",
      "  return undefined;",
      "}",
      "",
    ].join("\n")
  );

  // Case A: Module initially exports only `App`, then adds `toString` non-component export in next reload.
  const wrappedAdd = wrapWithReactRefresh(
    "export function App() { return null; }\n",
    "/dist/add-tostring.mjs",
    { refreshRuntimeId: "./rt.mjs" }
  );
  assert.ok(wrappedAdd.includes("const __miresPrevComps = Object.create(null);"));
  assert.ok(wrappedAdd.includes("const __miresPrevNonComps = Object.create(null);"));

  const simAddPath = path.join(dir, "sim-add.mjs");
  fs.writeFileSync(
    simAddPath,
    [
      "let __acceptCb = null;",
      "export const __invalidations = [];",
      "const __mockHot = { accept(cb) { __acceptCb = cb; }, invalidate(msg) { __invalidations.push(msg); } };",
      "export function __triggerAccept(next) { if (__acceptCb) __acceptCb(next); }",
      wrappedAdd.replaceAll("import.meta.hot", "__mockHot"),
    ].join("\n")
  );

  // Case B: Module exports `App` and `toString` constant, then removes or edits `toString`.
  const wrappedExisting = wrapWithReactRefresh(
    "export function App() { return null; }\nexport const toString = 'v1';\n",
    "/dist/has-tostring.mjs",
    { refreshRuntimeId: "./rt.mjs" }
  );
  const simExistingPath = path.join(dir, "sim-existing.mjs");
  fs.writeFileSync(
    simExistingPath,
    [
      "let __acceptCb = null;",
      "export const __invalidations = [];",
      "const __mockHot = { accept(cb) { __acceptCb = cb; }, invalidate(msg) { __invalidations.push(msg); } };",
      "export function __triggerAccept(next) { if (__acceptCb) __acceptCb(next); }",
      wrappedExisting.replaceAll("import.meta.hot", "__mockHot"),
    ].join("\n")
  );

  const prevReg = globalThis.__miresRefreshRegister;
  const prevSig = globalThis.__miresRefreshSig;
  t.after(() => {
    if (prevReg === undefined) delete globalThis.__miresRefreshRegister;
    else globalThis.__miresRefreshRegister = prevReg;
    if (prevSig === undefined) delete globalThis.__miresRefreshSig;
    else globalThis.__miresRefreshSig = prevSig;
  });

  const rt = await import(pathToFileURL(rtPath).href);
  const simAdd = await import(pathToFileURL(simAddPath).href);
  const simExisting = await import(pathToFileURL(simExistingPath).href);

  // Adding a non-component `toString` export MUST NOT collide with `Object.prototype.toString`.
  simAdd.__triggerAccept({ App: () => null, toString: "newly-added" });
  assert.equal(simAdd.__invalidations.length, 1);
  assert.match(simAdd.__invalidations[0], /toString/);
  assert.equal(rt.state.updates[0].prevProto, null);
  assert.equal(rt.state.updates[0].nextProto, null);
  assert.ok(rt.state.updates[0].nextKeys.includes("toString"));

  // Keeping `toString` unchanged preserves Fast Refresh.
  simExisting.__triggerAccept({ App: () => null, toString: "v1" });
  assert.deepEqual(simExisting.__invalidations, []);

  // Removing `toString` from `__nextExports` MUST invalidate (not match `Object.prototype.toString`).
  simExisting.__triggerAccept({ App: () => null });
  assert.equal(simExisting.__invalidations.length, 1);
  assert.match(simExisting.__invalidations[0], /toString/);
});

test("wrapWithReactRefresh honors precomputed nonComponentFingerprints (including explicit null) without re-lexing", () => {
  const sample = [
    "export function App() { return null; }",
    "export function loader() { return 1; }",
    "",
  ].join("\n");

  const precomputed = Object.assign(Object.create(null), { loader: "deadbeef_precomputed" });
  const wrappedWithPre = wrapWithReactRefresh(sample, "/dist/pre.mjs", {
    components: [{ localName: "App", exportName: "App" }],
    nonComponentExports: [{ localName: "loader", exportName: "loader" }],
    hasOpaqueNonComponentExports: false,
    componentFactories: [],
    nonComponentFingerprints: precomputed,
  });
  assert.ok(
    wrappedWithPre.includes('{"loader":"deadbeef_precomputed"}'),
    `expected precomputed fingerprints to be embedded verbatim:\n${wrappedWithPre}`
  );

  // Explicit `nonComponentFingerprints: null` must be honored as `null` rather than re-computed.
  const wrappedWithNull = wrapWithReactRefresh(sample, "/dist/pre-null.mjs", {
    components: [{ localName: "App", exportName: "App" }],
    nonComponentExports: [{ localName: "loader", exportName: "loader" }],
    hasOpaqueNonComponentExports: false,
    componentFactories: [],
    nonComponentFingerprints: null,
  });
  assert.ok(
    wrappedWithNull.includes("const __miresOwnNonCompDigests = null;"),
    `expected explicit null nonComponentFingerprints to emit null:\n${wrappedWithNull}`
  );
});

test("unloaded module in Vite moduleGraph inspects disk metadata and fails closed for mixed or non-component modules", async (t) => {
  const fx = createFixtureDir(t);
  // Mixed module on disk that has NEVER been passed through `plugin.load()`.
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      "export function App() { return jsx('div', {}); }",
      "export async function loader() { return 1; }",
      "",
    ].join("\n")
  );
  const reactReport = {
    ...fx.report,
    chunks: [],
    external_imports: ["react", "react/jsx-runtime"],
  };

  const watcher = new EventEmitter();
  watcher.add = () => {};
  const wsPayloads = [];
  const entryMod = { id: fx.entryPath, file: fx.entryPath, url: "/@fs/dist/demo.mjs", importers: new Set() };
  const modules = new Map([[fx.entryPath, entryMod]]);

  const plugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 10,
    execBuild: async () => reactReport,
  });
  plugin.configResolved({ command: "serve", root: fx.root });
  plugin.configureServer({
    watcher,
    moduleGraph: {
      getModuleById: (id) => modules.get(id),
      getModulesByFile: (f) => (modules.has(f) ? new Set([modules.get(f)]) : undefined),
      invalidateModule() {},
    },
    ws: { send: (p) => wsPayloads.push(p) },
    config: { logger: { error() {} } },
  });
  await plugin.buildStart.call({});

  // Unloaded mixed module must NOT unconditionally be treated as a pure Refresh boundary.
  watcher.emit("change", fx.libRs);
  await new Promise((r) => setTimeout(r, 45));
  assert.deepEqual(wsPayloads, [{ type: "full-reload", path: "*" }]);
  plugin.closeWatcher();
});

test("selective .parts/*.mjs invalidation skips unchanged partitions, invalidates dirty parts, and propagates non-boundary dirty parts to boundary importers", async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vite-plugin-mires-selective-parts-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));

  const srcDir = path.join(root, "src");
  const outDir = path.join(root, "target", "mires");
  const partsDir = path.join(outDir, "demo.parts");
  fs.mkdirSync(srcDir, { recursive: true });
  fs.mkdirSync(partsDir, { recursive: true });

  const cargoToml = path.join(root, "Cargo.toml");
  const libRs = path.join(srcDir, "lib.rs");
  fs.writeFileSync(cargoToml, '[package]\nname = "demo"\nversion = "0.1.0"\n');
  fs.writeFileSync(libRs, "// rust\n");

  const entryPath = path.join(outDir, "demo.mjs");
  const runtimePartPath = path.join(partsDir, "runtime.mjs");
  const globalsPartPath = path.join(partsDir, "globals.mjs");
  const appPartPath = path.join(partsDir, "p_demo_00.mjs");
  const counterPartPath = path.join(partsDir, "p_demo_01.mjs");
  const helperPartPath = path.join(partsDir, "p_helper_02.mjs");
  const corePartPath = path.join(partsDir, "p_core_03.mjs");
  const ssrPartPath = path.join(partsDir, "p_ssr_04.mjs");
  const plainPartPath = path.join(partsDir, "p_plain_05.mjs");
  const plainUnchangedPath = path.join(partsDir, "p_plain_06.mjs");
  const cycAPath = path.join(partsDir, "p_cyc_a.mjs");
  const cycBPath = path.join(partsDir, "p_cyc_b.mjs");

  const hashLine = (hex32) => `// mires-dev-hash:${hex32}\n`;

  fs.writeFileSync(
    entryPath,
    [
      'import { App } from "./demo.parts/p_demo_00.mjs";',
      'import { Counter } from "./demo.parts/p_demo_01.mjs";',
      'import "./demo.parts/globals.mjs";',
      "export { App, Counter };",
      "",
    ].join("\n")
  );
  fs.writeFileSync(runtimePartPath, `${hashLine("0".repeat(32))}export const __rt = {};\n`);
  fs.writeFileSync(globalsPartPath, `${hashLine("1".repeat(32))}export const TITLE = "v1";\n`);
  fs.writeFileSync(
    appPartPath,
    `${hashLine("a".repeat(32))}import { jsx } from "react/jsx-runtime";\nexport function App() { return jsx("h1", { children: "v1" }); }\n`
  );
  fs.writeFileSync(
    counterPartPath,
    `${hashLine("b".repeat(32))}import { jsx } from "react/jsx-runtime";\nimport { fmt } from "./p_helper_02.mjs";\nexport function Counter() { return jsx("span", { children: fmt(1) }); }\n`
  );
  fs.writeFileSync(
    helperPartPath,
    `${hashLine("c".repeat(32))}export function fmt(n) { return "n=" + n; }\n`
  );
  fs.writeFileSync(
    corePartPath,
    `${hashLine("d".repeat(32))}export function core_id(x) { return x; }\n`
  );
  fs.writeFileSync(
    ssrPartPath,
    `${hashLine("e".repeat(32))}import { fmt } from "./p_helper_02.mjs";\nexport function renderSsr() { return fmt(0); }\n`
  );
  // Non-header `.parts/*.mjs` fixtures verify sha256 fallback when `// mires-dev-hash:` is absent.
  fs.writeFileSync(plainPartPath, "export function plainA() { return 1; }\n");
  fs.writeFileSync(plainUnchangedPath, "export function plainB() { return 2; }\n");
  // Mutually recursive non-boundary partitions verify upward invalidation terminates on cycles.
  fs.writeFileSync(cycAPath, `${hashLine("f".repeat(32))}export function cycA() { return 1; }\n`);
  fs.writeFileSync(cycBPath, `${hashLine("9".repeat(32))}export function cycB() { return 2; }\n`);

  const report = {
    schema: 2,
    package: "demo",
    profile: "dev",
    format: "esm",
    runtime: "inline",
    out_dir: outDir,
    program: entryPath,
    source_map: null,
    dts: null,
    runtime_file: null,
    package_json: null,
    manifest_path: null,
    manifest: null,
    chunks: [],
    external_imports: ["react", "react/jsx-runtime"],
    dep_files: [cargoToml, srcDir, libRs],
  };

  const watcher = new EventEmitter();
  watcher.add = () => {};
  const httpServer = new EventEmitter();
  const invalidatedIds = [];
  const wsPayloads = [];

  const appTsx = { id: path.join(srcDir, "App.tsx"), file: path.join(srcDir, "App.tsx"), importers: new Set() };
  const entryMod = { id: entryPath, file: entryPath, url: "/target/mires/demo.mjs", importers: new Set([appTsx]), transformResult: { code: "" } };
  const runtimeMod = { id: runtimePartPath, file: runtimePartPath, url: "/target/mires/demo.parts/runtime.mjs", importers: new Set([entryMod]), transformResult: { code: "" } };
  const globalsMod = { id: globalsPartPath, file: globalsPartPath, url: "/target/mires/demo.parts/globals.mjs", importers: new Set([entryMod]), transformResult: { code: "" } };
  const appPartMod = { id: appPartPath, file: appPartPath, url: "/target/mires/demo.parts/p_demo_00.mjs", importers: new Set([entryMod]), transformResult: { code: "" } };
  const counterPartMod = { id: counterPartPath, file: counterPartPath, url: "/target/mires/demo.parts/p_demo_01.mjs", importers: new Set([entryMod]), transformResult: { code: "" } };
  const ssrPartMod = { id: ssrPartPath, file: ssrPartPath, url: "/target/mires/demo.parts/p_ssr_04.mjs", importers: new Set(), transformResult: null, ssrTransformResult: { code: "" } };
  const helperPartMod = { id: helperPartPath, file: helperPartPath, url: "/target/mires/demo.parts/p_helper_02.mjs", importers: new Set([counterPartMod, ssrPartMod]), transformResult: { code: "" } };
  const corePartMod = { id: corePartPath, file: corePartPath, url: "/target/mires/demo.parts/p_core_03.mjs", importers: new Set([appPartMod, counterPartMod]), transformResult: { code: "" } };
  const plainPartMod = { id: plainPartPath, file: plainPartPath, url: "/target/mires/demo.parts/p_plain_05.mjs", importers: new Set([appPartMod]), transformResult: { code: "" } };
  const plainUnchangedMod = { id: plainUnchangedPath, file: plainUnchangedPath, url: "/target/mires/demo.parts/p_plain_06.mjs", importers: new Set([counterPartMod]), transformResult: { code: "" } };
  const cycAMod = { id: cycAPath, file: cycAPath, url: "/target/mires/demo.parts/p_cyc_a.mjs", importers: new Set([appPartMod]), transformResult: { code: "" } };
  const cycBMod = { id: cycBPath, file: cycBPath, url: "/target/mires/demo.parts/p_cyc_b.mjs", importers: new Set([cycAMod]), transformResult: { code: "" } };
  cycAMod.importers.add(cycBMod);

  const modules = new Map([
    [entryPath, entryMod],
    [runtimePartPath, runtimeMod],
    [globalsPartPath, globalsMod],
    [appPartPath, appPartMod],
    [counterPartPath, counterPartMod],
    [helperPartPath, helperPartMod],
    [corePartPath, corePartMod],
    [ssrPartPath, ssrPartMod],
    [plainPartPath, plainPartMod],
    [plainUnchangedPath, plainUnchangedMod],
    [cycAPath, cycAMod],
    [cycBPath, cycBMod],
    ["virtual:mires", { id: "virtual:mires" }],
  ]);

  const plugin = miresPlugin({
    crateDir: root,
    debounceMs: 10,
    execBuild: async () => report,
  });

  plugin.configResolved({ command: "serve", root });
  plugin.configureServer({
    watcher,
    httpServer,
    moduleGraph: {
      getModuleById: (id) => modules.get(id),
      getModulesByFile: (file) => (modules.has(file) ? new Set([modules.get(file)]) : undefined),
      invalidateModule: (mod) => invalidatedIds.push(mod.id),
    },
    ws: { send: (payload) => wsPayloads.push(payload) },
    config: { logger: { error() {} } },
  });
  await plugin.buildStart.call({});

  // Initial client & SSR loads so clientRefreshStatus and ssrLoadedPaths mirror live Vite.
  for (const p of [
    entryPath,
    runtimePartPath,
    globalsPartPath,
    appPartPath,
    counterPartPath,
    helperPartPath,
    corePartPath,
    plainPartPath,
    plainUnchangedPath,
    cycAPath,
    cycBPath,
  ]) {
    await plugin.load(p, { ssr: false });
  }
  const ssrLoaded = await plugin.load(ssrPartPath, { ssr: true });
  assert.ok(!ssrLoaded.code.includes("import.meta.hot"), "SSR part load must not be wrapped");

  // 1. Edit ONLY boundary partition `p_demo_00.mjs` (same byte length & same mtime, updated dev-hash).
  const prevAppStat = fs.statSync(appPartPath);
  fs.writeFileSync(
    appPartPath,
    `${hashLine("2".repeat(32))}import { jsx } from "react/jsx-runtime";\nexport function App() { return jsx("h1", { children: "v2" }); }\n`
  );
  fs.utimesSync(appPartPath, prevAppStat.atime, prevAppStat.mtime);

  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 1);
  assert.equal(wsPayloads[0].type, "update");
  assert.deepEqual(
    wsPayloads[0].updates.map((u) => u.path).sort(),
    ["/target/mires/demo.mjs", "/target/mires/demo.parts/p_demo_00.mjs"],
    "only entry barrel and dirty boundary partition should receive js-update"
  );
  assert.ok(invalidatedIds.includes(entryPath));
  assert.ok(invalidatedIds.includes(appPartPath));
  for (const untouched of [
    counterPartPath,
    helperPartPath,
    corePartPath,
    globalsPartPath,
    ssrPartPath,
    plainPartPath,
    plainUnchangedPath,
    cycAPath,
    cycBPath,
    runtimePartPath,
  ]) {
    assert.ok(
      !invalidatedIds.includes(untouched),
      `untouched part ${path.basename(untouched)} must NOT be invalidated`
    );
  }

  // 2. Edit ONLY non-boundary `p_helper_02.mjs` -> propagates to boundary importer `p_demo_01.mjs`
  //    and SSR-only importer `p_ssr_04.mjs`, while skipping unrelated parts like `p_demo_00.mjs`!
  invalidatedIds.length = 0;
  fs.writeFileSync(
    helperPartPath,
    `${hashLine("3".repeat(32))}export function fmt(n) { return "v2=" + n; }\n`
  );
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 2);
  assert.equal(wsPayloads[1].type, "update");
  assert.deepEqual(
    wsPayloads[1].updates.map((u) => u.path).sort(),
    ["/target/mires/demo.mjs", "/target/mires/demo.parts/p_demo_01.mjs"],
    "dirty non-boundary helper must propagate js-update to its importing boundary partition only"
  );
  assert.ok(invalidatedIds.includes(helperPartPath));
  assert.ok(invalidatedIds.includes(counterPartPath));
  assert.ok(invalidatedIds.includes(ssrPartPath), "SSR importer of dirty helper must be invalidated");
  assert.ok(!invalidatedIds.includes(appPartPath), "unrelated boundary p_demo_00 must stay cached");
  assert.ok(!invalidatedIds.includes(corePartPath), "unrelated p_core_03 must stay cached");
  assert.ok(!invalidatedIds.includes(globalsPartPath), "untouched globals.mjs must stay cached");
  assert.ok(!invalidatedIds.includes(runtimePartPath), "untouched runtime.mjs must stay cached");

  // 3. Edit non-header part `p_plain_05.mjs` with identical length & mtime -> sha256 fallback detects it!
  invalidatedIds.length = 0;
  const prevPlainStat = fs.statSync(plainPartPath);
  fs.writeFileSync(plainPartPath, "export function plainA() { return 9; }\n");
  fs.utimesSync(plainPartPath, prevPlainStat.atime, prevPlainStat.mtime);
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 3);
  assert.equal(wsPayloads[2].type, "update");
  assert.deepEqual(
    wsPayloads[2].updates.map((u) => u.path).sort(),
    ["/target/mires/demo.mjs", "/target/mires/demo.parts/p_demo_00.mjs"]
  );
  assert.ok(invalidatedIds.includes(plainPartPath));
  assert.ok(invalidatedIds.includes(appPartPath));
  assert.ok(!invalidatedIds.includes(plainUnchangedPath), "unchanged non-header part must stay cached");
  assert.ok(!invalidatedIds.includes(counterPartPath));

  // 4. Cyclic non-boundary parts (`p_cyc_b` <-> `p_cyc_a` -> `p_demo_00`) terminate cleanly and update boundary!
  invalidatedIds.length = 0;
  fs.writeFileSync(cycBPath, `${hashLine("8".repeat(32))}export function cycB() { return 99; }\n`);
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));

  assert.equal(wsPayloads.length, 4);
  assert.equal(wsPayloads[3].type, "update");
  assert.ok(invalidatedIds.includes(cycBPath));
  assert.ok(invalidatedIds.includes(cycAPath));
  assert.ok(invalidatedIds.includes(appPartPath));
  assert.ok(!invalidatedIds.includes(counterPartPath));

  // 5. Removing an old `.parts/*.mjs` file invalidates it cleanly.
  invalidatedIds.length = 0;
  fs.rmSync(plainUnchangedPath);
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));
  assert.ok(invalidatedIds.includes(plainUnchangedPath), "removed part must be invalidated");

  // 6. Changing `.parts/runtime.mjs` invalidates runtime and falls back to `full-reload`.
  invalidatedIds.length = 0;
  fs.writeFileSync(runtimePartPath, `${hashLine("7".repeat(32))}export const __rt = { v: 2 };\n`);
  watcher.emit("change", libRs);
  await new Promise((r) => setTimeout(r, 45));
  assert.equal(wsPayloads.length, 6);
  assert.deepEqual(wsPayloads[5], { type: "full-reload", path: "*" });
  assert.ok(invalidatedIds.includes(runtimePartPath));

  httpServer.emit("close");
});

test("Vite HMR caches inspectReactRefreshTargets and raw module text between rebuild boundary check and load()", async (t) => {
  const fx = createFixtureDir(t);
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      'export function App() { return jsx("div", { children: "v1" }); }',
      "//# sourceMappingURL=demo.mjs.map",
      "",
    ].join("\n")
  );

  const reactReport = {
    ...fx.report,
    chunks: [],
    external_imports: ["react", "react/jsx-runtime"],
  };

  const watcher = new EventEmitter();
  watcher.add = () => {};
  const httpServer = new EventEmitter();
  const wsPayloads = [];
  const entryMod = { id: fx.entryPath, file: fx.entryPath, url: "/@fs/dist/demo.mjs", importers: new Set() };
  const modules = new Map([[fx.entryPath, entryMod]]);

  const plugin = miresPlugin({
    crateDir: fx.root,
    debounceMs: 10,
    execBuild: async () => reactReport,
  });

  plugin.configResolved({ command: "serve", root: fx.root });
  plugin.configureServer({
    watcher,
    httpServer,
    moduleGraph: {
      getModuleById: (id) => modules.get(id),
      getModulesByFile: (file) => (modules.has(file) ? new Set([modules.get(file)]) : undefined),
      invalidateModule() {},
    },
    ws: { send: (p) => wsPayloads.push(p) },
    config: { logger: { error() {} } },
  });
  await plugin.buildStart.call({});

  // Initial client load sets clientRefreshStatus[entryPath] = true.
  const loadedV1 = await plugin.load(fx.entryPath);
  assert.ok(loadedV1.code.includes("import.meta.hot.accept"));

  // Update entry file on disk and spy on fs reads across rebuild boundary check -> Vite load().
  fs.writeFileSync(
    fx.entryPath,
    [
      'import { jsx } from "react/jsx-runtime";',
      'export function App() { return jsx("div", { children: "v2" }); }',
      "//# sourceMappingURL=demo.mjs.map",
      "",
    ].join("\n")
  );

  let syncReads = 0;
  let asyncReads = 0;
  const origReadFileSync = fs.readFileSync;
  const origAsyncReadFile = fs.promises.readFile;
  fs.readFileSync = function spiedReadFileSync(filePath, ...rest) {
    if (typeof filePath === "string" && path.resolve(filePath) === fx.entryPath) {
      syncReads += 1;
    }
    return origReadFileSync.call(this, filePath, ...rest);
  };
  fs.promises.readFile = async function spiedReadFile(filePath, ...rest) {
    if (typeof filePath === "string" && path.resolve(filePath) === fx.entryPath) {
      asyncReads += 1;
    }
    return origAsyncReadFile.call(this, filePath, ...rest);
  };

  try {
    watcher.emit("change", fx.libRs);
    await new Promise((r) => setTimeout(r, 45));

    assert.equal(wsPayloads.length, 1);
    assert.equal(wsPayloads[0].type, "update");
    assert.equal(syncReads, 1, "isRefreshBoundaryModuleNode should read entryPath once");
    assert.equal(asyncReads, 0);

    // Immediate Vite load() for the exact same rebuilt module must reuse cached rawCode + targets!
    const loadedV2 = await plugin.load(fx.entryPath);
    assert.equal(asyncReads, 0, "load() must reuse cached rawCode without a second disk read");
    assert.equal(syncReads, 1, "load() must reuse cached targets without re-reading disk");
    assert.ok(loadedV2.code.includes('children: "v2"'));
    assert.ok(loadedV2.code.includes("import.meta.hot.accept"));
    assert.deepEqual(loadedV2.map, fx.entryMap);

    // Subsequent edit + rebuild invalidates cache and serves fresh v3 content cleanly.
    fs.writeFileSync(
      fx.entryPath,
      [
        'import { jsx } from "react/jsx-runtime";',
        'export function App() { return jsx("div", { children: "v3" }); }',
        "//# sourceMappingURL=demo.mjs.map",
        "",
      ].join("\n")
    );
    watcher.emit("change", fx.libRs);
    await new Promise((r) => setTimeout(r, 45));
    const loadedV3 = await plugin.load(fx.entryPath);
    assert.ok(loadedV3.code.includes('children: "v3"'));
    assert.equal(syncReads, 2);
    assert.equal(asyncReads, 0);
  } finally {
    fs.readFileSync = origReadFileSync;
    fs.promises.readFile = origAsyncReadFile;
    httpServer.emit("close");
  }
});
