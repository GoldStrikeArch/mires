import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import defaultMiresPlugin, { miresPlugin, runCargoMiresBuild } from "./index.mjs";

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
    schema: 1,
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
        counter: { program: "counter.mjs", role: "island" },
      },
    },
    chunks: [
      {
        name: "counter",
        role: "island",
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

test("configResolved selects dev for serve, release-size for build, and respects pinned profile", async (t) => {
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
  assert.equal(seenAuto[1].profile, "release-size");
  assert.ok(seenAuto[0].args.includes("--no-dts"));
  assert.ok(seenAuto[0].args.includes("--no-source-map"));

  const seenPinned = [];
  const pinnedPlugin = miresPlugin({
    crateDir: fx.root,
    profile: "release-speed",
    execBuild: async (inv) => {
      seenPinned.push(inv.profile);
      return fx.report;
    },
  });

  pinnedPlugin.configResolved({ command: "serve" });
  await pinnedPlugin.buildStart.call({});
  pinnedPlugin.configResolved({ command: "build" });
  await pinnedPlugin.buildStart.call({});

  assert.deepEqual(seenPinned, ["release-speed", "release-speed"]);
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
        execBuild: async () => ({ schema: 1, package: "demo" }),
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

