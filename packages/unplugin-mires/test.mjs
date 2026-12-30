import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import { createRequire } from "node:module";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import * as unpluginIndex from "./index.mjs";
import { miresBunPlugin } from "./bun.mjs";
import {
  buildCargoMiresArgs,
  canResolveBareFromDir,
  canResolveBareInCrate,
  createMiresBuildSession,
  defaultDtsShimFilename,
  extractBuildWarnings,
  extractRustErrorHeadline,
  formatCargoBuildError,
  indexEmittedFiles,
  resolveCargoMiresCommand,
  resolveCrateDir,
  resolveMiresLinkBinary,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
  shouldPrependUseClient,
} from "./core.mjs";
import { miresEsbuildPlugin } from "./esbuild.mjs";
import {
  createWithMires,
  extractChunkNamesFromRustSource,
  getMiresTurbopackAliases,
  getMiresTurbopackConfig,
  withMires,
} from "./next.mjs";
import {
  computeNonComponentExportFingerprints,
  extractModuleExports,
  inspectReactRefreshTargets,
  nonComponentFingerprintsEqual,
} from "./react-refresh.mjs";
import { miresRollupPlugin } from "./rollup.mjs";
import {
  createReactRefreshTargetCache,
  DEFAULT_DEBOUNCE_MS,
  miresPlugin as miresVitePlugin,
} from "./vite.mjs";
import {
  isNextDevFallbackWebpackConfig,
  MiresWebpackPlugin,
  miresWebpackPlugin,
  WEBPACK_LOADER_PATH,
} from "./webpack.mjs";

const require = createRequire(import.meta.url);

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");

function makeTempWorkspace(prefix = "unplugin-mires-test-") {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  return {
    dir,
    cleanup() {
      fs.rmSync(dir, { recursive: true, force: true });
    },
  };
}

function writeFixtureArtifacts(rootDir, opts = {}) {
  const outDir = path.join(rootDir, "target", "mires");
  const srcDir = path.join(rootDir, "src");
  fs.mkdirSync(outDir, { recursive: true });
  fs.mkdirSync(srcDir, { recursive: true });

  const rsFile = path.join(srcDir, "lib.rs");
  const cargoToml = path.join(rootDir, "Cargo.toml");
  fs.writeFileSync(rsFile, "// stub rust\n", "utf8");
  fs.writeFileSync(cargoToml, '[package]\nname = "demo"\n', "utf8");

  const helperPath = path.join(outDir, "helper.js");
  fs.writeFileSync(helperPath, "export function double(n) { return n * 2; }\n", "utf8");

  const outsideSecret = path.join(rootDir, "secret.js");
  fs.writeFileSync(outsideSecret, "export const secret = 999;\n", "utf8");

  const programPath = path.join(outDir, "demo.mjs");
  const programMapPath = path.join(outDir, "demo.mjs.map");
  const programDtsPath = path.join(outDir, "demo.d.mts");
  const withReactImport = opts.withReactImport === true;

  const programCode = [
    withReactImport ? 'import * as React from "react";' : "",
    'import { double } from "./helper.js";',
    "export function compute(x) {",
    withReactImport ? "  return React ? double(x) + 1 : 0;" : "  return double(x) + 1;",
    "}",
    "//# sourceMappingURL=demo.mjs.map",
    "",
  ]
    .filter(Boolean)
    .join("\n");
  fs.writeFileSync(programPath, programCode, "utf8");
  fs.writeFileSync(
    programMapPath,
    JSON.stringify({
      version: 3,
      file: "demo.mjs",
      sources: ["src/lib.rs"],
      names: ["compute"],
      mappings: "AAAA",
    }),
    "utf8"
  );
  fs.writeFileSync(programDtsPath, "export declare function compute(x: number): number;\n", "utf8");

  const counterPath = path.join(outDir, "counter.mjs");
  const counterMapPath = path.join(outDir, "counter.mjs.map");
  const counterDtsPath = path.join(outDir, "counter.d.mts");
  fs.writeFileSync(
    counterPath,
    "export function step(n) { return n + 10; }\n//# sourceMappingURL=counter.mjs.map\n",
    "utf8"
  );
  fs.writeFileSync(
    counterMapPath,
    JSON.stringify({
      version: 3,
      file: "counter.mjs",
      sources: ["src/lib.rs"],
      names: ["step"],
      mappings: "AAAA",
    }),
    "utf8"
  );
  fs.writeFileSync(counterDtsPath, "export declare function step(n: number): number;\n", "utf8");

  const sharedPath = path.join(outDir, "shared.mjs");
  fs.writeFileSync(sharedPath, "export const SHARED = 42;\n", "utf8");

  const report = {
    schema_version: 1,
    program: programPath,
    source_map: programMapPath,
    dts: programDtsPath,
    out_dir: outDir,
    chunks: [
      {
        name: "counter",
        kind: "entry",
        path: counterPath,
        source_map: counterMapPath,
        dts: counterDtsPath,
      },
      {
        name: "shared",
        kind: "shared",
        path: sharedPath,
        source_map: null,
        dts: null,
      },
    ],
    external_imports: withReactImport ? ["react"] : [],
    dep_files: [cargoToml, rsFile, srcDir],
  };

  return {
    outDir,
    srcDir,
    rsFile,
    cargoToml,
    helperPath,
    outsideSecret,
    programPath,
    programMapPath,
    programDtsPath,
    counterPath,
    counterMapPath,
    counterDtsPath,
    sharedPath,
    report,
  };
}

test("index barrel exports all bundler adapters and core helpers", () => {
  assert.equal(typeof unpluginIndex.miresVitePlugin, "function");
  assert.equal(typeof unpluginIndex.miresRollupPlugin, "function");
  assert.equal(typeof unpluginIndex.miresEsbuildPlugin, "function");
  assert.equal(typeof unpluginIndex.miresWebpackPlugin, "function");
  assert.equal(typeof unpluginIndex.MiresWebpackPlugin, "function");
  assert.equal(typeof unpluginIndex.withMires, "function");
  assert.equal(typeof unpluginIndex.createWithMires, "function");
  assert.equal(typeof unpluginIndex.getMiresTurbopackAliases, "function");
  assert.equal(typeof unpluginIndex.getMiresTurbopackConfig, "function");
  assert.equal(typeof unpluginIndex.miresBunPlugin, "function");
  assert.equal(typeof unpluginIndex.createMiresBuildSession, "function");
  assert.equal(typeof unpluginIndex.buildCargoMiresArgs, "function");
  assert.equal(typeof unpluginIndex.resolveMiresLinkBinary, "function");
  assert.equal(typeof unpluginIndex.shouldPrependUseClient, "function");
  assert.equal(typeof unpluginIndex.extractRustErrorHeadline, "function");
  assert.equal(typeof unpluginIndex.formatCargoBuildError, "function");
  assert.equal(typeof unpluginIndex.isNextDevFallbackWebpackConfig, "function");
  assert.equal(typeof unpluginIndex.runCargoMiresBuild, "function");
  assert.equal(typeof unpluginIndex.runCargoMiresBuildSync, "function");
});

test("core runCargoMiresBuild and runCargoMiresBuildSync execute subprocesses and surface errors", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const mockBin = path.join(tmp.dir, "fake-cargo-mires.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'if (process.argv.includes("--fail-now")) {',
        '  console.error("simulated rust compile failure");',
        "  process.exit(2);",
        "}",
        `console.log(${JSON.stringify(JSON.stringify(fx.report))});`,
        "",
      ].join("\n"),
      "utf8"
    );

    const asyncReport = await runCargoMiresBuild({
      crateDir: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
      profile: "release-speed",
    });
    assert.equal(asyncReport.program, fx.programPath);

    const syncReport = runCargoMiresBuildSync({
      crateDir: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
      profile: "dev",
    });
    assert.equal(syncReport.program, fx.programPath);

    await assert.rejects(
      () =>
        runCargoMiresBuild({
          crateDir: tmp.dir,
          cargoMiresBin: [process.execPath, mockBin],
          extraArgs: ["--fail-now"],
        }),
      /simulated rust compile failure/
    );

    assert.throws(
      () =>
        runCargoMiresBuildSync({
          crateDir: tmp.dir,
          cargoMiresBin: [process.execPath, mockBin],
          extraArgs: ["--fail-now"],
        }),
      /simulated rust compile failure/
    );
  } finally {
    tmp.cleanup();
  }
});

test("core build session resolves chunks, guards local assets, writes dtsShim, and builds aliases", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const session = createMiresBuildSession({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      execBuild: async () => fx.report,
    });

    assert.equal(await session.resolveId("virtual:mires", null), fx.programPath);
    assert.equal(await session.resolveId("virtual:mires/counter", null), fx.counterPath);
    assert.equal(await session.resolveId("react", fx.programPath), null);
    assert.equal(await session.resolveId("./helper.js", fx.programPath), fx.helperPath);
    assert.equal(await session.resolveId("../../secret.js", fx.programPath), null);

    await assert.rejects(
      () => session.resolveId("virtual:mires/missing", null),
      /unknown chunk "missing".*available chunks: counter, shared/
    );

    const aliases = session.getVirtualAliases(tmp.dir);
    assert.deepEqual(aliases, {
      "virtual:mires": "./target/mires/demo.mjs",
      "virtual:mires/counter": "./target/mires/counter.mjs",
    });

    const shimPath = session.getGeneratedDtsShimPath();
    assert.equal(shimPath, path.join(tmp.dir, "src", "mires-env.d.ts"));
    const shimText = fs.readFileSync(shimPath, "utf8");
    assert.match(shimText, /declare module "virtual:mires"/);
    assert.match(shimText, /export function compute\(x: number\): number;/);
    assert.match(shimText, /declare module "virtual:mires\/counter"/);
    assert.match(shimText, /export function step\(n: number\): number;/);
    assert.doesNotMatch(shimText, /export declare /);

    // Verify the generated ambient shim passes strict TypeScript (`skipLibCheck: false`)!
    const tscBin = path.join(repoRoot, "node_modules", ".bin", "tsc");
    if (fs.existsSync(tscBin)) {
      fs.writeFileSync(
        path.join(tmp.dir, "tsconfig.json"),
        JSON.stringify(
          {
            compilerOptions: {
              target: "ES2022",
              module: "ESNext",
              moduleResolution: "Bundler",
              strict: true,
              noEmit: true,
              skipLibCheck: false,
            },
            include: ["src"],
          },
          null,
          2
        ),
        "utf8"
      );
      fs.writeFileSync(
        path.join(tmp.dir, "src", "consumer.ts"),
        [
          'import { compute } from "virtual:mires";',
          'import { step } from "virtual:mires/counter";',
          "export const answer: number = compute(2) + step(3);",
          "",
        ].join("\n"),
        "utf8"
      );
      const tscRes = spawnSync(tscBin, ["--noEmit", "-p", path.join(tmp.dir, "tsconfig.json")], {
        encoding: "utf8",
      });
      assert.equal(
        tscRes.status,
        0,
        `tsc failed on generated mires-env.d.ts:\n${tscRes.stdout}\n${tscRes.stderr}`
      );
    }
  } finally {
    tmp.cleanup();
  }
});

test("miresRollupPlugin bundles virtual entry, chunk, and local asset with real Rollup", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    const entryPath = path.join(tmp.dir, "app.mjs");
    fs.writeFileSync(
      entryPath,
      [
        'import { compute } from "virtual:mires";',
        'import { step } from "virtual:mires/counter";',
        "export const result = compute(5) + step(3);",
        "",
      ].join("\n"),
      "utf8"
    );

    const watched = [];
    const plugin = miresRollupPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      execBuild: async () => fx.report,
    });

    // Verify watch registration hook directly.
    await plugin.buildStart.call({ addWatchFile: (f) => watched.push(f) });
    assert.deepEqual(watched, fx.report.dep_files);

    // Run real Rollup from repo node_modules if installed.
    const rollupEntry = path.join(repoRoot, "node_modules", "rollup", "dist", "es", "rollup.js");
    if (fs.existsSync(rollupEntry)) {
      const { rollup } = await import(pathToFileURL(rollupEntry).href);
      const bundle = await rollup({
        input: entryPath,
        plugins: [
          miresRollupPlugin({
            crateDir: tmp.dir,
            projectRoot: tmp.dir,
            execBuild: async () => fx.report,
          }),
        ],
      });
      const bundleOut = path.join(tmp.dir, "dist", "bundle.mjs");
      const { output } = await bundle.write({
        file: bundleOut,
        format: "esm",
        sourcemap: true,
      });
      await bundle.close();

      assert.ok(output[0].map, "expected Rollup to emit a composed source map");
      assert.ok(
        output[0].map.sources.some((s) => s.includes("lib.rs")),
        `expected composed source map to include Rust source, got: ${JSON.stringify(output[0].map.sources)}`
      );

      const imported = await import(`${pathToFileURL(bundleOut).href}?t=${Date.now()}`);
      // compute(5) = double(5) + 1 = 11; step(3) = 13; sum = 24
      assert.equal(imported.result, 24);
    }

    // Verify external imports stay external in Rollup too.
    const fxExt = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const extPlugin = miresRollupPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      execBuild: async () => fxExt.report,
    });
    await extPlugin.buildStart.call({ addWatchFile() {} });
    assert.equal(await extPlugin.resolveId("react", fxExt.programPath), null);
  } finally {
    tmp.cleanup();
  }
});

test("miresEsbuildPlugin resolves virtual modules, inlines source maps, and reports watch paths", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const calls = [];
    const onStartHandlers = [];
    const onResolveHandlers = [];
    const onLoadHandlers = [];

    const plugin = miresEsbuildPlugin({
      crateDir: tmp.dir,
      execBuild: async (ctx) => {
        calls.push(ctx);
        return fx.report;
      },
    });

    plugin.setup({
      initialOptions: { absWorkingDir: tmp.dir },
      onStart(cb) {
        onStartHandlers.push(cb);
      },
      onResolve(opts, cb) {
        onResolveHandlers.push({ opts, cb });
      },
      onLoad(opts, cb) {
        onLoadHandlers.push({ opts, cb });
      },
    });

    assert.equal(onStartHandlers.length, 1);
    await onStartHandlers[0]();
    assert.equal(calls.length, 1);
    assert.equal(calls[0].profile, "release-speed");

    const resolver = onResolveHandlers[0].cb;
    const loader = onLoadHandlers[0].cb;

    const entryRes = await resolver({ path: "virtual:mires", importer: path.join(tmp.dir, "index.ts") });
    assert.deepEqual(entryRes, { path: fx.programPath, namespace: "mires-file" });

    const chunkRes = await resolver({ path: "virtual:mires/counter", importer: path.join(tmp.dir, "index.ts") });
    assert.deepEqual(chunkRes, { path: fx.counterPath, namespace: "mires-file" });

    const reactRes = await resolver({ path: "react", importer: fx.programPath });
    assert.equal(reactRes, null);

    const helperRes = await resolver({ path: "./helper.js", importer: fx.programPath });
    assert.deepEqual(helperRes, { path: fx.helperPath, namespace: "mires-file" });

    const escapeRes = await resolver({ path: "../../secret.js", importer: fx.programPath });
    assert.equal(escapeRes, null);

    const loaded = await loader({ path: fx.programPath });
    assert.equal(loaded.loader, "js");
    assert.equal(loaded.resolveDir, path.dirname(fx.programPath));
    assert.match(loaded.contents, /sourceMappingURL=data:application\/json;base64,/);
    assert.ok(loaded.watchFiles.includes(fx.rsFile));
    assert.ok(loaded.watchDirs.includes(fx.srcDir));

    // Verify sourceMap: false strips the sourceMappingURL cleanly without inlining.
    const noMapLoads = [];
    const noMapPlugin = miresEsbuildPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      sourceMap: false,
      execBuild: async () => fx.report,
    });
    noMapPlugin.setup({
      initialOptions: {},
      onStart(cb) {
        noMapLoads.push({ kind: "start", cb });
      },
      onResolve() {},
      onLoad(_opts, cb) {
        noMapLoads.push({ kind: "load", cb });
      },
    });
    await noMapLoads.find((h) => h.kind === "start").cb();
    const noMapRes = await noMapLoads.find((h) => h.kind === "load").cb({ path: fx.programPath });
    assert.doesNotMatch(noMapRes.contents, /sourceMappingURL/);
  } finally {
    tmp.cleanup();
  }
});

test("MiresWebpackPlugin rewrites virtual imports, tracks dependencies, and filters watch rebuilds", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const profiles = [];
    const plugin = miresWebpackPlugin({
      crateDir: tmp.dir,
      execBuild: async (ctx) => {
        profiles.push(ctx.profile);
        return fx.report;
      },
    });
    assert.ok(plugin instanceof MiresWebpackPlugin);

    const hooks = {
      beforeCompile: [],
      watchRun: [],
      afterCompile: [],
      normalModuleFactory: [],
    };
    const fakeCompiler = {
      context: tmp.dir,
      options: { mode: "development" },
      hooks: {
        beforeCompile: { tapPromise: (_n, fn) => hooks.beforeCompile.push(fn) },
        watchRun: { tapPromise: (_n, fn) => hooks.watchRun.push(fn) },
        afterCompile: { tap: (_n, fn) => hooks.afterCompile.push(fn) },
        normalModuleFactory: { tap: (_n, fn) => hooks.normalModuleFactory.push(fn) },
      },
    };

    plugin.apply(fakeCompiler);
    assert.equal(hooks.beforeCompile.length, 1);
    await hooks.beforeCompile[0]();
    assert.deepEqual(profiles, ["dev"]);

    // Hook normalModuleFactory -> beforeResolve
    const beforeResolveHooks = [];
    hooks.normalModuleFactory[0]({
      hooks: {
        beforeResolve: { tapPromise: (_n, fn) => beforeResolveHooks.push(fn) },
      },
    });

    const entryReq = { request: "virtual:mires" };
    await beforeResolveHooks[0](entryReq);
    assert.equal(entryReq.request, fx.programPath);

    const chunkReq = { request: "virtual:mires/counter" };
    await beforeResolveHooks[0](chunkReq);
    assert.equal(chunkReq.request, fx.counterPath);

    const unrelatedReq = { request: "react" };
    await beforeResolveHooks[0](unrelatedReq);
    assert.equal(unrelatedReq.request, "react");

    // Verify fileDependencies and contextDependencies registration
    const fileDependencies = new Set();
    const contextDependencies = new Set();
    hooks.afterCompile[0]({ fileDependencies, contextDependencies });
    assert.ok(fileDependencies.has(fx.rsFile));
    assert.ok(fileDependencies.has(fx.cargoToml));
    assert.ok(contextDependencies.has(fx.srcDir));

    // Unrelated JS edit should NOT trigger a Rust rebuild.
    await hooks.watchRun[0]({
      modifiedFiles: new Set([path.join(tmp.dir, "app", "page.tsx")]),
      removedFiles: new Set(),
    });
    assert.equal(profiles.length, 1);

    // Rust edit inside tracked src/ directory SHOULD trigger a rebuild.
    await hooks.watchRun[0]({
      modifiedFiles: new Set([path.join(fx.srcDir, "new_mod.rs")]),
      removedFiles: new Set(),
    });
    assert.equal(profiles.length, 2);
  } finally {
    tmp.cleanup();
  }
});

test("withMires shares one build session across Next.js client/server and getMiresTurbopackAliases emits aliases", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    let buildCount = 0;
    const seenProfiles = [];
    let userWebpackCalled = 0;

    const baseConfig = {
      reactStrictMode: true,
      webpack(config) {
        userWebpackCalled += 1;
        return config;
      },
    };

    const nextConfig = createWithMires({
      crateDir: tmp.dir,
      execBuild: async (ctx) => {
        buildCount += 1;
        seenProfiles.push(ctx.profile);
        return fx.report;
      },
    })(baseConfig);

    assert.equal(nextConfig.reactStrictMode, true);
    assert.equal(typeof withMires, "function");

    const clientCfg = nextConfig.webpack({ plugins: [] }, { dev: true, isServer: false, dir: tmp.dir });
    const serverCfg = nextConfig.webpack({ plugins: [] }, { dev: true, isServer: true, dir: tmp.dir });
    assert.equal(userWebpackCalled, 2);
    assert.equal(clientCfg.plugins.length, 1);
    assert.equal(serverCfg.plugins.length, 1);

    // Both plugins share the exact same build session -> calling ensureBuilt on both builds ONCE.
    assert.equal(clientCfg.plugins[0].session, serverCfg.plugins[0].session);
    await Promise.all([
      clientCfg.plugins[0].session.ensureBuilt(),
      serverCfg.plugins[0].session.ensureBuilt(),
    ]);
    assert.equal(buildCount, 1);
    assert.deepEqual(seenProfiles, ["dev"]);

    // Production next build selects release-speed.
    const prodCfg = nextConfig.webpack({ plugins: [] }, { dev: false, isServer: false, dir: tmp.dir });
    await prodCfg.plugins[0].session.ensureBuilt();
    assert.deepEqual(seenProfiles, ["dev", "release-speed"]);

    // Synchronous Turbopack alias helper.
    const aliases = getMiresTurbopackAliases({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      execBuildSync: () => fx.report,
    });
    assert.deepEqual(aliases, {
      "virtual:mires": "./target/mires/demo.mjs",
      "virtual:mires/counter": "./target/mires/counter.mjs",
    });
    assert.ok(fs.existsSync(path.join(tmp.dir, "src", "mires-env.d.ts")));
  } finally {
    tmp.cleanup();
  }
});

test("withMires adds Turbopack to existing Next configs without replacing user aliases or rebuilding", () => {
  const tmp = makeTempWorkspace();
  const previous = process.env.TURBOPACK;
  try {
    process.env.TURBOPACK = "1";
    const fx = writeFixtureArtifacts(tmp.dir);
    const turbo = {
      root: tmp.dir,
      resolveAlias: { custom: "./src/custom.ts" },
      rules: { "*.svg": { loaders: ["@svgr/webpack"] } },
    };
    let builds = 0;
    const options = {
      projectRoot: tmp.dir,
      execBuildSync() {
        builds += 1;
        return fx.report;
      },
    };
    const { turbopack } = withMires({ turbopack: turbo }, options);
    assert.equal(turbopack.root, tmp.dir);
    assert.equal(turbopack.resolveAlias.custom, turbo.resolveAlias.custom);
    assert.deepEqual(turbopack.rules["*.svg"], turbo.rules["*.svg"]);
    assert.ok(turbopack.rules["*.mires-entry.mjs"]);
    assert.ok(turbopack.resolveAlias["virtual:mires/counter"]);
    assert.equal(turbo.resolveAlias["virtual:mires"], undefined);
    assert.equal(withMires({ turbopack }, options).turbopack, turbopack);
    assert.equal(builds, 1);
  } finally {
    if (previous === undefined) delete process.env.TURBOPACK;
    else process.env.TURBOPACK = previous;
    tmp.cleanup();
  }
});

test("miresBunPlugin hooks work and bundle/preload in real Bun runtime when available", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });

    // 1. Unit test plugin hooks directly under Node.
    const resolveHandlers = [];
    let onStartCb = null;
    const plugin = miresBunPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      execBuild: async () => fx.report,
    });
    plugin.setup({
      onStart(cb) {
        onStartCb = cb;
      },
      onResolve(opts, cb) {
        resolveHandlers.push({ opts, cb });
      },
    });
    await onStartCb();
    const virtualRes = await resolveHandlers[0].cb({ path: "virtual:mires", importer: "" });
    assert.deepEqual(virtualRes, { path: fx.programPath, namespace: "file" });
    const chunkRes = await resolveHandlers[0].cb({ path: "virtual:mires/counter", importer: "" });
    assert.deepEqual(chunkRes, { path: fx.counterPath, namespace: "file" });
    const nsRes = await resolveHandlers[1].cb({ path: "mires/counter", importer: "" });
    assert.deepEqual(nsRes, { path: fx.counterPath, namespace: "file" });
    const localRes = resolveHandlers[2].cb({ path: "./helper.js", importer: fx.programPath });
    assert.deepEqual(localRes, { path: fx.helperPath, namespace: "file" });

    // 2. Real Bun integration test (Bun.build + Bun.plugin) when `bun` is installed.
    const bunCheck = spawnSync("bun", ["--version"], { encoding: "utf8" });
    if (bunCheck.status === 0) {
      const entryFile = path.join(tmp.dir, "bun-entry.mjs");
      fs.writeFileSync(
        entryFile,
        [
          'import { compute } from "virtual:mires";',
          'import { step } from "virtual:mires/counter";',
          "export const total = compute(7) + step(5);",
          "",
        ].join("\n"),
        "utf8"
      );

      const bunRunner = path.join(tmp.dir, "run-bun-check.mjs");
      const bunPluginUrl = pathToFileURL(path.join(__dirname, "bun.mjs")).href;
      fs.writeFileSync(
        bunRunner,
        [
          `import { miresBunPlugin } from ${JSON.stringify(bunPluginUrl)};`,
          `const report = ${JSON.stringify(fx.report)};`,
          `const crateDir = ${JSON.stringify(tmp.dir)};`,
          `const entryFile = ${JSON.stringify(entryFile)};`,
          `const outDir = ${JSON.stringify(path.join(tmp.dir, "bun-dist"))};`,
          "",
          "// Test 1: Bun.build",
          "const buildRes = await Bun.build({",
          "  entrypoints: [entryFile],",
          "  outdir: outDir,",
          "  plugins: [miresBunPlugin({ crateDir, projectRoot: crateDir, execBuild: async () => report })],",
          "});",
          'if (!buildRes.success) throw new Error("Bun.build failed: " + JSON.stringify(buildRes.logs));',
          "const builtMod = await import(buildRes.outputs[0].path);",
          "// compute(7) = 15, step(5) = 15 => 30",
          'if (builtMod.total !== 30) throw new Error("Unexpected Bun.build result: " + builtMod.total);',
          "",
          "// Test 2: Bun.plugin runtime resolution",
          "Bun.plugin(miresBunPlugin({ crateDir, projectRoot: crateDir, execBuildSync: () => report }));",
          'const dynEntry = await import("virtual:mires");',
          'const dynChunk = await import("virtual:mires/counter");',
          "const dynTotal = dynEntry.compute(7) + dynChunk.step(5);",
          'if (dynTotal !== 30) throw new Error("Unexpected Bun.plugin result: " + dynTotal);',
          'console.log("BUN_INTEGRATION_OK");',
          "",
        ].join("\n"),
        "utf8"
      );

      const bunRun = spawnSync("bun", ["run", bunRunner], {
        cwd: tmp.dir,
        encoding: "utf8",
      });
      assert.equal(
        bunRun.status,
        0,
        `Bun integration failed (status ${bunRun.status}):\nstdout: ${bunRun.stdout}\nstderr: ${bunRun.stderr}`
      );
      assert.match(bunRun.stdout, /BUN_INTEGRATION_OK/);
    }
  } finally {
    tmp.cleanup();
  }
});

test("per-chunk useClient auto inspects each module's own imports and skips SSR chunks", async () => {
  const tmp = makeTempWorkspace();
  try {
    const outDir = path.join(tmp.dir, "target", "mires");
    fs.mkdirSync(outDir, { recursive: true });

    const clientPath = path.join(outDir, "client.mjs");
    const clientMapPath = path.join(outDir, "client.mjs.map");
    const ssrPath = path.join(outDir, "ssr.mjs");
    const ssrMapPath = path.join(outDir, "ssr.mjs.map");
    const utilPath = path.join(outDir, "util.mjs");

    fs.writeFileSync(
      clientPath,
      [
        'import { jsx } from "react/jsx-runtime";',
        'import { hydrateRoot } from "react-dom/client";',
        "export function App() { return jsx('div', {}); }",
        "export function mount(el) { hydrateRoot(el, App()); }",
        "//# sourceMappingURL=client.mjs.map",
        "",
      ].join("\n"),
      "utf8"
    );
    fs.writeFileSync(
      clientMapPath,
      JSON.stringify({ version: 3, file: "client.mjs", sources: ["src/lib.rs"], names: [], mappings: "AAAA;AACA" }),
      "utf8"
    );

    fs.writeFileSync(
      ssrPath,
      [
        'import { jsx } from "react/jsx-runtime";',
        'import { renderToString } from "react-dom/server";',
        "export function renderApp() { return renderToString(jsx('div', {})); }",
        "//# sourceMappingURL=ssr.mjs.map",
        "",
      ].join("\n"),
      "utf8"
    );
    fs.writeFileSync(
      ssrMapPath,
      JSON.stringify({ version: 3, file: "ssr.mjs", sources: ["src/lib.rs"], names: [], mappings: "AAAA" }),
      "utf8"
    );

    fs.writeFileSync(utilPath, "export function add(a, b) { return a + b; }\n", "utf8");

    const report = {
      program: clientPath,
      source_map: clientMapPath,
      out_dir: outDir,
      chunks: [
        { name: "ssr", kind: "entry", path: ssrPath, source_map: ssrMapPath, dts: null },
        { name: "util", kind: "entry", path: utilPath, source_map: null, dts: null },
      ],
      external_imports: ["react", "react/jsx-runtime", "react-dom/client", "react-dom/server"],
      dep_files: [],
    };

    const session = createMiresBuildSession({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      useClient: "auto",
      execBuild: async () => report,
    });
    await session.build();

    const loadedClient = await session.loadModule(clientPath, { inlineSourceMap: true });
    assert.ok(loadedClient.code.startsWith('"use client";\n'));
    assert.equal(loadedClient.map.mappings, ";AAAA;AACA");
    // Verify inlined source map also received the shifted mappings!
    const b64Match = /sourceMappingURL=data:application\/json;base64,([A-Za-z0-9+/=]+)/.exec(loadedClient.code);
    assert.ok(b64Match);
    const decodedInlineMap = JSON.parse(Buffer.from(b64Match[1], "base64").toString("utf8"));
    assert.equal(decodedInlineMap.mappings, ";AAAA;AACA");

    const loadedSsr = await session.loadModule(ssrPath);
    assert.ok(!loadedSsr.code.includes('"use client"'), "SSR chunk importing react-dom/server must never be tagged use client");
    assert.equal(loadedSsr.map.mappings, "AAAA");

    const loadedUtil = await session.loadModule(utilPath);
    assert.ok(!loadedUtil.code.includes('"use client"'), "non-React utility chunk must not be tagged use client");

    // Existing "use server" or "use client" directives are respected.
    assert.equal(shouldPrependUseClient('"use server";\nimport React from "react";\n', "auto"), false);
    assert.equal(shouldPrependUseClient('/* comment */\n"use client";\nimport React from "react";\n', "auto"), false);
  } finally {
    tmp.cleanup();
  }
});

test("multi-crate dtsShim auto-namespacing, isolated default outDir, ../ local assets, and first-class Cargo CLI args", async () => {
  const tmp = makeTempWorkspace();
  try {
    const projectRoot = tmp.dir;
    const crateDir = path.join(projectRoot, "rust-auth");
    const fx = writeFixtureArtifacts(crateDir);
    fs.mkdirSync(path.join(projectRoot, "src"), { recursive: true });
    fs.mkdirSync(path.join(crateDir, "shared"), { recursive: true });
    const sharedTheme = path.join(crateDir, "shared", "theme.ts");
    const rootButton = path.join(projectRoot, "src", "RootButton.tsx");
    fs.writeFileSync(sharedTheme, "export const color = 'blue';\n", "utf8");
    fs.writeFileSync(rootButton, "export const RootButton = () => null;\n", "utf8");

    // 1. Default isolated outDir when `package` is set and `outDir` is unset.
    const argsWithPkg = buildCargoMiresArgs(
      {
        crateDir,
        package: "auth-crate",
        features: ["ssr", "hydrate"],
        allFeatures: true,
        noDefaultFeatures: true,
        lib: true,
        chunks: { ssr: "render_ssr", counter: "mount_counter" },
        reexport: ["shared-models"],
        panic: "abort",
        panicFmt: "minimal",
        ecmaTarget: "2020",
        devEsm: true,
        boundaryChecks: false,
        cfgs: ["web"],
      },
      "release-fast"
    );
    assert.ok(argsWithPkg.includes("--package"));
    assert.ok(argsWithPkg.includes("auth-crate"));
    const outDirIdx = argsWithPkg.indexOf("--out-dir");
    assert.notEqual(outDirIdx, -1);
    assert.equal(argsWithPkg[outDirIdx + 1], path.join(crateDir, "target", "mires", "auth-crate"));
    assert.ok(argsWithPkg.includes("--profile"));
    assert.ok(argsWithPkg.includes("release-fast"));
    assert.ok(argsWithPkg.includes("--all-features"));
    assert.ok(argsWithPkg.includes("--no-default-features"));
    assert.ok(argsWithPkg.includes("--features"));
    assert.ok(argsWithPkg.includes("ssr"));
    assert.ok(argsWithPkg.includes("hydrate"));
    assert.ok(argsWithPkg.includes("--lib"));
    assert.ok(argsWithPkg.includes("--chunk"));
    assert.ok(argsWithPkg.includes("ssr:render_ssr"));
    assert.ok(argsWithPkg.includes("counter:mount_counter"));
    assert.ok(argsWithPkg.includes("--reexport"));
    assert.ok(argsWithPkg.includes("shared-models"));
    assert.ok(argsWithPkg.includes("--panic"));
    assert.ok(argsWithPkg.includes("abort"));
    assert.ok(argsWithPkg.includes("--panic-fmt"));
    assert.ok(argsWithPkg.includes("minimal"));
    assert.ok(argsWithPkg.includes("--ecma-target"));
    assert.ok(argsWithPkg.includes("2020"));
    assert.ok(argsWithPkg.includes("--dev-esm"));
    assert.ok(argsWithPkg.includes("--no-boundary-checks"));

    // bin + boundaryChecks: true + devEsm: false
    const argsWithBin = buildCargoMiresArgs(
      { crateDir, bin: "worker", devEsm: false, boundaryChecks: true },
      "dev"
    );
    assert.ok(argsWithBin.includes("--bin"));
    assert.ok(argsWithBin.includes("worker"));
    assert.ok(argsWithBin.includes("--no-dev-esm"));
    assert.ok(argsWithBin.includes("--boundary-checks"));

    // Cannot specify both lib and bin
    assert.throws(() => buildCargoMiresArgs({ crateDir, lib: true, bin: "app" }, "dev"), /lib.*bin/);

    // 2. Auto-namespaced dtsShim when virtualId !== "virtual:mires".
    assert.equal(defaultDtsShimFilename("virtual:mires"), "mires-env.d.ts");
    assert.equal(defaultDtsShimFilename("virtual:auth"), "mires-env-auth.d.ts");
    assert.equal(defaultDtsShimFilename("virtual:mires/billing"), "mires-env-mires-billing.d.ts");

    const authSession = createMiresBuildSession({
      crateDir,
      projectRoot,
      virtualId: "virtual:auth",
      execBuild: async () => fx.report,
    });
    await authSession.build();
    assert.equal(
      authSession.getGeneratedDtsShimPath(),
      path.join(projectRoot, "src", "mires-env-auth.d.ts")
    );
    assert.ok(!fs.existsSync(path.join(projectRoot, "src", "mires-env.d.ts")));

    // 3. `../` local asset resolution inside crate & enclosing projectRoot, while blocking outside escapes.
    assert.equal(
      await authSession.resolveId("../shared/theme", fx.programPath),
      sharedTheme
    );
    assert.equal(
      await authSession.resolveId("../src/RootButton", fx.programPath),
      rootButton
    );
    assert.equal(
      await authSession.resolveId("../../../etc/passwd", fx.programPath),
      null
    );
  } finally {
    tmp.cleanup();
  }
});

test("MiresWebpackPlugin routes emitted modules through session.loadModule and resolves local assets", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const buttonTsx = path.join(fx.srcDir, "Button.tsx");
    const stylesCss = path.join(fx.srcDir, "styles.css");
    fs.writeFileSync(buttonTsx, "export const Button = () => null;\n", "utf8");
    fs.writeFileSync(stylesCss, ".btn { color: red; }\n", "utf8");

    const ssrPath = path.join(fx.outDir, "ssr.mjs");
    fs.writeFileSync(
      ssrPath,
      'import { renderToString } from "react-dom/server";\nexport const html = () => renderToString(null);\n',
      "utf8"
    );
    const report = {
      ...fx.report,
      chunks: [
        ...fx.report.chunks,
        { name: "ssr", kind: "entry", path: ssrPath, source_map: null, dts: null },
      ],
    };

    const nextConfig = withMires(
      {},
      {
        crateDir: tmp.dir,
        execBuild: async () => report,
      }
    );
    const clientCfg = nextConfig.webpack({ plugins: [] }, { dev: true, isServer: false, dir: tmp.dir });
    const plugin = clientCfg.plugins[0];

    const hooks = {
      beforeCompile: [],
      normalModuleFactory: [],
      shutdown: [],
    };
    plugin.apply({
      context: tmp.dir,
      options: { mode: "development" },
      hooks: {
        beforeCompile: { tapPromise: (_n, fn) => hooks.beforeCompile.push(fn) },
        normalModuleFactory: { tap: (_n, fn) => hooks.normalModuleFactory.push(fn) },
        shutdown: { tap: (_n, fn) => hooks.shutdown.push(fn) },
      },
    });
    await hooks.beforeCompile[0]();

    const beforeResolveHooks = [];
    const afterResolveHooks = [];
    hooks.normalModuleFactory[0]({
      hooks: {
        beforeResolve: { tapPromise: (_n, fn) => beforeResolveHooks.push(fn) },
        afterResolve: { tap: (_n, fn) => afterResolveHooks.push(fn) },
      },
    });

    // Local .tsx and .css relative imports from emitted Mires artifacts resolve to crateDir/src/.
    const tsxReq = { request: "./Button", contextInfo: { issuer: fx.programPath } };
    await beforeResolveHooks[0](tsxReq);
    assert.equal(tsxReq.request, buttonTsx);

    const cssReq = { request: "./styles.css", contextInfo: { issuer: fx.programPath } };
    await beforeResolveHooks[0](cssReq);
    assert.equal(cssReq.request, stylesCss);

    // afterResolve attaches webpack-loader.cjs to emitted Mires modules, NOT user .tsx files.
    const emittedData = { createData: { resource: fx.programPath, loaders: [] } };
    afterResolveHooks[0](emittedData);
    assert.equal(emittedData.createData.loaders.length, 1);
    assert.equal(emittedData.createData.loaders[0].loader, WEBPACK_LOADER_PATH);

    const tsxData = { createData: { resource: buttonTsx, loaders: [] } };
    afterResolveHooks[0](tsxData);
    assert.equal(tsxData.createData.loaders.length, 0);

    // Run webpack-loader.cjs directly for client entry and SSR chunk!
    const webpackLoader = require(WEBPACK_LOADER_PATH);
    const runLoader = (resourcePath, loaderOptions) =>
      new Promise((resolve, reject) => {
        webpackLoader.call(
          {
            resourcePath,
            getOptions: () => loaderOptions,
            async: () => (err, code, map) => {
              if (err) reject(err);
              else resolve({ code, map });
            },
          },
          fs.readFileSync(resourcePath, "utf8")
        );
      });

    const loadedClient = await runLoader(fx.programPath, emittedData.createData.loaders[0].options);
    assert.ok(loadedClient.code.startsWith('"use client";\n'));
    assert.equal(loadedClient.map.mappings, ";AAAA");

    const loadedSsr = await runLoader(ssrPath, emittedData.createData.loaders[0].options);
    assert.ok(!loadedSsr.code.includes('"use client"'));

    // Also verify sourceMap: false strips sourceMappingURL via webpack-loader.cjs.
    const noMapPlugin = miresWebpackPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      sourceMap: false,
      execBuild: async () => report,
    });
    const noMapHooks = { beforeCompile: [], nmf: [], shutdown: [] };
    noMapPlugin.apply({
      context: tmp.dir,
      options: { mode: "production" },
      hooks: {
        beforeCompile: { tapPromise: (_n, fn) => noMapHooks.beforeCompile.push(fn) },
        normalModuleFactory: { tap: (_n, fn) => noMapHooks.nmf.push(fn) },
        shutdown: { tap: (_n, fn) => noMapHooks.shutdown.push(fn) },
      },
    });
    await noMapHooks.beforeCompile[0]();
    let noMapAfter = null;
    noMapHooks.nmf[0]({ hooks: { afterResolve: { tap: (_n, fn) => (noMapAfter = fn) } } });
    const noMapData = { createData: { resource: fx.programPath, loaders: [] } };
    noMapAfter(noMapData);
    const noMapResult = await runLoader(fx.programPath, noMapData.createData.loaders[0].options);
    assert.doesNotMatch(noMapResult.code, /sourceMappingURL/);
    assert.equal(noMapResult.map, undefined);

    hooks.shutdown[0]();
    noMapHooks.shutdown[0]();
  } finally {
    tmp.cleanup();
  }
});

test("getMiresTurbopackConfig and turbopack-loader.cjs avoid startup double-build, forward options, wire chunk sentinels, and preserve source maps", () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const ssrPath = path.join(fx.outDir, "ssr.mjs");
    const ssrMapPath = path.join(fx.outDir, "ssr.mjs.map");
    fs.writeFileSync(
      ssrPath,
      'import { renderToString } from "react-dom/server";\nexport const render = () => renderToString(null);\n//# sourceMappingURL=ssr.mjs.map\n',
      "utf8"
    );
    fs.writeFileSync(
      ssrMapPath,
      JSON.stringify({ version: 3, file: "ssr.mjs", sources: ["src/lib.rs"], names: ["render"], mappings: "AAAA" }),
      "utf8"
    );

    const report = {
      ...fx.report,
      chunks: [
        ...fx.report.chunks,
        { name: "ssr", kind: "entry", path: ssrPath, source_map: ssrMapPath, dts: null },
      ],
    };

    const countFile = path.join(tmp.dir, "build-count.txt");
    const argsLogFile = path.join(tmp.dir, "build-args.json");
    fs.writeFileSync(countFile, "0", "utf8");
    const mockBin = path.join(tmp.dir, "fake-cargo-mires.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const countFile = ${JSON.stringify(countFile)};`,
        `const argsLogFile = ${JSON.stringify(argsLogFile)};`,
        'const prev = Number(fs.readFileSync(countFile, "utf8") || "0");',
        'fs.writeFileSync(countFile, String(prev + 1), "utf8");',
        'fs.writeFileSync(argsLogFile, JSON.stringify(process.argv.slice(2)), "utf8");',
        `console.log(${JSON.stringify(JSON.stringify(report))});`,
        "",
      ].join("\n"),
      "utf8"
    );

    const turboCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      package: "my-app",
      emitDts: false,
      cfgs: ["web_client"],
      runtime: "external",
      shimModule: "./shim.mjs",
      discoverChunks: "on",
      sharedChunk: "shared",
      boundaryChecks: true,
      features: ["ssr"],
      lib: true,
      cargoMiresBin: [process.execPath, mockBin],
    });

    // Startup build ran ONCE via getMiresTurbopackConfig.
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 1);
    const startupArgs = JSON.parse(fs.readFileSync(argsLogFile, "utf8"));
    assert.ok(startupArgs.includes("--package"));
    assert.ok(startupArgs.includes("my-app"));
    assert.ok(startupArgs.includes("--no-dts"));
    assert.ok(startupArgs.includes("--cfg"));
    assert.ok(startupArgs.includes("web_client"));
    assert.ok(startupArgs.includes("--runtime"));
    assert.ok(startupArgs.includes("external"));
    assert.ok(startupArgs.includes("--shim-module"));
    assert.ok(startupArgs.includes("--discover-chunks"));
    assert.ok(startupArgs.includes("--shared-chunk"));
    assert.ok(startupArgs.includes("--boundary-checks"));
    assert.ok(startupArgs.includes("--features"));
    assert.ok(startupArgs.includes("--lib"));

    // The loader returns ESM that can import ./shim.mjs and other sibling artifacts.
    for (const id of ["virtual:mires", "virtual:mires/counter", "virtual:mires/ssr"]) {
      const entry = path.resolve(tmp.dir, turboCfg.resolveAlias[id]);
      assert.ok(entry.endsWith(".mires-entry.mjs"));
      assert.equal(path.dirname(entry), fx.outDir);
    }
    assert.equal(turboCfg.rules["*.mires-entry.mjs"].as, undefined);

    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    assert.equal(ruleLoader.options.package, "my-app");
    assert.equal(ruleLoader.options.emitDts, false);
    assert.deepEqual(ruleLoader.options.cfgs, ["web_client"]);
    assert.equal(ruleLoader.options.runtime, "external");
    assert.equal(ruleLoader.options.boundaryChecks, true);
    assert.equal(ruleLoader.options.lib, true);
    assert.ok(!fs.existsSync(path.join(tmp.dir, ".next")), "Next owns its output directory");

    const turboLoaderPath = path.isAbsolute(ruleLoader.loader)
      ? ruleLoader.loader
      : path.resolve(tmp.dir, ruleLoader.loader);
    const turboLoader = require(turboLoaderPath);
    const runTurboLoader = (sentinelRelPath) => {
      const sentinelAbs = path.resolve(tmp.dir, sentinelRelPath);
      const sentinelSource = fs.readFileSync(sentinelAbs, "utf8");
      const deps = [];
      const ctxDeps = [];
      let callbackRes = null;
      turboLoader.call(
        {
          getOptions: () => ruleLoader.options,
          addDependency: (d) => deps.push(d),
          addContextDependency: (d) => ctxDeps.push(d),
          callback: (err, code, map) => {
            if (err) throw err;
            callbackRes = { code, map };
          },
        },
        sentinelSource
      );
      return { ...callbackRes, deps, ctxDeps };
    };

    // Loading entry, counter chunk, and ssr chunk right after startup reuses cache -> ZERO extra builds!
    const entryRes = runTurboLoader(turboCfg.resolveAlias["virtual:mires"]);
    const counterRes = runTurboLoader(turboCfg.resolveAlias["virtual:mires/counter"]);
    const ssrRes = runTurboLoader(turboCfg.resolveAlias["virtual:mires/ssr"]);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 1, "must not double-build on startup");

    // Client entry gets "use client"; + shifted source map; SSR & counter chunks do NOT!
    assert.ok(entryRes.code.startsWith('"use client";\n'));
    assert.equal(entryRes.map.mappings, ";AAAA");
    assert.ok(entryRes.deps.includes(fx.rsFile));
    assert.ok(entryRes.ctxDeps.includes(fx.srcDir));

    assert.ok(!counterRes.code.includes('"use client"'));
    assert.equal(counterRes.map.mappings, "AAAA");

    assert.ok(!ssrRes.code.includes('"use client"'));
    assert.equal(ssrRes.map.mappings, "AAAA");

    // Modifying a tracked Rust input invalidates cache -> triggers exactly ONE rebuild!
    fs.writeFileSync(fx.rsFile, "// edited rust source\n", "utf8");
    const afterEditEntry = runTurboLoader(turboCfg.resolveAlias["virtual:mires"]);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 2);
    assert.ok(afterEditEntry.code.startsWith('"use client";\n'));
    // Sibling chunk reuses the fresh post-edit build without building a 3rd time.
    runTurboLoader(turboCfg.resolveAlias["virtual:mires/counter"]);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 2);

    // Legacy aliases `packageName` and `dts` are still accepted by getMiresTurbopackConfig.
    const legacyCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      packageName: "legacy-pkg",
      dts: false,
      cargoMiresBin: [process.execPath, mockBin],
    });
    const legacyOpts = legacyCfg.rules["*.mires-entry.mjs"].loaders[0].options;
    assert.equal(legacyOpts.package, "legacy-pkg");
    assert.equal(legacyOpts.emitDts, false);

    // Monorepo fallback: when `report.program` lives outside `projectRoot`, `entry.mires-entry.mjs`
    // sits in `<projectRoot>/target/mires-turbopack/` and relative sibling imports (`./shared.mjs`,
    // `./shared.runtime.mjs`, `./demo.parts/cgu_0.mjs`) must be rewritten while preserving:
    //   1. transitive `"use client"` detection on `rawCode` against `targetPath`
    //   2. dynamic `import("./" + name)` concatenation untouched.
    const appRoot = path.join(tmp.dir, "apps", "web");
    fs.mkdirSync(appRoot, { recursive: true });
    const partsDir = path.join(fx.outDir, "demo.parts");
    fs.mkdirSync(partsDir, { recursive: true });
    fs.writeFileSync(
      path.join(partsDir, "cgu_0.mjs"),
      'import { useState } from "react";\nexport function useDemo() { return useState(0); }\n',
      "utf8"
    );
    fs.writeFileSync(
      fx.report.program,
      [
        'import * as __rt from "./shared.runtime.mjs";',
        'import { helper } from "./shared.mjs";',
        'import { useDemo } from "./demo.parts/cgu_0.mjs";',
        'export function run(name) { return [helper(__rt), useDemo(), import("./" + name)]; }',
        "",
      ].join("\n"),
      "utf8"
    );
    const monoCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: appRoot,
      cargoMiresBin: [process.execPath, mockBin],
    });
    const monoAlias = monoCfg.resolveAlias["virtual:mires"];
    assert.ok(monoAlias.startsWith("./target/mires-turbopack/"), monoAlias);
    const monoSentinelPath = path.resolve(appRoot, monoAlias);
    const monoOpts = monoCfg.rules["*.mires-entry.mjs"].loaders[0].options;
    let monoResult = null;
    turboLoader.call(
      {
        resourcePath: monoSentinelPath,
        getOptions: () => monoOpts,
        addDependency() {},
        addContextDependency() {},
        callback(err, code) {
          monoResult = { err, code };
        },
      },
      fs.readFileSync(monoSentinelPath, "utf8")
    );
    assert.equal(monoResult.err, null);
    assert.ok(
      monoResult.code.startsWith('"use client";\n'),
      `expected transitive .parts/ React import to prepend "use client":\n${monoResult.code}`
    );
    const relOutDir = path
      .relative(path.dirname(monoSentinelPath), fx.outDir)
      .split(path.sep)
      .join("/");
    assert.ok(
      monoResult.code.includes(`from "${relOutDir}/shared.runtime.mjs"`),
      monoResult.code
    );
    assert.ok(
      monoResult.code.includes(`from "${relOutDir}/shared.mjs"`),
      monoResult.code
    );
    assert.ok(
      monoResult.code.includes(`from "${relOutDir}/demo.parts/cgu_0.mjs"`),
      monoResult.code
    );
    assert.ok(
      monoResult.code.includes('import("./" + name)'),
      `concatenated dynamic import prefix must not be rewritten:\n${monoResult.code}`
    );

    // Composing multiple `withMires` calls with distinct `virtualId`s must keep non-overlapping
    // Turbopack loader rules so the second crate does not overwrite the first crate's options.
    const prevTurbo = process.env.TURBOPACK;
    process.env.TURBOPACK = "1";
    try {
      const billingDir = path.join(tmp.dir, "crates", "billing");
      fs.mkdirSync(billingDir, { recursive: true });
      const composed = withMires(
        withMires(
          {},
          {
            crateDir: tmp.dir,
            projectRoot: tmp.dir,
            cargoMiresBin: [process.execPath, mockBin],
          }
        ),
        {
          crateDir: billingDir,
          projectRoot: tmp.dir,
          virtualId: "virtual:mires-billing",
          cargoMiresBin: [process.execPath, mockBin],
        }
      );
      const rules = composed.turbopack.rules;
      assert.ok(rules["*.mires-entry.mjs"], "default virtual:mires rule must be preserved");
      assert.ok(
        rules["*.mires-entry-mires-billing.mjs"],
        "custom virtualId must register a disjoint Turbopack rule glob"
      );
      assert.equal(rules["*.mires-entry.mjs"].loaders[0].options.crateDir, tmp.dir);
      assert.equal(
        rules["*.mires-entry-mires-billing.mjs"].loaders[0].options.crateDir,
        billingDir
      );
      assert.ok(
        composed.turbopack.resolveAlias["virtual:mires-billing"].endsWith(
          ".mires-entry-mires-billing.mjs"
        )
      );
    } finally {
      if (prevTurbo === undefined) delete process.env.TURBOPACK;
      else process.env.TURBOPACK = prevTurbo;
    }
  } finally {
    tmp.cleanup();
  }
});

test("getMiresTurbopackConfig proxies loader inside projectRoot when unplugin-mires is external and keeps direct path when inside projectRoot", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    const mockBin = path.join(tmp.dir, "fake-cargo-mires.mjs");
    fs.writeFileSync(
      mockBin,
      `console.log(${JSON.stringify(JSON.stringify(fx.report))});\n`,
      "utf8"
    );

    // Turbopack needs a project-local proxy for an external loader.
    const externalCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });
    const externalRule = externalCfg.rules["*.mires-entry.mjs"].loaders[0];
    assert.equal(externalRule.loader, "./target/mires-turbopack/turbopack-loader.cjs");
    const proxyPath = path.resolve(tmp.dir, externalRule.loader);
    assert.ok(fs.existsSync(proxyPath), "expected local Turbopack proxy loader to be written");
    const proxySrc = fs.readFileSync(proxyPath, "utf8");
    const realLoaderPath = path.join(__dirname, "turbopack-loader.cjs");
    assert.equal(proxySrc, `module.exports = require(${JSON.stringify(realLoaderPath)});\n`);
    const loadedProxy = require(proxyPath);
    assert.equal(typeof loadedProxy, "function");

    // 2. Installed inside `<projectRoot>/node_modules/unplugin-mires`: keeps the direct loader path
    //    without writing a proxy file.
    const insideRoot = path.join(tmp.dir, "inside-app");
    const insideFx = writeFixtureArtifacts(insideRoot, { withReactImport: false });
    const insideMockBin = path.join(insideRoot, "fake-cargo-mires.mjs");
    fs.writeFileSync(
      insideMockBin,
      `console.log(${JSON.stringify(JSON.stringify(insideFx.report))});\n`,
      "utf8"
    );
    const pkgDir = path.join(insideRoot, "node_modules", "unplugin-mires");
    fs.mkdirSync(pkgDir, { recursive: true });
    for (const file of ["core.mjs", "webpack.mjs", "next.mjs", "turbopack-loader.cjs"]) {
      fs.copyFileSync(path.join(__dirname, file), path.join(pkgDir, file));
    }
    const localNextMod = await import(pathToFileURL(path.join(pkgDir, "next.mjs")).href);
    const insideCfg = localNextMod.getMiresTurbopackConfig({
      crateDir: insideRoot,
      projectRoot: insideRoot,
      cargoMiresBin: [process.execPath, insideMockBin],
    });
    const insideRule = insideCfg.rules["*.mires-entry.mjs"].loaders[0];
    assert.equal(
      fs.realpathSync(insideRule.loader),
      fs.realpathSync(path.join(pkgDir, "turbopack-loader.cjs"))
    );
    assert.ok(
      !fs.existsSync(path.resolve(insideRoot, externalRule.loader)),
      "must not write a proxy loader when turbopack-loader.cjs is already inside projectRoot"
    );
  } finally {
    tmp.cleanup();
  }
});

test("miresEsbuildPlugin resolves crate-local .tsx/.css without mires-file namespace and skips rebuilds on JS-only edits", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const buttonTsx = path.join(fx.srcDir, "Button.tsx");
    const stylesCss = path.join(fx.srcDir, "styles.css");
    fs.writeFileSync(buttonTsx, "export const Button = () => null;\n", "utf8");
    fs.writeFileSync(stylesCss, ".btn { color: green; }\n", "utf8");

    let buildCount = 0;
    const onStartHandlers = [];
    const onResolveHandlers = [];
    const onDisposeHandlers = [];

    const plugin = miresEsbuildPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      execBuild: async () => {
        buildCount += 1;
        return fx.report;
      },
    });
    plugin.setup({
      initialOptions: { absWorkingDir: tmp.dir },
      onStart: (cb) => onStartHandlers.push(cb),
      onResolve: (opts, cb) => onResolveHandlers.push({ opts, cb }),
      onLoad: () => {},
      onDispose: (cb) => onDisposeHandlers.push(cb),
    });

    assert.equal(onDisposeHandlers.length, 1);
    await onStartHandlers[0]();
    assert.equal(buildCount, 1);

    const resolver = onResolveHandlers[0].cb;
    // Emitted artifact stays in `mires-file` namespace.
    assert.deepEqual(await resolver({ path: "./helper.js", importer: fx.programPath }), {
      path: fx.helperPath,
      namespace: "mires-file",
    });
    // Crate-local `.tsx` and `.css` source files omit `namespace` so esbuild's native loader handles them.
    assert.deepEqual(await resolver({ path: "./Button", importer: fx.programPath }), {
      path: buttonTsx,
    });
    assert.deepEqual(await resolver({ path: "./styles.css", importer: fx.programPath }), {
      path: stylesCss,
    });

    // Watch rebuild triggered by a JS-only edit (no tracked Rust files modified) -> skips cargo-mires build!
    fs.writeFileSync(path.join(tmp.dir, "unrelated.ts"), "export const x = 1;\n", "utf8");
    await onStartHandlers[0]();
    assert.equal(buildCount, 1);

    // Watch rebuild after editing a tracked Rust source file -> rebuilds!
    fs.writeFileSync(fx.rsFile, "// updated rust code\n", "utf8");
    await onStartHandlers[0]();
    assert.equal(buildCount, 2);

    onDisposeHandlers[0]();
  } finally {
    tmp.cleanup();
  }
});

test("miresBunPlugin onLoad honors useClient and sourceMap: false and supports crate-local .tsx in real Bun", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const compTsx = path.join(fx.srcDir, "Widget.tsx");
    fs.writeFileSync(compTsx, "export const WIDGET_VALUE: number = 9;\n", "utf8");

    const onLoadHandlers = [];
    const onResolveHandlers = [];
    let onStartCb = null;
    const plugin = miresBunPlugin({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      useClient: "auto",
      sourceMap: false,
      execBuild: async () => fx.report,
    });
    plugin.setup({
      onStart: (cb) => (onStartCb = cb),
      onResolve: (opts, cb) => onResolveHandlers.push({ opts, cb }),
      onLoad: (opts, cb) => onLoadHandlers.push({ opts, cb }),
    });
    await onStartCb();
    assert.equal(onLoadHandlers.length, 1);

    const loadedProgram = await onLoadHandlers[0].cb({ path: fx.programPath, namespace: "file" });
    assert.ok(loadedProgram.contents.startsWith('"use client";\n'));
    assert.doesNotMatch(loadedProgram.contents, /sourceMappingURL/);

    const resolvedTsx = onResolveHandlers[2].cb({ path: "./Widget", importer: fx.programPath });
    assert.deepEqual(resolvedTsx, { path: compTsx, namespace: "file" });

    // Verify in real Bun.build when `bun` is installed.
    const bunCheck = spawnSync("bun", ["--version"], { encoding: "utf8" });
    if (bunCheck.status === 0) {
      fs.writeFileSync(
        fx.programPath,
        [
          'import { WIDGET_VALUE } from "./Widget";',
          'import { double } from "./helper.js";',
          "export function compute(x) { return double(x) + WIDGET_VALUE; }",
          "//# sourceMappingURL=demo.mjs.map",
          "",
        ].join("\n"),
        "utf8"
      );
      const entryFile = path.join(tmp.dir, "bun-tsx-entry.mjs");
      fs.writeFileSync(
        entryFile,
        'import { compute } from "virtual:mires";\nexport const out = compute(5);\n',
        "utf8"
      );
      const runner = path.join(tmp.dir, "run-bun-tsx.mjs");
      const bunPluginUrl = pathToFileURL(path.join(__dirname, "bun.mjs")).href;
      fs.writeFileSync(
        runner,
        [
          `import fs from "node:fs";`,
          `import { miresBunPlugin } from ${JSON.stringify(bunPluginUrl)};`,
          `const loadedByPath = new Map();`,
          `const rawPlugin = miresBunPlugin({ crateDir: ${JSON.stringify(tmp.dir)}, projectRoot: ${JSON.stringify(tmp.dir)}, useClient: true, sourceMap: false, execBuild: async () => (${JSON.stringify(fx.report)}) });`,
          `const spiedPlugin = {`,
          `  name: rawPlugin.name,`,
          `  setup(build) {`,
          `    rawPlugin.setup({`,
          `      ...build,`,
          `      onStart: build.onStart ? build.onStart.bind(build) : undefined,`,
          `      onDispose: build.onDispose ? build.onDispose.bind(build) : undefined,`,
          `      onResolve: build.onResolve.bind(build),`,
          `      onLoad(opts, cb) {`,
          `        return build.onLoad(opts, async (args) => {`,
          `          const res = await cb(args);`,
          `          if (res && typeof res.contents === "string") loadedByPath.set(args.path, res.contents);`,
          `          return res;`,
          `        });`,
          `      },`,
          `    });`,
          `  },`,
          `};`,
          `const buildRes = await Bun.build({`,
          `  entrypoints: [${JSON.stringify(entryFile)}],`,
          `  outdir: ${JSON.stringify(path.join(tmp.dir, "bun-tsx-out"))},`,
          `  plugins: [spiedPlugin],`,
          `});`,
          `if (!buildRes.success) throw new Error(JSON.stringify(buildRes.logs));`,
          `const loadedProgramCode = loadedByPath.get(${JSON.stringify(fx.programPath)}) ?? loadedByPath.get(fs.realpathSync(${JSON.stringify(fx.programPath)}));`,
          `if (!loadedProgramCode || !loadedProgramCode.startsWith('"use client";\\n')) throw new Error("onLoad missing use client directive");`,
          `if (loadedProgramCode.includes("sourceMappingURL")) throw new Error("onLoad did not strip sourceMappingURL");`,
          `const bundledCode = fs.readFileSync(buildRes.outputs[0].path, "utf8");`,
          `if (bundledCode.includes("sourceMappingURL")) throw new Error("sourceMappingURL was not stripped");`,
          `const mod = await import(buildRes.outputs[0].path);`,
          `if (mod.out !== 19) throw new Error("expected 19, got " + mod.out);`,
          `// Also verify Bun preserves the "use client" directive when the Mires artifact is an entrypoint.`,
          `const realTmp = fs.realpathSync(${JSON.stringify(tmp.dir)});`,
          `const realReport = JSON.parse(JSON.stringify(${JSON.stringify(fx.report)}).replaceAll(${JSON.stringify(tmp.dir)}, realTmp));`,
          `const directRes = await Bun.build({`,
          `  entrypoints: [realReport.program],`,
          `  outdir: ${JSON.stringify(path.join(tmp.dir, "bun-tsx-direct"))},`,
          `  plugins: [miresBunPlugin({ crateDir: realTmp, projectRoot: realTmp, useClient: true, sourceMap: false, execBuild: async () => realReport })],`,
          `});`,
          `if (!directRes.success) throw new Error(JSON.stringify(directRes.logs));`,
          `const directCode = fs.readFileSync(directRes.outputs[0].path, "utf8");`,
          `if (!directCode.includes("use client")) throw new Error("missing use client in direct entrypoint bundle");`,
          `console.log("BUN_LOADMODULE_TSX_OK");`,
          "",
        ].join("\n"),
        "utf8"
      );
      const run = spawnSync("bun", ["run", runner], { cwd: tmp.dir, encoding: "utf8" });
      assert.equal(run.status, 0, `Bun loadModule+tsx failed:\n${run.stdout}\n${run.stderr}`);
      assert.match(run.stdout, /BUN_LOADMODULE_TSX_OK/);
    }
  } finally {
    tmp.cleanup();
  }
});

test("resolveMiresLinkBinary discovers mires-link via toolchain path, MIRES_HOME, and PATH, and build waits for daemon socket", async () => {
  const tmp = makeTempWorkspace();
  try {
    const binName = process.platform === "win32" ? "mires-link.exe" : "mires-link";

    // 1. Query `cargo-mires toolchain path`
    const tcRoot = path.join(tmp.dir, "managed-tc");
    const tcBin = path.join(tcRoot, "bin", binName);
    fs.mkdirSync(path.dirname(tcBin), { recursive: true });
    fs.writeFileSync(tcBin, "#!/bin/sh\n", "utf8");

    const fakeCargoMires = path.join(tmp.dir, "fake-cargo-mires-tc.mjs");
    fs.writeFileSync(
      fakeCargoMires,
      `if (process.argv[2] === "toolchain" && process.argv[3] === "path") { console.log(${JSON.stringify(tcRoot)}); process.exit(0); } process.exit(1);\n`,
      "utf8"
    );

    const viaToolchain = resolveMiresLinkBinary(
      { crateDir: tmp.dir, cargoMiresBin: [process.execPath, fakeCargoMires] },
      { PATH: "" }
    );
    assert.equal(viaToolchain, tcBin);

    // 2. Fallback to `$MIRES_HOME/toolchains/<version>/bin/mires-link` (newest version wins)
    const miresHome = path.join(tmp.dir, "mires-home");
    const oldBin = path.join(miresHome, "toolchains", "v0.1.0", "bin", binName);
    const newBin = path.join(miresHome, "toolchains", "v0.2.0", "bin", binName);
    fs.mkdirSync(path.dirname(oldBin), { recursive: true });
    fs.mkdirSync(path.dirname(newBin), { recursive: true });
    fs.writeFileSync(oldBin, "", "utf8");
    fs.writeFileSync(newBin, "", "utf8");

    const failingCargo = path.join(tmp.dir, "fail-cargo.mjs");
    fs.writeFileSync(failingCargo, "process.exit(1);\n", "utf8");

    const viaMiresHome = resolveMiresLinkBinary(
      { crateDir: tmp.dir, cargoMiresBin: [process.execPath, failingCargo] },
      { MIRES_HOME: miresHome, PATH: "" }
    );
    assert.equal(viaMiresHome, newBin);

    const viaPinnedTc = resolveMiresLinkBinary(
      { crateDir: tmp.dir, cargoMiresBin: [process.execPath, failingCargo] },
      { MIRES_HOME: miresHome, MIRES_TOOLCHAIN: "0.1.0", PATH: "" }
    );
    assert.equal(viaPinnedTc, oldBin);

    // 3. Fallback to `mires-link` on `PATH`
    const pathBinDir = path.join(tmp.dir, "path-bin");
    const pathBin = path.join(pathBinDir, binName);
    fs.mkdirSync(pathBinDir, { recursive: true });
    fs.writeFileSync(pathBin, "", "utf8");
    const viaPath = resolveMiresLinkBinary(
      { crateDir: tmp.dir, cargoMiresBin: [process.execPath, failingCargo] },
      { MIRES_HOME: path.join(tmp.dir, "empty-home"), PATH: pathBinDir }
    );
    assert.equal(viaPath, pathBin);

    // 4. Bounded poll waits for daemon socket to appear before first `build()`, then cleans up reliably.
    if (process.platform !== "win32") {
      const fx = writeFixtureArtifacts(tmp.dir);
      const fakeDaemonBin = path.join(tmp.dir, "fake-mires-link");
      fs.writeFileSync(
        fakeDaemonBin,
        [
          `#!${process.execPath}`,
          'const fs = require("node:fs");',
          'if (process.argv.includes("--noop")) process.exit(0);',
          'const idx = process.argv.indexOf("--socket");',
          "const sock = idx !== -1 ? process.argv[idx + 1] : null;",
          "setTimeout(() => {",
          '  if (sock) fs.writeFileSync(sock, "ready", "utf8");',
          "}, 40);",
          'process.stdin.on("end", () => process.exit(0));',
          "process.stdin.resume();",
          "",
        ].join("\n"),
        { encoding: "utf8", mode: 0o755 }
      );
      // Warm macOS first-exec script scan so the timed 500ms socket poll measures only the 40ms startup delay.
      spawnSync(fakeDaemonBin, ["--noop"], { stdio: "ignore" });

      const seenSockFile = path.join(tmp.dir, "seen-sock.txt");
      const mockBuildBin = path.join(tmp.dir, "mock-build-with-daemon.mjs");
      fs.writeFileSync(
        mockBuildBin,
        [
          'import fs from "node:fs";',
          `fs.writeFileSync(${JSON.stringify(seenSockFile)}, process.env.MIRES_DAEMON_SOCK || "", "utf8");`,
          `console.log(${JSON.stringify(JSON.stringify(fx.report))});`,
          "",
        ].join("\n"),
        "utf8"
      );

      // The test runner keeps its own handles open. A fresh process must reach build()
      // even when the socket poll is the only thing keeping its event loop alive.
      const coreUrl = new URL("./core.mjs", import.meta.url);
      const script = `
        import { createMiresBuildSession } from ${JSON.stringify(coreUrl)};
        const session = createMiresBuildSession({
          crateDir: process.cwd(),
          projectRoot: process.cwd(),
          cargoMiresBin: [process.execPath, ${JSON.stringify(mockBuildBin)}],
        });
        const socket = session.startDevDaemon();
        await session.build();
        session.stopDevDaemon();
        process.stdout.write(socket);
      `;
      const run = spawnSync(process.execPath, ["--input-type=module", "-e", script], {
        cwd: tmp.dir,
        env: { ...process.env, MIRES_LINK_BIN: fakeDaemonBin, MIRES_DAEMON_SOCK: "" },
        encoding: "utf8",
        timeout: 10000,
      });
      assert.equal(run.status, 0, run.stderr);
      assert.ok(run.stdout, "one-shot build must complete before Node exits");
      assert.equal(fs.readFileSync(seenSockFile, "utf8"), run.stdout);
      assert.ok(!fs.existsSync(run.stdout), "stopDevDaemon should remove socket file");
    }
  } finally {
    tmp.cleanup();
  }
});

test("turbopack-loader.cjs preserves watch dependencies across compile errors, invalidates cache on failure, and recovers even on exact file revert", () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const sharedCrateDir = path.join(tmp.dir, "crates", "shared-dep");
    const sharedDepSrc = path.join(sharedCrateDir, "src");
    const sharedDepRs = path.join(sharedDepSrc, "lib.rs");
    fs.mkdirSync(sharedDepSrc, { recursive: true });
    fs.writeFileSync(sharedDepRs, "pub fn answer() -> i32 { 42 }\n", "utf8");

    const report = {
      ...fx.report,
      dep_files: [...fx.report.dep_files, sharedDepRs, sharedDepSrc],
    };

    const countFile = path.join(tmp.dir, "build-count.txt");
    const markerFile = path.join(tmp.dir, "output-marker.txt");
    fs.writeFileSync(countFile, "0", "utf8");
    fs.writeFileSync(markerFile, "v0", "utf8");

    const mockBin = path.join(tmp.dir, "fake-cargo-mires-recover.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const countFile = ${JSON.stringify(countFile)};`,
        `const markerFile = ${JSON.stringify(markerFile)};`,
        `const rsFile = ${JSON.stringify(fx.rsFile)};`,
        `const programPath = ${JSON.stringify(fx.programPath)};`,
        `const report = ${JSON.stringify(report)};`,
        'const prev = Number(fs.readFileSync(countFile, "utf8") || "0");',
        'fs.writeFileSync(countFile, String(prev + 1), "utf8");',
        'const src = fs.readFileSync(rsFile, "utf8");',
        'if (src.includes("BROKEN_SYNTAX")) {',
        '  console.error("error: simulated rust syntax error in src/lib.rs:1:1");',
        "  process.exit(101);",
        "}",
        'const marker = fs.readFileSync(markerFile, "utf8").trim();',
        'fs.writeFileSync(programPath, `import * as React from "react";\\nexport const version = ${JSON.stringify(marker)};\\nexport function useVal() { return React ? version : ""; }\\n`, "utf8");',
        "console.log(JSON.stringify(report));",
        "",
      ].join("\n"),
      "utf8"
    );

    const turboCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 1);

    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoaderPath = path.isAbsolute(ruleLoader.loader)
      ? ruleLoader.loader
      : path.resolve(tmp.dir, ruleLoader.loader);
    const turboLoader = require(turboLoaderPath);

    const invokeLoader = (sentinelRelPath, extraOpts = {}) => {
      const sentinelAbs = path.resolve(tmp.dir, sentinelRelPath);
      const sentinelSource = fs.readFileSync(sentinelAbs, "utf8");
      const deps = [];
      const ctxDeps = [];
      let callbackRes = null;
      let thrown = null;
      try {
        turboLoader.call(
          {
            resourcePath: sentinelAbs,
            getOptions: () => ({ ...ruleLoader.options, ...extraOpts }),
            addDependency: (d) => deps.push(d),
            addContextDependency: (d) => ctxDeps.push(d),
            callback: (err, code, map) => {
              if (err) throw err;
              callbackRes = { code, map };
            },
          },
          sentinelSource
        );
      } catch (err) {
        thrown = err;
      }
      return { res: callbackRes, thrown, deps, ctxDeps };
    };

    // Initial load reuses fresh startup cache (zero extra builds).
    const initial = invokeLoader(turboCfg.resolveAlias["virtual:mires"]);
    assert.equal(initial.thrown, null);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 1);
    assert.match(initial.res.code, /"v0"/);

    // Save exact original source + timestamps to simulate an exact revert (e.g. git checkout / Cmd+Z).
    const origContent = fs.readFileSync(fx.rsFile, "utf8");
    const origStat = fs.statSync(fx.rsFile);

    // Introduce a Rust syntax error -> loader MUST throw AND STILL register all watch deps!
    fs.writeFileSync(fx.rsFile, "fn broken( { BROKEN_SYNTAX }\n", "utf8");
    const firstFail = invokeLoader(turboCfg.resolveAlias["virtual:mires"]);
    assert.ok(firstFail.thrown, "expected compile error to be thrown");
    assert.match(firstFail.thrown.message, /simulated rust syntax error/);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 2);
    assert.ok(firstFail.deps.includes(fx.rsFile), "failed build must still watch src/lib.rs");
    assert.ok(firstFail.deps.includes(fx.cargoToml), "failed build must still watch Cargo.toml");
    assert.ok(firstFail.deps.includes(sharedDepRs), "failed build must retain prior workspace dep_files");
    assert.ok(firstFail.ctxDeps.includes(fx.srcDir), "failed build must still watch src/ directory");
    assert.ok(firstFail.ctxDeps.includes(sharedDepSrc), "failed build must retain prior workspace dir dep");

    // Verify cache file was invalidated while preserving lastDepFiles.
    const cacheAfterFail = JSON.parse(fs.readFileSync(ruleLoader.options.cacheFile, "utf8"));
    assert.equal(cacheAfterFail.failed, true);
    assert.equal(cacheAfterFail.report, null);
    assert.ok(cacheAfterFail.lastDepFiles.includes(sharedDepRs));

    // A second consecutive failure (e.g. sibling chunk or another broken edit) must NOT serve
    // stale pre-error cache AND must still retain workspace dep_files from before the error.
    const secondFail = invokeLoader(turboCfg.resolveAlias["virtual:mires/counter"]);
    assert.ok(secondFail.thrown, "sibling chunk must also fail while build is broken");
    assert.match(secondFail.thrown.message, /simulated rust syntax error/);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 3);
    assert.ok(secondFail.deps.includes(sharedDepRs));
    assert.ok(secondFail.deps.includes(fx.rsFile));
    assert.ok(secondFail.ctxDeps.includes(fx.srcDir));

    // Revert src/lib.rs back to the EXACT original bytes AND mtime/atime from v0!
    // Even with identical stat metadata, the invalidated cache must force a real rebuild.
    fs.writeFileSync(markerFile, "v1-recovered", "utf8");
    fs.writeFileSync(fx.rsFile, origContent, "utf8");
    fs.utimesSync(fx.rsFile, origStat.atime, origStat.mtime);

    const recovered = invokeLoader(turboCfg.resolveAlias["virtual:mires"]);
    assert.equal(recovered.thrown, null, `expected clean recovery, got: ${recovered.thrown?.message}`);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 4);
    assert.match(recovered.res.code, /"v1-recovered"/);
    assert.ok(recovered.deps.includes(fx.rsFile));
    assert.ok(recovered.ctxDeps.includes(fx.srcDir));

    // Sibling chunk reuses the newly recovered build cache without rebuilding again.
    const recoveredChunk = invokeLoader(turboCfg.resolveAlias["virtual:mires/counter"]);
    assert.equal(recoveredChunk.thrown, null);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 4);
  } finally {
    tmp.cleanup();
  }
});

test("turbopack-loader.cjs registers crate fallback dependencies on cold compile failures (exit error, ENOENT, malformed JSON, manifestPath) and recovers", () => {
  const tmp = makeTempWorkspace();
  try {
    const nestedCrateDir = path.join(tmp.dir, "crates", "app");
    const fx = writeFixtureArtifacts(nestedCrateDir, { withReactImport: false });
    const buildRs = path.join(nestedCrateDir, "build.rs");
    fs.writeFileSync(buildRs, "fn main() {}\n", "utf8");

    const modeFile = path.join(tmp.dir, "mock-mode.txt");
    const mockBin = path.join(tmp.dir, "fake-cargo-cold.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const modeFile = ${JSON.stringify(modeFile)};`,
        `const report = ${JSON.stringify(fx.report)};`,
        'const mode = fs.readFileSync(modeFile, "utf8").trim();',
        'if (mode === "exit-error") {',
        '  console.error("error[E0425]: cannot find value `missing`");',
        "  process.exit(101);",
        "}",
        'if (mode === "malformed-json") {',
        '  console.log("not valid json output");',
        "  process.exit(0);",
        "}",
        "console.log(JSON.stringify(report));",
        "",
      ].join("\n"),
      "utf8"
    );

    const turboLoader = require(path.join(__dirname, "turbopack-loader.cjs"));
    const runCold = (opts) => {
      const deps = [];
      const ctxDeps = [];
      let callbackRes = null;
      let thrown = null;
      try {
        turboLoader.call(
          {
            getOptions: () => opts,
            addDependency: (d) => deps.push(d),
            addContextDependency: (d) => ctxDeps.push(d),
            callback: (err, code, map) => {
              if (err) throw err;
              callbackRes = { code, map };
            },
          },
          '// mires-turbopack-sentinel:{"chunk":null}\n'
        );
      } catch (err) {
        thrown = err;
      }
      return { res: callbackRes, thrown, deps, ctxDeps };
    };

    const baseOpts = {
      crateDir: tmp.dir,
      manifestPath: path.join("crates", "app", "Cargo.toml"),
      profile: "dev",
      cargoMiresBin: [process.execPath, mockBin],
    };

    // 1. Cold build non-zero exit with NO cacheFile at all -> registers manifestPath + src/ + .rs + build.rs!
    fs.writeFileSync(modeFile, "exit-error", "utf8");
    const exitFail = runCold(baseOpts);
    assert.ok(exitFail.thrown);
    assert.match(exitFail.thrown.message, /cannot find value `missing`/);
    assert.ok(exitFail.deps.includes(fx.cargoToml), "cold failure must watch manifest Cargo.toml");
    assert.ok(exitFail.deps.includes(fx.rsFile), "cold failure must watch src/lib.rs");
    assert.ok(exitFail.deps.includes(buildRs), "cold failure must watch build.rs");
    assert.ok(exitFail.ctxDeps.includes(fx.srcDir), "cold failure must watch src/ directory");

    // 2. Cold build ENOENT (missing binary) -> still registers fallback deps!
    const enoentFail = runCold({
      ...baseOpts,
      cargoMiresBin: path.join(tmp.dir, "does-not-exist-cargo-mires"),
    });
    assert.ok(enoentFail.thrown);
    assert.match(enoentFail.thrown.message, /not found/i);
    assert.ok(enoentFail.deps.includes(fx.cargoToml));
    assert.ok(enoentFail.deps.includes(fx.rsFile));
    assert.ok(enoentFail.ctxDeps.includes(fx.srcDir));

    // 3. Cold build malformed JSON -> still registers fallback deps!
    fs.writeFileSync(modeFile, "malformed-json", "utf8");
    const jsonFail = runCold(baseOpts);
    assert.ok(jsonFail.thrown);
    assert.match(jsonFail.thrown.message, /malformed JSON/);
    assert.ok(jsonFail.deps.includes(fx.cargoToml));
    assert.ok(jsonFail.deps.includes(fx.rsFile));
    assert.ok(jsonFail.ctxDeps.includes(fx.srcDir));

    // 4. Fixing the Rust crate recovers cleanly on the very next loader run!
    fs.writeFileSync(modeFile, "ok", "utf8");
    const recovered = runCold(baseOpts);
    assert.equal(recovered.thrown, null);
    assert.match(recovered.res.code, /export function compute/);
    assert.ok(recovered.deps.includes(fx.rsFile));
    assert.ok(recovered.ctxDeps.includes(fx.srcDir));
  } finally {
    tmp.cleanup();
  }
});

test("getMiresTurbopackConfig defers startup compile errors to turbopack-loader in NODE_ENV=development and throws outside dev", () => {
  const tmp = makeTempWorkspace();
  const prevNodeEnv = process.env.NODE_ENV;
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    const modeFile = path.join(tmp.dir, "startup-mode.txt");
    fs.writeFileSync(modeFile, "fail", "utf8");
    const mockBin = path.join(tmp.dir, "fake-cargo-startup.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const modeFile = ${JSON.stringify(modeFile)};`,
        `const report = ${JSON.stringify(fx.report)};`,
        'if (fs.readFileSync(modeFile, "utf8").trim() === "fail") {',
        '  console.error("error: startup rust compile failure");',
        "  process.exit(101);",
        "}",
        "console.log(JSON.stringify(report));",
        "",
      ].join("\n"),
      "utf8"
    );

    // Production / non-dev startup MUST still throw immediately on build failure.
    process.env.NODE_ENV = "production";
    assert.throws(
      () =>
        getMiresTurbopackConfig({
          crateDir: tmp.dir,
          projectRoot: tmp.dir,
          cargoMiresBin: [process.execPath, mockBin],
        }),
      /startup rust compile failure/
    );

    // Development startup (`next dev`) returns valid aliases + rules so Turbopack can surface the
    // error in the dev overlay and automatically recover once the user fixes src/lib.rs.
    process.env.NODE_ENV = "development";
    const devCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      chunks: { counter: "step" },
      cargoMiresBin: [process.execPath, mockBin],
    });
    assert.ok(devCfg.resolveAlias["virtual:mires"]);
    assert.ok(devCfg.resolveAlias["virtual:mires/counter"]);
    assert.ok(devCfg.rules["*.mires-entry.mjs"]);

    const ruleLoader = devCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoader = require(
      path.isAbsolute(ruleLoader.loader)
        ? ruleLoader.loader
        : path.resolve(tmp.dir, ruleLoader.loader)
    );
    const entrySentinel = path.resolve(tmp.dir, devCfg.resolveAlias["virtual:mires"]);

    const failDeps = [];
    const failCtxDeps = [];
    assert.throws(
      () =>
        turboLoader.call(
          {
            resourcePath: entrySentinel,
            getOptions: () => ruleLoader.options,
            addDependency: (d) => failDeps.push(d),
            addContextDependency: (d) => failCtxDeps.push(d),
          },
          fs.readFileSync(entrySentinel, "utf8")
        ),
      /startup rust compile failure/
    );
    assert.ok(failDeps.includes(fx.rsFile));
    assert.ok(failDeps.includes(fx.cargoToml));
    assert.ok(failCtxDeps.includes(fx.srcDir));

    // Fix the error -> loader succeeds and rewrites sibling `./helper.js` import cleanly.
    fs.writeFileSync(modeFile, "ok", "utf8");
    let recoveredCode = null;
    turboLoader.call(
      {
        resourcePath: entrySentinel,
        getOptions: () => ruleLoader.options,
        addDependency() {},
        addContextDependency() {},
        callback(err, code) {
          assert.equal(err, null);
          recoveredCode = code;
        },
      },
      fs.readFileSync(entrySentinel, "utf8")
    );
    assert.match(recoveredCode, /export function compute/);
    assert.match(recoveredCode, /\.\.\/mires\/helper\.js/);
  } finally {
    if (prevNodeEnv === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = prevNodeEnv;
    tmp.cleanup();
  }
});

test("MiresWebpackPlugin recovers from watch-mode initial and rebuild compile failures while keeping non-watch failures fatal", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    const extraWorkspaceDir = path.join(tmp.dir, "crates", "shared");
    const extraWorkspaceSrc = path.join(extraWorkspaceDir, "src");
    const extraWorkspaceRs = path.join(extraWorkspaceSrc, "lib.rs");
    fs.mkdirSync(extraWorkspaceSrc, { recursive: true });
    fs.writeFileSync(extraWorkspaceRs, "pub fn x() -> i32 { 1 }\n", "utf8");

    const reportWithWorkspace = {
      ...fx.report,
      dep_files: [...fx.report.dep_files, extraWorkspaceRs, extraWorkspaceSrc],
    };

    const createMockWebpackHarness = (plugin, { watchMode }) => {
      const hooks = {
        watchRun: [],
        beforeCompile: [],
        thisCompilation: [],
        afterCompile: [],
        normalModuleFactory: [],
        shutdown: [],
      };
      const compiler = {
        context: tmp.dir,
        watchMode,
        options: { mode: watchMode ? "development" : "production" },
        hooks: {
          watchRun: { tapPromise: (_n, fn) => hooks.watchRun.push(fn) },
          beforeCompile: { tapPromise: (_n, fn) => hooks.beforeCompile.push(fn) },
          thisCompilation: { tap: (_n, fn) => hooks.thisCompilation.push(fn) },
          afterCompile: { tap: (_n, fn) => hooks.afterCompile.push(fn) },
          normalModuleFactory: { tap: (_n, fn) => hooks.normalModuleFactory.push(fn) },
          shutdown: { tap: (_n, fn) => hooks.shutdown.push(fn) },
        },
      };
      plugin.apply(compiler);

      const beforeResolveHooks = [];
      const afterResolveHooks = [];
      for (const fn of hooks.normalModuleFactory) {
        fn({
          hooks: {
            beforeResolve: { tapPromise: (_n, cb) => beforeResolveHooks.push(cb) },
            afterResolve: { tap: (_n, cb) => afterResolveHooks.push(cb) },
          },
        });
      }

      const runCompilationCycle = async ({
        triggerWatchRun = false,
        modifiedFiles,
        removedFiles,
        resolveVirtual = true,
      } = {}) => {
        if (triggerWatchRun) {
          for (const fn of hooks.watchRun) {
            await fn({ modifiedFiles, removedFiles });
          }
        }
        for (const fn of hooks.beforeCompile) {
          await fn();
        }
        const sealHooks = [];
        const compilation = {
          errors: [],
          fileDependencies: new Set(),
          contextDependencies: new Set(),
          hooks: {
            seal: { tap: (_n, cb) => sealHooks.push(cb) },
          },
        };
        for (const fn of hooks.thisCompilation) {
          fn(compilation);
        }
        let resolvedRequest = null;
        if (resolveVirtual) {
          const resolveData = { request: "virtual:mires" };
          try {
            for (const fn of beforeResolveHooks) {
              await fn(resolveData);
            }
            resolvedRequest = resolveData.request;
          } catch (err) {
            // Simulate Webpack recording a wrapped resolve error on compilation.errors.
            const wrapped = new Error(`Module build failed: ${err.message}`);
            wrapped.error = err;
            compilation.errors.push(wrapped);
          }
        }
        for (const fn of sealHooks) {
          fn();
        }
        for (const fn of hooks.afterCompile) {
          fn(compilation);
        }
        return { compilation, resolvedRequest };
      };

      return {
        hooks,
        beforeResolveHooks,
        afterResolveHooks,
        runCompilationCycle,
        shutdown: () => hooks.shutdown.forEach((fn) => fn()),
      };
    };

    // --- 1. Watch-mode INITIAL compile failure -> recovery ---
    let coldShouldFail = true;
    let coldBuildCount = 0;
    const coldPlugin = miresWebpackPlugin({
      crateDir: tmp.dir,
      execBuild: async () => {
        coldBuildCount += 1;
        if (coldShouldFail) {
          throw new Error("initial rust compile failure in src/lib.rs:1:1");
        }
        return reportWithWorkspace;
      },
    });
    const coldHarness = createMockWebpackHarness(coldPlugin, { watchMode: true });

    const coldFailCycle = await coldHarness.runCompilationCycle({
      triggerWatchRun: true,
      resolveVirtual: true,
    });
    assert.equal(
      coldBuildCount,
      1,
      "beforeCompile and beforeResolve must not redundantly re-invoke cargo-mires after watchRun failed"
    );
    assert.equal(coldFailCycle.resolvedRequest, null);
    assert.equal(
      coldFailCycle.compilation.errors.length,
      1,
      "compilation.errors must report the Rust error once without duplicating"
    );
    assert.match(coldFailCycle.compilation.errors[0].message, /initial rust compile failure/);
    assert.ok(
      coldFailCycle.compilation.fileDependencies.has(fx.cargoToml),
      "afterCompile must attach Cargo.toml on initial failure"
    );
    assert.ok(
      coldFailCycle.compilation.fileDependencies.has(fx.rsFile),
      "afterCompile must attach src/lib.rs on initial failure"
    );
    assert.ok(
      coldFailCycle.compilation.contextDependencies.has(fx.srcDir),
      "afterCompile must attach src/ on initial failure"
    );

    // Fix the Rust syntax error -> next watchRun rebuilds and recovers cleanly!
    coldShouldFail = false;
    const coldRecovered = await coldHarness.runCompilationCycle({
      triggerWatchRun: true,
      modifiedFiles: new Set([fx.rsFile]),
      removedFiles: new Set(),
      resolveVirtual: true,
    });
    assert.equal(coldBuildCount, 2);
    assert.equal(coldRecovered.compilation.errors.length, 0);
    assert.equal(coldRecovered.resolvedRequest, fx.programPath);
    assert.ok(coldRecovered.compilation.fileDependencies.has(extraWorkspaceRs));
    assert.ok(coldRecovered.compilation.contextDependencies.has(extraWorkspaceSrc));
    coldHarness.shutdown();

    // --- 2. Watch-mode REBUILD failure after prior success -> JS edit -> recovery ---
    let rebuildShouldFail = false;
    let rebuildCount = 0;
    const rebuildPlugin = miresWebpackPlugin({
      crateDir: tmp.dir,
      execBuild: async () => {
        rebuildCount += 1;
        if (rebuildShouldFail) {
          throw new Error("rebuild rust syntax error in src/lib.rs:4:2");
        }
        return reportWithWorkspace;
      },
    });
    const rebuildHarness = createMockWebpackHarness(rebuildPlugin, { watchMode: true });

    const initialOk = await rebuildHarness.runCompilationCycle({
      triggerWatchRun: true,
      resolveVirtual: true,
    });
    assert.equal(rebuildCount, 1);
    assert.equal(initialOk.compilation.errors.length, 0);
    assert.equal(initialOk.resolvedRequest, fx.programPath);

    // Capture loader options attached via afterResolve so we can test webpack-loader.cjs too.
    const resolveData = { createData: { resource: fx.programPath, loaders: [] } };
    rebuildHarness.afterResolveHooks[0](resolveData);
    const loaderOpts = resolveData.createData.loaders[0].options;
    const webpackLoader = require(WEBPACK_LOADER_PATH);
    const runWebpackLoader = () =>
      new Promise((resolve, reject) => {
        webpackLoader.call(
          {
            resourcePath: fx.programPath,
            getOptions: () => loaderOpts,
            async: () => (err, code, map) => {
              if (err) reject(err);
              else resolve({ code, map });
            },
          },
          fs.readFileSync(fx.programPath, "utf8")
        );
      });

    // Break Rust code -> rebuild fails while cached module graph does NOT re-run beforeResolve.
    rebuildShouldFail = true;
    const failedRebuild = await rebuildHarness.runCompilationCycle({
      triggerWatchRun: true,
      modifiedFiles: new Set([fx.rsFile]),
      removedFiles: new Set(),
      resolveVirtual: false,
    });
    assert.equal(rebuildCount, 2);
    assert.equal(failedRebuild.compilation.errors.length, 1);
    assert.match(failedRebuild.compilation.errors[0].message, /rebuild rust syntax error/);
    assert.ok(failedRebuild.compilation.fileDependencies.has(fx.rsFile));
    assert.ok(failedRebuild.compilation.fileDependencies.has(fx.cargoToml));
    assert.ok(
      failedRebuild.compilation.fileDependencies.has(extraWorkspaceRs),
      "failed rebuild must preserve prior workspace dep_files"
    );
    assert.ok(failedRebuild.compilation.contextDependencies.has(fx.srcDir));
    assert.ok(failedRebuild.compilation.contextDependencies.has(extraWorkspaceSrc));

    // webpack-loader.cjs must also surface the active Rust build error instead of serving stale output.
    await assert.rejects(() => runWebpackLoader(), /rebuild rust syntax error/);

    // An unrelated JS-only edit while Rust is still broken must NOT re-run cargo-mires,
    // and must STILL report the active Rust error and keep Rust watch dependencies registered.
    const jsEditWhileBroken = await rebuildHarness.runCompilationCycle({
      triggerWatchRun: true,
      modifiedFiles: new Set([path.join(tmp.dir, "app", "page.tsx")]),
      removedFiles: new Set(),
      resolveVirtual: false,
    });
    assert.equal(rebuildCount, 2);
    assert.equal(jsEditWhileBroken.compilation.errors.length, 1);
    assert.match(jsEditWhileBroken.compilation.errors[0].message, /rebuild rust syntax error/);
    assert.ok(jsEditWhileBroken.compilation.fileDependencies.has(fx.rsFile));
    assert.ok(jsEditWhileBroken.compilation.contextDependencies.has(fx.srcDir));

    // Fix Rust code -> watchRun rebuilds and recovers cleanly with zero errors!
    rebuildShouldFail = false;
    const recoveredRebuild = await rebuildHarness.runCompilationCycle({
      triggerWatchRun: true,
      modifiedFiles: new Set([fx.rsFile]),
      removedFiles: new Set(),
      resolveVirtual: true,
    });
    assert.equal(rebuildCount, 3);
    assert.equal(recoveredRebuild.compilation.errors.length, 0);
    assert.equal(recoveredRebuild.resolvedRequest, fx.programPath);
    const loadedAfterRecovery = await runWebpackLoader();
    assert.match(loadedAfterRecovery.code, /export function compute/);
    rebuildHarness.shutdown();

    // --- 3. Non-watch single-shot build failure MUST still reject cleanly ---
    const prodPlugin = miresWebpackPlugin({
      crateDir: tmp.dir,
      execBuild: async () => {
        throw new Error("production rust build failure");
      },
    });
    const prodHarness = createMockWebpackHarness(prodPlugin, { watchMode: false });
    await assert.rejects(
      () => prodHarness.hooks.beforeCompile[0](),
      /production rust build failure/
    );
    assert.ok(prodPlugin.session.getLastBuildError());
    assert.ok(prodPlugin.session.getWatchedExactPaths().has(fx.rsFile));
    assert.ok(prodPlugin.session.getWatchedDirPaths().has(fx.srcDir));
    prodHarness.shutdown();
  } finally {
    tmp.cleanup();
  }
});

test("cold-start Turbopack failure discovers chunk attributes from Rust sources without cache or explicit chunks option", () => {
  const tmp = makeTempWorkspace();
  const prevNodeEnv = process.env.NODE_ENV;
  try {
    // 1. Unit-level Rust attribute scanner checks: multiline, qualified paths, cfg_attr,
    //    raw strings, and ignoring comments/doc-comments/strings/other attributes.
    const sampleRust = [
      "// #[js_export(chunk = \"commented_line\")]",
      "/// #[js_export(chunk = \"doc_example\")]",
      "/* #[js_export(chunk = \"block_outer\")] /* #[component(export, chunk = \"nested_block\")] */ */",
      'const S: &str = "#[js_export(chunk = \\"in_string\\")]";',
      'const RAW: &str = r#"#[js_export(chunk = "in_raw_string")]"#;',
      "const CH: char = '\"';",
      "fn lifetime<'a>(x: &'a str) -> &'a str { x }",
      '#[serde(chunk = "not_mires")]',
      '#[js_export(name = "formatStatus", chunk = "logic")]',
      "pub fn format_status() {}",
      "#[mires_react::component(\n  export,\n  chunk = \"ui-panel\",\n)]",
      "pub fn Panel() {}",
      '#[cfg_attr(target_arch = "wasm32", ::mires::js_export(raw, chunk = r#"worker_1"#))]',
      "pub fn worker() {}",
      "",
    ].join("\n");
    assert.deepEqual(extractChunkNamesFromRustSource(sampleRust), [
      "logic",
      "ui-panel",
      "worker_1",
    ]);

    // 2. End-to-end cold-start getMiresTurbopackConfig with NO build-cache.json and NO chunks option.
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const logicPath = path.join(fx.outDir, "logic.mjs");
    fs.writeFileSync(
      logicPath,
      'export function formatStatus(n) { return `${n} updates`; }\n',
      "utf8"
    );
    fs.writeFileSync(
      fx.rsFile,
      [
        "#[js_export(\n  name = \"formatStatus\",\n  chunk = \"logic\",\n)]",
        "pub fn format_status(n: i32) -> String { let bad: i32 = false; format!(\"{n}\") }",
        "",
      ].join("\n"),
      "utf8"
    );
    // Nested module under src/ should also be scanned, while target/ and node_modules/ must be ignored.
    const nestedDir = path.join(fx.srcDir, "panels");
    fs.mkdirSync(nestedDir, { recursive: true });
    fs.writeFileSync(
      path.join(nestedDir, "mod.rs"),
      '#[component(export, chunk = "counter")]\npub fn Counter() {}\n',
      "utf8"
    );
    const ignoredTargetSrc = path.join(fx.srcDir, "target");
    const ignoredNodeMods = path.join(fx.srcDir, "node_modules");
    fs.mkdirSync(ignoredTargetSrc, { recursive: true });
    fs.mkdirSync(ignoredNodeMods, { recursive: true });
    fs.writeFileSync(
      path.join(ignoredTargetSrc, "fake.rs"),
      '#[js_export(chunk = "from_target")]\npub fn x() {}\n',
      "utf8"
    );
    fs.writeFileSync(
      path.join(ignoredNodeMods, "fake.rs"),
      '#[js_export(chunk = "from_node_modules")]\npub fn y() {}\n',
      "utf8"
    );

    const reportWithLogic = {
      ...fx.report,
      chunks: [
        ...fx.report.chunks,
        { name: "logic", kind: "entry", path: logicPath, source_map: null, dts: null },
      ],
    };

    const modeFile = path.join(tmp.dir, "cold-chunk-mode.txt");
    fs.writeFileSync(modeFile, "fail", "utf8");
    const mockBin = path.join(tmp.dir, "fake-cargo-cold-chunks.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const modeFile = ${JSON.stringify(modeFile)};`,
        `const report = ${JSON.stringify(reportWithLogic)};`,
        'if (fs.readFileSync(modeFile, "utf8").trim() === "fail") {',
        '  console.error("error[E0308]: mismatched types");',
        "  process.exit(101);",
        "}",
        "console.log(JSON.stringify(report));",
        "",
      ].join("\n"),
      "utf8"
    );

    process.env.NODE_ENV = "development";
    const devCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });

    assert.ok(devCfg.resolveAlias["virtual:mires"], "entry alias must exist");
    assert.ok(
      devCfg.resolveAlias["virtual:mires/logic"],
      "cold start failure must discover #[js_export(..., chunk = \"logic\")]"
    );
    assert.ok(
      devCfg.resolveAlias["virtual:mires/counter"],
      "cold start failure must discover nested #[component(export, chunk = \"counter\")]"
    );
    assert.equal(devCfg.resolveAlias["virtual:mires/from_target"], undefined);
    assert.equal(devCfg.resolveAlias["virtual:mires/from_node_modules"], undefined);

    // Repair Rust error -> turbopack-loader serves virtual:mires/logic cleanly without restarting!
    fs.writeFileSync(modeFile, "ok", "utf8");
    const ruleLoader = devCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoader = require(
      path.isAbsolute(ruleLoader.loader)
        ? ruleLoader.loader
        : path.resolve(tmp.dir, ruleLoader.loader)
    );
    const logicSentinel = path.resolve(tmp.dir, devCfg.resolveAlias["virtual:mires/logic"]);
    let logicCode = null;
    turboLoader.call(
      {
        resourcePath: logicSentinel,
        getOptions: () => ruleLoader.options,
        addDependency() {},
        addContextDependency() {},
        callback(err, code) {
          assert.equal(err, null);
          logicCode = code;
        },
      },
      fs.readFileSync(logicSentinel, "utf8")
    );
    assert.match(logicCode, /export function formatStatus/);

    // discoverChunks: "off" skips source attribute scanning on cold failure.
    fs.writeFileSync(modeFile, "fail", "utf8");
    fs.rmSync(path.join(tmp.dir, "target", "mires-turbopack"), { recursive: true, force: true });
    const offCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      discoverChunks: "off",
      cargoMiresBin: [process.execPath, mockBin],
    });
    assert.equal(offCfg.resolveAlias["virtual:mires/logic"], undefined);
  } finally {
    if (prevNodeEnv === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = prevNodeEnv;
    tmp.cleanup();
  }
});

test("turbopack-loader.cjs uses emitError fallback in dev to keep Turbopack chunk graph stable across errors and recovers live", () => {
  const tmp = makeTempWorkspace();
  const prevNodeEnv = process.env.NODE_ENV;
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: true });
    const countFile = path.join(tmp.dir, "emit-err-count.txt");
    const labelFile = path.join(tmp.dir, "emit-err-label.txt");
    fs.writeFileSync(countFile, "0", "utf8");
    fs.writeFileSync(labelFile, "Initial", "utf8");

    const mockBin = path.join(tmp.dir, "fake-cargo-emit-err.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const countFile = ${JSON.stringify(countFile)};`,
        `const labelFile = ${JSON.stringify(labelFile)};`,
        `const rsFile = ${JSON.stringify(fx.rsFile)};`,
        `const programPath = ${JSON.stringify(fx.programPath)};`,
        `const report = ${JSON.stringify(fx.report)};`,
        'const prev = Number(fs.readFileSync(countFile, "utf8") || "0");',
        'fs.writeFileSync(countFile, String(prev + 1), "utf8");',
        'const src = fs.readFileSync(rsFile, "utf8");',
        'if (src.includes("BROKEN_1")) {',
        '  console.error("error[E0308]: first type mismatch");',
        "  process.exit(101);",
        "}",
        'if (src.includes("BROKEN_2")) {',
        '  console.error("error[E0277]: second trait mismatch");',
        "  process.exit(101);",
        "}",
        'const label = fs.readFileSync(labelFile, "utf8").trim();',
        'fs.writeFileSync(programPath, `import * as React from "react";\\nexport function Btn() { return React ? ${JSON.stringify(label)} : ""; }\\n//# sourceMappingURL=demo.mjs.map\\n`, "utf8");',
        "console.log(JSON.stringify(report));",
        "",
      ].join("\n"),
      "utf8"
    );

    process.env.NODE_ENV = "development";
    const turboCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });
    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoader = require(
      path.isAbsolute(ruleLoader.loader)
        ? ruleLoader.loader
        : path.resolve(tmp.dir, ruleLoader.loader)
    );
    const entrySentinel = path.resolve(tmp.dir, turboCfg.resolveAlias["virtual:mires"]);
    const sentinelSrc = fs.readFileSync(entrySentinel, "utf8");

    const runWithEmitError = (ctxOverrides = {}) => {
      const emittedErrors = [];
      const deps = [];
      const ctxDeps = [];
      let callbackRes = null;
      let thrown = null;
      try {
        turboLoader.call(
          {
            resourcePath: entrySentinel,
            mode: "development",
            getOptions: () => ruleLoader.options,
            addDependency: (d) => deps.push(d),
            addContextDependency: (d) => ctxDeps.push(d),
            emitError: (e) => emittedErrors.push(e),
            callback: (err, code, map) => {
              if (err) throw err;
              callbackRes = { code, map };
            },
            ...ctxOverrides,
          },
          sentinelSrc
        );
      } catch (err) {
        thrown = err;
      }
      return { res: callbackRes, emittedErrors, thrown, deps, ctxDeps };
    };

    // 1. Initial load succeeds from startup cache.
    const init = runWithEmitError();
    assert.equal(init.thrown, null);
    assert.equal(init.emittedErrors.length, 0);
    assert.ok(init.res.code.startsWith('"use client";\n'));
    assert.match(init.res.code, /"Initial"/);

    // 2. First warm compile error emits error via this.emitError AND returns the previous emitted
    //    module (with "use client" preserved) so Turbopack does not replace it with an importless
    //    MODULE_UNPARSABLE stub and re-split chunks.
    fs.writeFileSync(fx.rsFile, "fn broken() { BROKEN_1 }\n", "utf8");
    const err1 = runWithEmitError();
    assert.equal(err1.thrown, null, "dev warm error should report via emitError instead of throwing");
    assert.equal(err1.emittedErrors.length, 1);
    assert.match(err1.emittedErrors[0].message, /first type mismatch/);
    assert.ok(err1.res.code.startsWith('"use client";\n'), "fallback must preserve use client directive");
    assert.match(err1.res.code, /import \* as React from "react"/);
    assert.match(err1.res.code, /"Initial"/);
    assert.ok(err1.deps.includes(fx.rsFile));
    assert.ok(err1.ctxDeps.includes(fx.srcDir));

    // Cache file marks failed: true while retaining lastGoodReport for consecutive errors.
    const cacheAfterErr1 = JSON.parse(fs.readFileSync(ruleLoader.options.cacheFile, "utf8"));
    assert.equal(cacheAfterErr1.failed, true);
    assert.equal(cacheAfterErr1.report, null);
    assert.equal(cacheAfterErr1.lastGoodReport.program, fx.programPath);

    // 3. Consecutive compile error still keeps lastGoodReport and reports the new error via emitError.
    fs.writeFileSync(fx.rsFile, "fn broken2() { BROKEN_2 }\n", "utf8");
    const err2 = runWithEmitError();
    assert.equal(err2.thrown, null);
    assert.equal(err2.emittedErrors.length, 1);
    assert.match(err2.emittedErrors[0].message, /second trait mismatch/);
    assert.ok(err2.res.code.startsWith('"use client";\n'));

    // 4. Production mode MUST still throw even when emitError and lastGoodReport exist.
    const prodFail = runWithEmitError({ mode: "production" });
    assert.ok(prodFail.thrown, "production mode must throw on Rust compile error");
    assert.match(prodFail.thrown.message, /second trait mismatch/);
    assert.equal(prodFail.emittedErrors.length, 0);

    // 5. Fixing src/lib.rs rebuilds cleanly with zero emittedErrors and returns updated code.
    fs.writeFileSync(labelFile, "Fixed", "utf8");
    fs.writeFileSync(fx.rsFile, "// fixed rust\n", "utf8");
    const fixed = runWithEmitError();
    assert.equal(fixed.thrown, null);
    assert.equal(fixed.emittedErrors.length, 0);
    assert.ok(fixed.res.code.startsWith('"use client";\n'));
    assert.match(fixed.res.code, /"Fixed"/);

    // 6. Cold-start compile error (no lastGoodReport) MUST still throw even with emitError.
    fs.rmSync(ruleLoader.options.cacheFile, { force: true });
    fs.writeFileSync(fx.rsFile, "fn cold_broken() { BROKEN_1 }\n", "utf8");
    const coldFail = runWithEmitError({
      getOptions: () => ({ ...ruleLoader.options, configKey: "cold-no-prior-report" }),
    });
    assert.ok(coldFail.thrown, "cold-start failure with no prior good build must throw");
    assert.match(coldFail.thrown.message, /first type mismatch/);
    assert.equal(coldFail.emittedErrors.length, 0);
  } finally {
    if (prevNodeEnv === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = prevNodeEnv;
    tmp.cleanup();
  }
});

test("turbopack-loader.cjs serializes concurrent worker builds to prevent source-map truncation races and duplicate builds", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    const countFile = path.join(tmp.dir, "concurrent-count.txt");
    fs.writeFileSync(countFile, "0", "utf8");

    // Mock cargo-mires intentionally truncates the source map, sleeps 80ms, then finishes writing it.
    // Without cross-process locking, two concurrent workers overwrite each other's map mid-read.
    const mockBin = path.join(tmp.dir, "fake-cargo-concurrent.mjs");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const countFile = ${JSON.stringify(countFile)};`,
        `const mapPath = ${JSON.stringify(fx.programMapPath)};`,
        `const report = ${JSON.stringify(fx.report)};`,
        'const prev = Number(fs.readFileSync(countFile, "utf8") || "0");',
        'fs.writeFileSync(countFile, String(prev + 1), "utf8");',
        'fs.writeFileSync(mapPath, "{truncated", "utf8");',
        "Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 80);",
        'fs.writeFileSync(mapPath, JSON.stringify({ version: 3, file: "demo.mjs", sources: ["src/lib.rs"], names: ["compute"], mappings: "AAAA" }), "utf8");',
        "console.log(JSON.stringify(report));",
        "",
      ].join("\n"),
      "utf8"
    );

    const turboCfg = getMiresTurbopackConfig({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 1);

    // Edit src/lib.rs to invalidate the cache, then launch 2 separate Node worker processes at once.
    fs.writeFileSync(fx.rsFile, "// concurrent edit\n", "utf8");
    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    const loaderAbs = path.isAbsolute(ruleLoader.loader)
      ? ruleLoader.loader
      : path.resolve(tmp.dir, ruleLoader.loader);
    const entrySentinel = path.resolve(tmp.dir, turboCfg.resolveAlias["virtual:mires"]);

    const workerScript = [
      'const fs = require("node:fs");',
      `const loader = require(${JSON.stringify(loaderAbs)});`,
      `const opts = ${JSON.stringify(ruleLoader.options)};`,
      `const sentinel = ${JSON.stringify(entrySentinel)};`,
      'let result = null;',
      "loader.call({",
      "  resourcePath: sentinel,",
      "  getOptions: () => opts,",
      "  addDependency() {},",
      "  addContextDependency() {},",
      "  callback(err, code, map) {",
      "    if (err) throw err;",
      "    result = { hasCompute: code.includes('export function compute'), mappings: map && map.mappings };",
      "  },",
      "}, fs.readFileSync(sentinel, 'utf8'));",
      "console.log(JSON.stringify(result));",
      "",
    ].join("\n");

    const runWorker = () =>
      new Promise((resolve, reject) => {
        const child = spawn(process.execPath, ["-e", workerScript], {
          cwd: tmp.dir,
          stdio: ["ignore", "pipe", "pipe"],
        });
        let out = "";
        let err = "";
        child.stdout.on("data", (d) => { out += d.toString(); });
        child.stderr.on("data", (d) => { err += d.toString(); });
        child.on("close", (code) => {
          if (code !== 0) reject(new Error(`worker exited ${code}:\n${err}`));
          else resolve(JSON.parse(out.trim()));
        });
      });

    const [w1, w2] = await Promise.all([runWorker(), runWorker()]);
    assert.deepEqual(w1, { hasCompute: true, mappings: "AAAA" });
    assert.deepEqual(w2, { hasCompute: true, mappings: "AAAA" });
    assert.equal(
      Number(fs.readFileSync(countFile, "utf8")),
      2,
      "second concurrent worker must wait on build lock and hit freshly written cache instead of double-building"
    );
  } finally {
    tmp.cleanup();
  }
});

test("monorepo turbopack.root auto-detection and out-of-root dependency guarding prevent Turbopack root crashes", () => {
  const tmp = makeTempWorkspace();
  const prevTurbo = process.env.TURBOPACK;
  const origWarn = console.warn;
  const warnings = [];
  console.warn = (...args) => warnings.push(args.join(" "));
  try {
    process.env.TURBOPACK = "1";
    const webDir = path.join(tmp.dir, "paths", "web");
    const sharedDir = path.join(tmp.dir, "paths", "shared");
    const sharedSrc = path.join(sharedDir, "src");
    const sharedCargo = path.join(sharedDir, "Cargo.toml");
    const sharedRs = path.join(sharedSrc, "lib.rs");
    fs.mkdirSync(sharedSrc, { recursive: true });
    fs.writeFileSync(sharedCargo, '[package]\nname = "shared"\n', "utf8");
    fs.writeFileSync(sharedRs, 'pub fn heading() -> &\'static str { "hi" }\n', "utf8");

    const fx = writeFixtureArtifacts(webDir, { withReactImport: false });
    const reportWithSibling = {
      ...fx.report,
      dep_files: [...fx.report.dep_files, sharedCargo, sharedRs, sharedSrc],
    };

    const mockBin = path.join(tmp.dir, "fake-cargo-mono-root.mjs");
    fs.writeFileSync(
      mockBin,
      `console.log(${JSON.stringify(JSON.stringify(reportWithSibling))});\n`,
      "utf8"
    );

    // 1. In-root app (no external crate or dep_files) does NOT set turbopack.root.
    const inRootMock = path.join(tmp.dir, "fake-cargo-in-root.mjs");
    fs.writeFileSync(
      inRootMock,
      `console.log(${JSON.stringify(JSON.stringify(fx.report))});\n`,
      "utf8"
    );
    const inRootCfg = withMires(
      {},
      {
        crateDir: webDir,
        projectRoot: webDir,
        cargoMiresBin: [process.execPath, inRootMock],
      }
    );
    assert.equal(inRootCfg.turbopack.root, undefined);
    assert.equal(warnings.length, 0);

    // 2. Sibling Cargo path dep (`../shared`) with NO user-configured `turbopack.root`:
    //    `withMires` auto-sets `turbopack.root` to the common parent (`paths/`) and watches `../shared`!
    const autoCfg = withMires(
      {},
      {
        crateDir: webDir,
        projectRoot: webDir,
        cargoMiresBin: [process.execPath, mockBin],
      }
    );
    const expectedCommonParent = fs.realpathSync(path.join(tmp.dir, "paths"));
    assert.equal(autoCfg.turbopack.root, expectedCommonParent);
    assert.equal(warnings.length, 0);

    const autoLoaderRule = autoCfg.turbopack.rules["*.mires-entry.mjs"].loaders[0];
    assert.equal(autoLoaderRule.options.turbopackRoot, expectedCommonParent);
    const turboLoader = require(
      path.isAbsolute(autoLoaderRule.loader)
        ? autoLoaderRule.loader
        : path.resolve(webDir, autoLoaderRule.loader)
    );
    const autoSentinel = path.resolve(webDir, autoCfg.turbopack.resolveAlias["virtual:mires"]);
    const autoDeps = [];
    const autoCtxDeps = [];
    turboLoader.call(
      {
        resourcePath: autoSentinel,
        getOptions: () => autoLoaderRule.options,
        addDependency: (d) => autoDeps.push(d),
        addContextDependency: (d) => autoCtxDeps.push(d),
        callback() {},
      },
      fs.readFileSync(autoSentinel, "utf8")
    );
    assert.ok(autoDeps.includes(sharedCargo), "sibling Cargo.toml must be watched when auto root covers it");
    assert.ok(autoDeps.includes(sharedRs));
    assert.ok(autoCtxDeps.includes(sharedSrc));

    // 3. Explicit narrower user `turbopack.root` (`paths/web`):
    //    `withMires` preserves the user's root, emits a clear one-time warning with the exact
    //    `turbopack: { root: ... }` snippet, AND `turbopack-loader.cjs` skips out-of-root deps so
    //    Turbopack does not fail the route with HTTP 500.
    const narrowCfg = withMires(
      { turbopack: { root: webDir } },
      {
        crateDir: webDir,
        projectRoot: webDir,
        cargoMiresBin: [process.execPath, mockBin],
      }
    );
    assert.equal(narrowCfg.turbopack.root, webDir, "must preserve explicit user turbopack.root");
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /lies outside turbopack\.root/);
    assert.ok(
      warnings[0].includes(JSON.stringify(expectedCommonParent)),
      `warning must include suggested common parent root: ${warnings[0]}`
    );

    const narrowLoaderRule = narrowCfg.turbopack.rules["*.mires-entry.mjs"].loaders[0];
    const narrowSentinel = path.resolve(webDir, narrowCfg.turbopack.resolveAlias["virtual:mires"]);
    const narrowDeps = [];
    const narrowCtxDeps = [];
    turboLoader.call(
      {
        resourcePath: narrowSentinel,
        getOptions: () => narrowLoaderRule.options,
        addDependency: (d) => narrowDeps.push(d),
        addContextDependency: (d) => narrowCtxDeps.push(d),
        callback() {},
      },
      fs.readFileSync(narrowSentinel, "utf8")
    );
    assert.ok(narrowDeps.includes(fx.rsFile), "in-root Rust files must still be watched");
    assert.ok(narrowCtxDeps.includes(fx.srcDir), "in-root src/ dir must still be watched");
    assert.ok(!narrowDeps.includes(sharedCargo), "out-of-root Cargo.toml must not crash Turbopack");
    assert.ok(!narrowDeps.includes(sharedRs), "out-of-root .rs file must not crash Turbopack");
    assert.ok(!narrowCtxDeps.includes(sharedSrc), "out-of-root dir must not crash Turbopack");
    // Loader warning should also fire once (not spam on repeated loads).
    const warnCountAfterFirstLoad = warnings.length;
    turboLoader.call(
      {
        resourcePath: narrowSentinel,
        getOptions: () => narrowLoaderRule.options,
        addDependency() {},
        addContextDependency() {},
        callback() {},
      },
      fs.readFileSync(narrowSentinel, "utf8")
    );
    assert.equal(warnings.length, warnCountAfterFirstLoad, "out-of-root warning must be deduplicated");
  } finally {
    console.warn = origWarn;
    if (prevTurbo === undefined) delete process.env.TURBOPACK;
    else process.env.TURBOPACK = prevTurbo;
    tmp.cleanup();
  }
});

test("monorepo auto turbopack.root preserves hoisted node_modules/next and workspace roots, respects user root, and guards unsafe ancestors", () => {
  const tmp = makeTempWorkspace();
  const prevTurbo = process.env.TURBOPACK;
  const origWarn = console.warn;
  const warnings = [];
  console.warn = (...args) => warnings.push(args.join(" "));

  function createMonorepoLayout(repoDir, opts = {}) {
    const webDir = path.join(repoDir, "packages", "web");
    const coreRsDir = path.join(repoDir, "packages", "core-rs");
    fs.mkdirSync(webDir, { recursive: true });
    const fx = writeFixtureArtifacts(coreRsDir, { withReactImport: false });
    const report = opts.canonicalReportPaths
      ? {
          ...fx.report,
          program: fs.realpathSync(fx.report.program),
          source_map: fs.realpathSync(fx.report.source_map),
          dts: fs.realpathSync(fx.report.dts),
          out_dir: fs.realpathSync(fx.report.out_dir),
          chunks: fx.report.chunks.map((c) => ({
            ...c,
            path: fs.realpathSync(c.path),
            source_map: c.source_map ? fs.realpathSync(c.source_map) : null,
            dts: c.dts ? fs.realpathSync(c.dts) : null,
          })),
          dep_files: fx.report.dep_files.map((d) => fs.realpathSync(d)),
        }
      : fx.report;
    const mockBin = path.join(repoDir, "fake-cargo-mires.mjs");
    fs.writeFileSync(mockBin, `console.log(${JSON.stringify(JSON.stringify(report))});\n`, "utf8");
    return { repoDir, webDir, coreRsDir, fx, report, mockBin };
  }

  function invokeTurboLoader(webDir, cfg) {
    const rule = cfg.turbopack.rules["*.mires-entry.mjs"].loaders[0];
    const loader = require(
      path.isAbsolute(rule.loader) ? rule.loader : path.resolve(webDir, rule.loader)
    );
    const sentinel = path.resolve(webDir, cfg.turbopack.resolveAlias["virtual:mires"]);
    const deps = [];
    const ctxDeps = [];
    let code = null;
    loader.call(
      {
        resourcePath: sentinel,
        getOptions: () => rule.options,
        addDependency: (d) => deps.push(d),
        addContextDependency: (d) => ctxDeps.push(d),
        callback(err, out) {
          assert.equal(err, null);
          code = out;
        },
      },
      fs.readFileSync(sentinel, "utf8")
    );
    return { rule, deps, ctxDeps, code };
  }

  try {
    process.env.TURBOPACK = "1";

    // 1. npm-workspace monorepo (`repo/packages/web` + `repo/packages/core-rs` + hoisted `repo/node_modules/next`):
    //    `turbopack.root` must widen to `repo` (NOT `repo/packages`), so Next can resolve itself and
    //    Turbopack watches `core-rs`.
    {
      const repo = createMonorepoLayout(path.join(tmp.dir, "npm-workspace"));
      fs.writeFileSync(
        path.join(repo.repoDir, "package.json"),
        JSON.stringify({ name: "mono", private: true, workspaces: ["packages/*"] }),
        "utf8"
      );
      fs.mkdirSync(path.join(repo.repoDir, "node_modules", "next"), { recursive: true });

      const expectedRepoRoot = fs.realpathSync(repo.repoDir);
      const cfg = withMires(
        {},
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(cfg.turbopack.root, expectedRepoRoot);
      assert.equal(warnings.length, 0);

      const loaded = invokeTurboLoader(repo.webDir, cfg);
      assert.equal(loaded.rule.options.turbopackRoot, expectedRepoRoot);
      assert.ok(loaded.deps.includes(repo.fx.cargoToml));
      assert.ok(loaded.deps.includes(repo.fx.rsFile));
      assert.ok(loaded.ctxDeps.includes(repo.fx.srcDir));

      const directCfg = getMiresTurbopackConfig({
        projectRoot: repo.webDir,
        crateDir: "../core-rs",
        cargoMiresBin: [process.execPath, repo.mockBin],
      });
      assert.equal(directCfg.root, expectedRepoRoot);
    }

    // 2. Hoisted `repo/node_modules/next` without a workspaces manifest still widens to `repo`.
    {
      const repo = createMonorepoLayout(path.join(tmp.dir, "hoisted-next-only"));
      fs.mkdirSync(path.join(repo.repoDir, "node_modules", "next"), { recursive: true });

      const cfg = withMires(
        {},
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(cfg.turbopack.root, fs.realpathSync(repo.repoDir));
      assert.equal(warnings.length, 0);
    }

    // 3. Local `packages/web/node_modules/next` (non-workspace) stays at minimal `repo/packages`.
    {
      const repo = createMonorepoLayout(path.join(tmp.dir, "local-next"));
      fs.mkdirSync(path.join(repo.webDir, "node_modules", "next"), { recursive: true });

      const cfg = withMires(
        {},
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(cfg.turbopack.root, fs.realpathSync(path.join(repo.repoDir, "packages")));
      assert.equal(warnings.length, 0);
    }

    // 4. Local symlinked `packages/web/node_modules/next` pointing to an external global store
    //    must use the logical ancestor path and NOT widen `autoRoot` out to the external store.
    {
      const externalStoreNext = path.join(tmp.dir, "global-pnpm-store", "next");
      fs.mkdirSync(externalStoreNext, { recursive: true });
      const repo = createMonorepoLayout(path.join(tmp.dir, "symlinked-store-next"));
      fs.mkdirSync(path.join(repo.webDir, "node_modules"), { recursive: true });
      fs.symlinkSync(
        externalStoreNext,
        path.join(repo.webDir, "node_modules", "next"),
        process.platform === "win32" ? "junction" : "dir"
      );

      const cfg = withMires(
        {},
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(cfg.turbopack.root, fs.realpathSync(path.join(repo.repoDir, "packages")));
      assert.equal(warnings.length, 0);
    }

    // 5. Workspace roots with `pnpm-workspace.yaml` / `package.json` `"workspaces"` + hoisted `node_modules`
    //    widen to the workspace root (both before `next` is installed and with pnpm symlinks).
    {
      // 5a. pnpm-workspace.yaml + repo/node_modules (no next installed yet)
      const pnpmNoNext = createMonorepoLayout(path.join(tmp.dir, "pnpm-workspace-no-next"));
      fs.writeFileSync(
        path.join(pnpmNoNext.repoDir, "pnpm-workspace.yaml"),
        "packages:\n  - 'packages/*'\n",
        "utf8"
      );
      fs.mkdirSync(path.join(pnpmNoNext.repoDir, "node_modules"), { recursive: true });

      const cfgA = withMires(
        {},
        {
          projectRoot: pnpmNoNext.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, pnpmNoNext.mockBin],
        }
      );
      assert.equal(cfgA.turbopack.root, fs.realpathSync(pnpmNoNext.repoDir));

      // 5b. pnpm-workspace.yaml + repo/node_modules/.pnpm/next + symlinked packages/web/node_modules/next
      const pnpmSymlink = createMonorepoLayout(path.join(tmp.dir, "pnpm-workspace-symlink"));
      fs.writeFileSync(
        path.join(pnpmSymlink.repoDir, "pnpm-workspace.yaml"),
        "packages:\n  - 'packages/*'\n",
        "utf8"
      );
      const pnpmStoreNext = path.join(pnpmSymlink.repoDir, "node_modules", ".pnpm", "next");
      fs.mkdirSync(pnpmStoreNext, { recursive: true });
      fs.mkdirSync(path.join(pnpmSymlink.webDir, "node_modules"), { recursive: true });
      fs.symlinkSync(
        pnpmStoreNext,
        path.join(pnpmSymlink.webDir, "node_modules", "next"),
        process.platform === "win32" ? "junction" : "dir"
      );

      const cfgB = withMires(
        {},
        {
          projectRoot: pnpmSymlink.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, pnpmSymlink.mockBin],
        }
      );
      assert.equal(cfgB.turbopack.root, fs.realpathSync(pnpmSymlink.repoDir));

      // 5c. package.json `"workspaces"` (array and Yarn object forms) + hoisted `node_modules` (without `next`)
      const npmWsNoNext = createMonorepoLayout(path.join(tmp.dir, "npm-ws-no-next"));
      fs.writeFileSync(
        path.join(npmWsNoNext.repoDir, "package.json"),
        JSON.stringify({ private: true, workspaces: ["packages/*"] }),
        "utf8"
      );
      fs.mkdirSync(path.join(npmWsNoNext.repoDir, "node_modules"), { recursive: true });
      const cfgC = withMires(
        {},
        {
          projectRoot: npmWsNoNext.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, npmWsNoNext.mockBin],
        }
      );
      assert.equal(cfgC.turbopack.root, fs.realpathSync(npmWsNoNext.repoDir));

      const yarnWsObj = createMonorepoLayout(path.join(tmp.dir, "yarn-ws-object"));
      fs.writeFileSync(
        path.join(yarnWsObj.repoDir, "package.json"),
        JSON.stringify({ private: true, workspaces: { packages: ["packages/*"] } }),
        "utf8"
      );
      fs.mkdirSync(path.join(yarnWsObj.repoDir, "node_modules"), { recursive: true });
      const cfgD = withMires(
        {},
        {
          projectRoot: yarnWsObj.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, yarnWsObj.mockBin],
        }
      );
      assert.equal(cfgD.turbopack.root, fs.realpathSync(yarnWsObj.repoDir));
      assert.equal(warnings.length, 0);
    }

    // 6. Explicit user `turbopack.root` (and `outputFileTracingRoot`) are preserved verbatim,
    //    and out-of-root warnings suggest the full monorepo root covering hoisted `node_modules/next`.
    {
      const repo = createMonorepoLayout(path.join(tmp.dir, "explicit-root"));
      fs.mkdirSync(path.join(repo.repoDir, "node_modules", "next"), { recursive: true });
      const expectedRepoRoot = fs.realpathSync(repo.repoDir);

      // 6a. Explicit root covering everything -> preserved verbatim with zero warnings.
      const wideCfg = withMires(
        { turbopack: { root: repo.repoDir } },
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(wideCfg.turbopack.root, repo.repoDir);
      assert.equal(warnings.length, 0);

      // 6b. Explicit narrower root -> preserved verbatim, warning suggests full `repo` (not `packages/`).
      const narrowCfg = withMires(
        { turbopack: { root: repo.webDir } },
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(narrowCfg.turbopack.root, repo.webDir);
      assert.equal(warnings.length, 1);
      assert.ok(
        warnings[0].includes(JSON.stringify(expectedRepoRoot)),
        `expected warning to suggest workspace root ${expectedRepoRoot}, got: ${warnings[0]}`
      );

      const loaded = invokeTurboLoader(repo.webDir, narrowCfg);
      assert.ok(!loaded.deps.includes(repo.fx.cargoToml));
      assert.ok(!loaded.deps.includes(repo.fx.rsFile));
      assert.equal(warnings.length, 2);
      assert.ok(
        warnings[1].includes(JSON.stringify(expectedRepoRoot)),
        `expected loader warning to suggest workspace root ${expectedRepoRoot}, got: ${warnings[1]}`
      );

      // 6c. Explicit `outputFileTracingRoot` only -> preserved without adding `turbopack.root`.
      const traceCfg = withMires(
        { outputFileTracingRoot: repo.webDir },
        {
          projectRoot: repo.webDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, repo.mockBin],
        }
      );
      assert.equal(traceCfg.turbopack.root, undefined);
      assert.equal(traceCfg.outputFileTracingRoot, repo.webDir);
    }

    // 7. Unsafe hoisted `node_modules/next` at `$HOME` or `os.tmpdir()` must NOT set a broken
    //    narrower `autoRoot` (`packages/`) and must NOT set an unsafe `$HOME`/`tmpdir` root.
    {
      const prevEnv = {
        HOME: process.env.HOME,
        USERPROFILE: process.env.USERPROFILE,
        TMPDIR: process.env.TMPDIR,
        TEMP: process.env.TEMP,
        TMP: process.env.TMP,
      };
      const restoreEnv = () => {
        for (const [k, v] of Object.entries(prevEnv)) {
          if (v === undefined) delete process.env[k];
          else process.env[k] = v;
        }
      };

      // 7a. Hoisted `node_modules/next` directly in `$HOME`.
      try {
        const fakeHome = path.join(tmp.dir, "fake-home");
        fs.mkdirSync(path.join(fakeHome, "node_modules", "next"), { recursive: true });
        const repo = createMonorepoLayout(path.join(fakeHome, "repo"));
        process.env.HOME = fakeHome;
        process.env.USERPROFILE = fakeHome;

        const warnBefore = warnings.length;
        const cfg = withMires(
          {},
          {
            projectRoot: repo.webDir,
            crateDir: "../core-rs",
            cargoMiresBin: [process.execPath, repo.mockBin],
          }
        );
        assert.equal(
          cfg.turbopack.root,
          undefined,
          "must not set unsafe $HOME or broken narrower packages/ autoRoot"
        );
        assert.equal(warnings.length, warnBefore + 1);
        assert.ok(
          !warnings[warnings.length - 1].includes(JSON.stringify(fs.realpathSync(fakeHome))),
          `warning must not recommend unsafe $HOME root: ${warnings[warnings.length - 1]}`
        );

        const loaded = invokeTurboLoader(repo.webDir, cfg);
        assert.equal(loaded.rule.options.turbopackRoot, repo.webDir);
        assert.ok(!loaded.deps.includes(repo.fx.rsFile), "out-of-root deps must be skipped");
      } finally {
        restoreEnv();
      }

      // 7b. Hoisted `node_modules/next` directly in `os.tmpdir()`.
      try {
        const fakeTmp = path.join(tmp.dir, "fake-tmpdir");
        fs.mkdirSync(path.join(fakeTmp, "node_modules", "next"), { recursive: true });
        const repo = createMonorepoLayout(path.join(fakeTmp, "repo"));
        process.env.TMPDIR = fakeTmp;
        process.env.TEMP = fakeTmp;
        process.env.TMP = fakeTmp;

        const warnBefore = warnings.length;
        const cfg = withMires(
          {},
          {
            projectRoot: repo.webDir,
            crateDir: "../core-rs",
            cargoMiresBin: [process.execPath, repo.mockBin],
          }
        );
        assert.equal(
          cfg.turbopack.root,
          undefined,
          "must not set unsafe tmpdir or broken narrower packages/ autoRoot"
        );
        assert.equal(warnings.length, warnBefore + 1);
        assert.ok(
          !warnings[warnings.length - 1].includes(JSON.stringify(fs.realpathSync(fakeTmp))),
          `warning must not recommend unsafe tmpdir root: ${warnings[warnings.length - 1]}`
        );

        const loaded = invokeTurboLoader(repo.webDir, cfg);
        assert.equal(loaded.rule.options.turbopackRoot, repo.webDir);
        assert.ok(!loaded.deps.includes(repo.fx.rsFile));
      } finally {
        restoreEnv();
      }
    }

    // 8. Symlinked projectRoot vs canonicalized `cargo-mires` report paths (e.g. macOS `/var` vs `/private/var`):
    //    auto `turbopack.root`, relative aliases, and loader rewrites all stay canonical and clean.
    {
      const realRepo = createMonorepoLayout(path.join(tmp.dir, "real-symlink-mono"), {
        canonicalReportPaths: true,
      });
      fs.mkdirSync(path.join(realRepo.repoDir, "node_modules", "next"), { recursive: true });
      const linkRepoDir = path.join(tmp.dir, "link-symlink-mono");
      fs.symlinkSync(
        realRepo.repoDir,
        linkRepoDir,
        process.platform === "win32" ? "junction" : "dir"
      );
      const linkWebDir = path.join(linkRepoDir, "packages", "web");

      const cfg = withMires(
        {},
        {
          projectRoot: linkWebDir,
          crateDir: "../core-rs",
          cargoMiresBin: [process.execPath, realRepo.mockBin],
        }
      );
      assert.equal(cfg.turbopack.root, fs.realpathSync(realRepo.repoDir));
      assert.ok(
        cfg.turbopack.resolveAlias["virtual:mires"].startsWith("./target/mires-turbopack/"),
        `expected clean relative alias, got: ${cfg.turbopack.resolveAlias["virtual:mires"]}`
      );
      const loaded = invokeTurboLoader(linkWebDir, cfg);
      assert.ok(
        loaded.code.includes('from "../../../core-rs/target/mires/helper.js"'),
        `expected clean relative sibling import across symlinked projectRoot, got:\n${loaded.code}`
      );

      // In-root crate where `projectRoot` is accessed via symlink while `report.program` is canonical.
      const realApp = path.join(tmp.dir, "real-in-root-app");
      const realFx = writeFixtureArtifacts(realApp, { withReactImport: false });
      const canonicalReport = {
        ...realFx.report,
        program: fs.realpathSync(realFx.report.program),
        source_map: fs.realpathSync(realFx.report.source_map),
        dts: fs.realpathSync(realFx.report.dts),
        out_dir: fs.realpathSync(realFx.report.out_dir),
        chunks: realFx.report.chunks.map((c) => ({
          ...c,
          path: fs.realpathSync(c.path),
          source_map: c.source_map ? fs.realpathSync(c.source_map) : null,
          dts: c.dts ? fs.realpathSync(c.dts) : null,
        })),
        dep_files: realFx.report.dep_files.map((d) => fs.realpathSync(d)),
      };
      const inRootMockBin = path.join(realApp, "fake-cargo-canonical.mjs");
      fs.writeFileSync(
        inRootMockBin,
        `console.log(${JSON.stringify(JSON.stringify(canonicalReport))});\n`,
        "utf8"
      );
      const linkApp = path.join(tmp.dir, "link-in-root-app");
      fs.symlinkSync(realApp, linkApp, process.platform === "win32" ? "junction" : "dir");

      const inRootCfg = getMiresTurbopackConfig({
        projectRoot: linkApp,
        crateDir: linkApp,
        cargoMiresBin: [process.execPath, inRootMockBin],
      });
      assert.equal(inRootCfg.root, undefined);
      assert.equal(
        inRootCfg.resolveAlias["virtual:mires"],
        "./target/mires/entry.mires-entry.mjs"
      );
      assert.equal(
        inRootCfg.resolveAlias["virtual:mires/counter"],
        "./target/mires/chunk-counter.mires-entry.mjs"
      );

      const inRootAliases = getMiresTurbopackAliases({
        projectRoot: linkApp,
        crateDir: linkApp,
        execBuildSync: () => canonicalReport,
      });
      assert.deepEqual(inRootAliases, {
        "virtual:mires": "./target/mires/demo.mjs",
        "virtual:mires/counter": "./target/mires/counter.mjs",
      });
    }
  } finally {
    console.warn = origWarn;
    if (prevTurbo === undefined) delete process.env.TURBOPACK;
    else process.env.TURBOPACK = prevTurbo;
    tmp.cleanup();
  }
});

test("miresEsbuildPlugin defaults projectRoot to process.cwd() for nested crates so src/mires-env.d.ts stays in sync across signature edits", async () => {
  const tmp = makeTempWorkspace("esbuild-nested-dts-");
  const prevCwd = process.cwd();
  try {
    const appDir = path.join(tmp.dir, "esbuild shop");
    const appSrcDir = path.join(appDir, "src");
    const rustDir = path.join(appDir, "rust");
    fs.mkdirSync(appSrcDir, { recursive: true });
    fs.mkdirSync(rustDir, { recursive: true });

    const fx = writeFixtureArtifacts(rustDir, { withReactImport: false });
    fs.writeFileSync(fx.programDtsPath, "export declare function total(x: number, y: number): number;\n", "utf8");
    fs.writeFileSync(
      fx.programPath,
      "export function total(x, y) { return x + y; }\n//# sourceMappingURL=demo.mjs.map\n",
      "utf8"
    );

    // Seed the JS package's `src/mires-env.d.ts` just like `cargo mires add` / `cargo mires types` does.
    const jsShimPath = path.join(appSrcDir, "mires-env.d.ts");
    const rustShimPath = path.join(rustDir, "src", "mires-env.d.ts");
    fs.writeFileSync(
      jsShimPath,
      [
        "// Auto-generated by cargo mires types. Do not edit manually.",
        "",
        'declare module "virtual:mires" {',
        "  export function total(x: number, y: number): number;",
        "}",
        "",
      ].join("\n"),
      "utf8"
    );

    process.chdir(appDir);

    let onStartCb = null;
    let onLoadCb = null;
    const plugin = miresEsbuildPlugin({
      crateDir: "./rust",
      execBuild: async () => fx.report,
    });
    plugin.setup({
      // Omit `absWorkingDir` just like `esbuild.build({ entryPoints, plugins })`.
      initialOptions: {},
      onStart(cb) {
        onStartCb = cb;
      },
      onResolve() {},
      onLoad(_opts, cb) {
        onLoadCb = cb;
      },
    });

    await onStartCb();
    assert.ok(fs.existsSync(jsShimPath), "expected JS package src/mires-env.d.ts");
    assert.ok(
      !fs.existsSync(rustShimPath),
      "nested Rust crate must not receive a duplicate rust/src/mires-env.d.ts"
    );
    assert.match(fs.readFileSync(jsShimPath, "utf8"), /export function total\(x: number, y: number\): number;/);

    const loaded = await onLoadCb({ path: fx.programPath });
    assert.equal(loaded.resolveDir, path.dirname(fx.programPath));

    // Simulate editing the Rust function signature from `total(x, y)` to `total(x, y, z)` and rebuilding.
    fs.writeFileSync(fx.rsFile, "pub fn total(x: i32, y: i32, z: i32) -> i32 { x + y + z }\n", "utf8");
    fs.writeFileSync(
      fx.programDtsPath,
      "export declare function total(x: number, y: number, z: number): number;\n",
      "utf8"
    );
    fs.writeFileSync(
      fx.programPath,
      "export function total(x, y, z) { return x + y + z; }\n//# sourceMappingURL=demo.mjs.map\n",
      "utf8"
    );

    await onStartCb();
    const updatedShim = fs.readFileSync(jsShimPath, "utf8");
    assert.match(
      updatedShim,
      /export function total\(x: number, y: number, z: number\): number;/,
      `expected JS package src/mires-env.d.ts to update with 3-arg signature, got:\n${updatedShim}`
    );
    assert.ok(
      !fs.existsSync(rustShimPath),
      "rebuilding must not create a stale rust/src/mires-env.d.ts inside the nested crate"
    );

    // Verify strict TypeScript accepts the updated 3-arg call via the JS package shim.
    const tscBin = path.join(repoRoot, "node_modules", ".bin", "tsc");
    if (fs.existsSync(tscBin)) {
      fs.writeFileSync(
        path.join(appDir, "tsconfig.json"),
        JSON.stringify(
          {
            compilerOptions: {
              target: "ES2022",
              module: "ESNext",
              moduleResolution: "Bundler",
              strict: true,
              noEmit: true,
              skipLibCheck: false,
            },
            include: ["src"],
          },
          null,
          2
        ),
        "utf8"
      );
      fs.writeFileSync(
        path.join(appSrcDir, "index.ts"),
        ['import { total } from "virtual:mires";', "export const answer: number = total(10, 20, 12);", ""].join("\n"),
        "utf8"
      );
      const tscRes = spawnSync(tscBin, ["--noEmit", "-p", path.join(appDir, "tsconfig.json")], {
        encoding: "utf8",
      });
      assert.equal(
        tscRes.status,
        0,
        `tsc failed on updated nested esbuild mires-env.d.ts:\n${tscRes.stdout}\n${tscRes.stderr}`
      );
    }

    // Explicit `absWorkingDir` still takes precedence over `process.cwd()` when `projectRoot` is omitted.
    const otherRoot = path.join(tmp.dir, "other-abs-working-dir");
    const otherSrc = path.join(otherRoot, "src");
    fs.mkdirSync(otherSrc, { recursive: true });
    let absStartCb = null;
    const absPlugin = miresEsbuildPlugin({
      crateDir: "./rust",
      execBuild: async () => fx.report,
    });
    absPlugin.setup({
      initialOptions: { absWorkingDir: otherRoot },
      onStart(cb) {
        absStartCb = cb;
      },
      onResolve() {},
      onLoad() {},
    });
    await absStartCb();
    assert.ok(fs.existsSync(path.join(otherSrc, "mires-env.d.ts")));
  } finally {
    process.chdir(prevCwd);
    tmp.cleanup();
  }
});

test("indexEmittedFiles excludes shared chunks and shared/runtime manifest artifacts from React Fast Refresh", () => {
  const tmp = makeTempWorkspace("index-emitted-shared-");
  try {
    const outDir = path.join(tmp.dir, "target", "mires");
    fs.mkdirSync(outDir, { recursive: true });
    const entryPath = path.join(outDir, "app.mjs");
    const ssrPath = path.join(outDir, "ssr.mjs");
    const sharedPath = path.join(outDir, "shared.mjs");
    const sharedRuntimePath = path.join(outDir, "shared.runtime.mjs");
    const extraSharedPath = path.join(outDir, "extra_shared.mjs");
    const extraEntryPath = path.join(outDir, "extra_entry.mjs");

    const { emitted } = indexEmittedFiles({
      program: entryPath,
      source_map: null,
      out_dir: outDir,
      runtime_file: null,
      chunks: [
        { name: "ssr", kind: "entry", path: ssrPath, source_map: null },
        { name: "shared", kind: "shared", path: sharedPath, source_map: null },
        { name: "shared.runtime", kind: "shared", path: sharedRuntimePath, source_map: null },
      ],
      manifest: {
        entries: {
          shared: { kind: "shared", program: "shared.mjs" },
          "shared.runtime": { kind: "shared", program: "shared.runtime.mjs" },
          ssr: { kind: "entry", program: "ssr.mjs" },
          extra: { kind: "entry", program: "extra_entry.mjs" },
        },
        artifacts: {
          "app.mjs": { kind: "program", source_map: null },
          "ssr.mjs": { kind: "program", source_map: null },
          "shared.mjs": { kind: "program", source_map: null },
          "shared.runtime.mjs": { kind: "program", source_map: null },
          "extra_shared.mjs": { kind: "program", source_map: null },
          "extra_entry.mjs": { kind: "program", source_map: null },
        },
      },
    });

    assert.equal(emitted.get(entryPath).refreshEligible, true);
    assert.equal(emitted.get(entryPath).kind, "entry");
    assert.equal(emitted.get(ssrPath).refreshEligible, true);
    assert.equal(emitted.get(ssrPath).kind, "chunk");
    assert.equal(emitted.get(sharedPath).refreshEligible, false);
    assert.equal(emitted.get(sharedPath).kind, "shared");
    assert.equal(emitted.get(sharedRuntimePath).refreshEligible, false);
    assert.equal(emitted.get(sharedRuntimePath).kind, "runtime");
    assert.equal(emitted.get(extraSharedPath).refreshEligible, false);
    assert.equal(emitted.get(extraEntryPath).refreshEligible, true);
  } finally {
    tmp.cleanup();
  }
});

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createMockViteServer(fx) {
  const watcher = new EventEmitter();
  watcher.add = () => {};
  const httpServer = new EventEmitter();
  const modules = new Map([
    [fx.programPath, { id: fx.programPath, file: fx.programPath }],
    [fx.counterPath, { id: fx.counterPath, file: fx.counterPath }],
    ["virtual:mires", { id: "virtual:mires" }],
  ]);
  const invalidatedIds = [];
  const wsPayloads = [];
  const loggedErrors = [];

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
        error(msg) {
          loggedErrors.push(msg);
        },
        warn() {},
      },
    },
  };

  return { server, watcher, httpServer, invalidatedIds, wsPayloads, loggedErrors };
}

test("vite plugin ignores in-flight rebuild completion (success and error) after dev server closes", async () => {
  const tmp = makeTempWorkspace("vite-shutdown-race-");
  const unhandled = [];
  const onUnhandled = (reason) => {
    unhandled.push(reason);
  };
  process.on("unhandledRejection", onUnhandled);
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const libRs = path.join(tmp.dir, "src", "lib.rs");

    // 1. Success completion path after httpServer closes mid-rebuild.
    {
      let buildCalls = 0;
      const rebuildStarted = createDeferred();
      const rebuildResult = createDeferred();

      const plugin = miresVitePlugin({
        crateDir: tmp.dir,
        debounceMs: 0,
        execBuild: async () => {
          buildCalls += 1;
          if (buildCalls === 1) {
            return fx.report;
          }
          rebuildStarted.resolve();
          return rebuildResult.promise;
        },
      });

      const mock = createMockViteServer(fx);
      plugin.configResolved({ command: "serve", root: tmp.dir });
      plugin.configureServer(mock.server);
      await plugin.buildStart.call({});
      assert.equal(buildCalls, 1);

      // Trigger a rebuild and wait deterministically until executeBuild() is in flight.
      mock.watcher.emit("change", libRs);
      await rebuildStarted.promise;

      // Queue a pending rebuild before close to also verify the retry loop stops on shutdown.
      mock.watcher.emit("change", libRs);
      await new Promise((r) => setTimeout(r, 10));

      // Close the Vite server while the rebuild is still awaiting executeBuild().
      mock.httpServer.emit("close");

      // Complete the in-flight rebuild with success; must not crash or touch closed server.
      rebuildResult.resolve(fx.report);
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      assert.equal(buildCalls, 2);
      assert.deepEqual(unhandled, []);
      assert.deepEqual(mock.invalidatedIds, []);
      assert.deepEqual(mock.wsPayloads, []);
      assert.deepEqual(mock.loggedErrors, []);
    }

    // 2. Error completion path after httpServer closes mid-rebuild.
    {
      let buildCalls = 0;
      const rebuildStarted = createDeferred();
      const rebuildResult = createDeferred();

      const plugin = miresVitePlugin({
        crateDir: tmp.dir,
        debounceMs: 0,
        execBuild: async () => {
          buildCalls += 1;
          if (buildCalls === 1) {
            return fx.report;
          }
          rebuildStarted.resolve();
          return rebuildResult.promise;
        },
      });

      const mock = createMockViteServer(fx);
      plugin.configResolved({ command: "serve", root: tmp.dir });
      plugin.configureServer(mock.server);
      await plugin.buildStart.call({});
      assert.equal(buildCalls, 1);

      mock.watcher.emit("change", libRs);
      await rebuildStarted.promise;

      // Close the Vite server while the rebuild is in flight, then reject the build.
      mock.httpServer.emit("close");
      rebuildResult.reject(new Error("error: aborted build during shutdown at src/lib.rs:1:1"));
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      assert.equal(buildCalls, 2);
      assert.deepEqual(unhandled, []);
      assert.deepEqual(mock.invalidatedIds, []);
      assert.deepEqual(mock.wsPayloads, []);
      assert.deepEqual(mock.loggedErrors, []);
    }

    // 3. Initial buildStart error path when dev server closes mid-buildStart.
    {
      const startStarted = createDeferred();
      const startResult = createDeferred();

      const plugin = miresVitePlugin({
        crateDir: tmp.dir,
        debounceMs: 0,
        execBuild: async () => {
          startStarted.resolve();
          return startResult.promise;
        },
      });

      const mock = createMockViteServer(fx);
      plugin.configResolved({ command: "serve", root: tmp.dir });
      plugin.configureServer(mock.server);
      const startPromise = plugin.buildStart.call({});
      await startStarted.promise;

      mock.httpServer.emit("close");
      startResult.reject(new Error("error: initial build aborted on shutdown"));
      await startPromise;

      assert.deepEqual(unhandled, []);
      assert.deepEqual(mock.wsPayloads, []);
      assert.deepEqual(mock.loggedErrors, []);
    }

    // 4. Server replacement mid-rebuild must not send stale notifications to either server.
    {
      let buildCalls = 0;
      const rebuildStarted = createDeferred();
      const rebuildResult = createDeferred();

      const plugin = miresVitePlugin({
        crateDir: tmp.dir,
        debounceMs: 0,
        execBuild: async () => {
          buildCalls += 1;
          if (buildCalls === 1) {
            return fx.report;
          }
          rebuildStarted.resolve();
          return rebuildResult.promise;
        },
      });

      const mock1 = createMockViteServer(fx);
      const mock2 = createMockViteServer(fx);
      plugin.configResolved({ command: "serve", root: tmp.dir });
      plugin.configureServer(mock1.server);
      await plugin.buildStart.call({});

      mock1.watcher.emit("change", libRs);
      await rebuildStarted.promise;

      // Replace devServer before build 2 finishes, then emit stale close on mock1.
      plugin.configureServer(mock2.server);
      mock1.httpServer.emit("close");
      rebuildResult.resolve(fx.report);
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      assert.deepEqual(unhandled, []);
      assert.deepEqual(mock1.invalidatedIds, []);
      assert.deepEqual(mock1.wsPayloads, []);
      assert.deepEqual(mock2.invalidatedIds, []);
      assert.deepEqual(mock2.wsPayloads, []);
      mock2.httpServer.emit("close");
    }
  } finally {
    process.off("unhandledRejection", onUnhandled);
    tmp.cleanup();
  }
});

test("withMires skips Next.js dev fallback compiler while keeping real client, server, edge, and prod compilers working across errors and recovery", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    let shouldFail = false;
    let buildCount = 0;
    const userWebpackCalls = [];

    const nextConfig = withMires(
      {
        webpack(config, context) {
          userWebpackCalls.push({
            cacheName: config.cache?.name ?? null,
            filename: config.output?.filename ?? null,
            dev: context.dev,
            isServer: context.isServer,
          });
          config.userHookRan = true;
          return config;
        },
      },
      {
        crateDir: tmp.dir,
        daemon: false,
        execBuild: async () => {
          buildCount += 1;
          if (shouldFail) {
            throw new Error(
              formatCargoBuildError(
                "`cargo-mires build`",
                "exit code 1",
                [
                  "   Compiling demo v0.1.0 (/tmp/demo)",
                  "error[E0308]: mismatched types",
                  " --> src/lib.rs:8:34",
                  "  |",
                  "8 |     let _bad: i32 = false;",
                ].join("\n")
              )
            );
          }
          return fx.report;
        },
      }
    );

    const hasMiresPlugin = (cfg) =>
      Array.isArray(cfg.plugins) && cfg.plugins.some((p) => p instanceof MiresWebpackPlugin);

    // 1. All Next 14/15/16 dev fallback client compiler variants must be bypassed (while still
    //    invoking the user's own `webpack` hook!).
    const fallbackConfigs = [
      {
        name: "client",
        mode: "development",
        cache: { type: "filesystem", name: "client-development-fallback" },
        output: { path: path.join(tmp.dir, ".next"), filename: "static/chunks/[name].js" },
        plugins: [],
      },
      {
        name: "client",
        mode: "development",
        cache: false,
        output: {
          path: path.join(tmp.dir, ".next"),
          filename: "static/chunks/fallback/[name].js",
        },
        plugins: [],
      },
      {
        name: "client",
        mode: "development",
        cache: false,
        output: {
          path: path.join(tmp.dir, ".next"),
          filename: "static\\chunks\\fallback\\[name].js",
        },
        plugins: [],
      },
      {
        name: "client",
        mode: "development",
        cache: false,
        output: {
          path: path.join(tmp.dir, ".next"),
          filename: "[name].js",
          chunkFilename: "static/chunks/fallback/[name].js",
        },
        plugins: [],
      },
      {
        name: "client",
        mode: "development",
        cache: false,
        output: { path: path.join(tmp.dir, ".next", "fallback"), filename: "[name].js" },
        plugins: [],
      },
      {
        name: "client-fallback",
        mode: "development",
        cache: false,
        output: { path: path.join(tmp.dir, ".next"), filename: "[name].js" },
        plugins: [],
      },
      {
        name: "client",
        mode: "development",
        cache: false,
        output: { path: path.join(tmp.dir, ".next"), filename: "[name].js" },
        plugins: [{ isDevFallback: true }],
      },
    ];

    for (const cfg of fallbackConfigs) {
      const out = nextConfig.webpack(cfg, { dev: true, isServer: false, dir: tmp.dir });
      assert.equal(out.userHookRan, true, "user webpack hook must still run on fallback compiler");
      assert.equal(
        hasMiresPlugin(out),
        false,
        `fallback config (${JSON.stringify(cfg.cache)} / ${JSON.stringify(cfg.output)} / ${cfg.name}) must skip MiresWebpackPlugin`
      );
    }

    // 2. Real dev client (including distDir === "fallback" edge case!), dev server, dev edge-server,
    //    and production compilers MUST still attach MiresWebpackPlugin.
    const devClientCfg = nextConfig.webpack(
      {
        name: "client",
        mode: "development",
        cache: { type: "filesystem", name: "client-development" },
        output: { path: path.join(tmp.dir, ".next"), filename: "static/chunks/[name].js" },
        plugins: [{ isDevFallback: false }],
      },
      { dev: true, isServer: false, dir: tmp.dir }
    );
    const devClientFallbackDistDirCfg = nextConfig.webpack(
      {
        name: "client",
        mode: "development",
        cache: { type: "filesystem", name: "client-development" },
        output: { path: path.join(tmp.dir, "fallback"), filename: "static/chunks/[name].js" },
        plugins: [],
      },
      { dev: true, isServer: false, dir: tmp.dir }
    );
    const devServerCfg = nextConfig.webpack(
      {
        name: "server",
        mode: "development",
        cache: { type: "filesystem", name: "server-development" },
        output: { path: path.join(tmp.dir, ".next", "server"), filename: "[name].js" },
        plugins: [],
      },
      { dev: true, isServer: true, nextRuntime: "nodejs", dir: tmp.dir }
    );
    const devEdgeCfg = nextConfig.webpack(
      {
        name: "edge-server",
        mode: "development",
        cache: { type: "filesystem", name: "edge-server-development" },
        output: { path: path.join(tmp.dir, ".next", "server"), filename: "[name].js" },
        plugins: [],
      },
      { dev: true, isServer: true, nextRuntime: "edge", dir: tmp.dir }
    );
    const prodClientCfg = nextConfig.webpack(
      {
        name: "client",
        mode: "production",
        cache: { type: "filesystem", name: "client-production-fallback" },
        output: { path: path.join(tmp.dir, ".next"), filename: "static/chunks/fallback/[name].js" },
        plugins: [],
      },
      { dev: false, isServer: false, dir: tmp.dir }
    );

    for (const [label, cfg] of [
      ["dev client", devClientCfg],
      ["dev client with distDir=fallback", devClientFallbackDistDirCfg],
      ["dev server", devServerCfg],
      ["dev edge-server", devEdgeCfg],
      ["prod client", prodClientCfg],
    ]) {
      assert.equal(cfg.userHookRan, true, `${label}: user webpack hook must run`);
      assert.equal(hasMiresPlugin(cfg), true, `${label}: must still attach MiresWebpackPlugin`);
    }

    assert.equal(userWebpackCalls.length, fallbackConfigs.length + 5);

    // 3. Simulate Next.js dev error -> fallback manifest emission -> Rust repair -> recovery.
    const createCompilerRunner = (cfg, { watchMode = true } = {}) => {
      const hooks = {
        watchRun: [],
        beforeCompile: [],
        thisCompilation: [],
        afterCompile: [],
        normalModuleFactory: [],
        shutdown: [],
      };
      const compiler = {
        name: cfg.name,
        context: tmp.dir,
        watchMode,
        options: cfg,
        hooks: {
          watchRun: { tapPromise: (_n, fn) => hooks.watchRun.push(fn) },
          beforeCompile: { tapPromise: (_n, fn) => hooks.beforeCompile.push(fn) },
          thisCompilation: { tap: (_n, fn) => hooks.thisCompilation.push(fn) },
          afterCompile: { tap: (_n, fn) => hooks.afterCompile.push(fn) },
          normalModuleFactory: { tap: (_n, fn) => hooks.normalModuleFactory.push(fn) },
          shutdown: { tap: (_n, fn) => hooks.shutdown.push(fn) },
        },
      };
      for (const plugin of cfg.plugins) {
        if (plugin && typeof plugin.apply === "function") {
          plugin.apply(compiler);
        }
      }
      return {
        hooks,
        async runCycle({ modifiedFiles } = {}) {
          for (const fn of hooks.watchRun) {
            await fn({ modifiedFiles, removedFiles: new Set() });
          }
          for (const fn of hooks.beforeCompile) {
            await fn();
          }
          const sealHooks = [];
          const compilation = {
            errors: [],
            fileDependencies: new Set(),
            contextDependencies: new Set(),
            hooks: { seal: { tap: (_n, cb) => sealHooks.push(cb) } },
          };
          for (const fn of hooks.thisCompilation) {
            fn(compilation);
          }
          for (const fn of sealHooks) {
            fn();
          }
          for (const fn of hooks.afterCompile) {
            fn(compilation);
          }
          return compilation;
        },
        shutdown: () => hooks.shutdown.forEach((fn) => fn()),
      };
    };

    const clientRunner = createCompilerRunner(devClientCfg);
    const serverRunner = createCompilerRunner(devServerCfg);
    const edgeRunner = createCompilerRunner(devEdgeCfg);
    const fallbackRunner = createCompilerRunner(fallbackConfigs[0]);

    // Initial clean build across real compilers.
    const initialClient = await clientRunner.runCycle();
    const initialServer = await serverRunner.runCycle();
    assert.equal(initialClient.errors.length, 0);
    assert.equal(initialServer.errors.length, 0);
    assert.equal(buildCount, 1);

    // Introduce a Rust E0308 compile error.
    shouldFail = true;
    const failedClient = await clientRunner.runCycle({ modifiedFiles: new Set([fx.rsFile]) });
    const failedServer = await serverRunner.runCycle({ modifiedFiles: new Set() });
    const failedEdge = await edgeRunner.runCycle({ modifiedFiles: new Set() });
    const fallbackDuringError = await fallbackRunner.runCycle();

    assert.equal(buildCount, 2);
    assert.equal(failedClient.errors.length, 1, "real dev client must report Rust E0308");
    assert.equal(failedServer.errors.length, 1, "real dev server must report Rust E0308");
    assert.equal(failedEdge.errors.length, 1, "real dev edge-server must report Rust E0308");
    assert.match(failedClient.errors[0].message, /error\[E0308\]: mismatched types \(src\/lib\.rs:8:34\)/);
    assert.ok(failedClient.fileDependencies.has(fx.rsFile));
    assert.equal(
      fallbackDuringError.errors.length,
      0,
      "fallback compiler must remain error-free so fallback-build-manifest.json emits for Next overlay"
    );

    // Repair Rust file -> app compilers rebuild and recover cleanly.
    shouldFail = false;
    const recoveredClient = await clientRunner.runCycle({ modifiedFiles: new Set([fx.rsFile]) });
    const recoveredServer = await serverRunner.runCycle({ modifiedFiles: new Set() });
    assert.equal(buildCount, 3);
    assert.equal(recoveredClient.errors.length, 0);
    assert.equal(recoveredServer.errors.length, 0);

    clientRunner.shutdown();
    serverRunner.shutdown();
    edgeRunner.shutdown();
    fallbackRunner.shutdown();
  } finally {
    tmp.cleanup();
  }
});

test("MiresWebpackPlugin directly guards Next.js dev fallback compilers while preserving cold-start error reporting on app compilers", async () => {
  const tmp = makeTempWorkspace();
  try {
    const fx = writeFixtureArtifacts(tmp.dir, { withReactImport: false });
    let shouldFail = true;
    let buildCalls = 0;
    const sharedSession = createMiresBuildSession({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      daemon: false,
      execBuild: async () => {
        buildCalls += 1;
        if (shouldFail) {
          throw new Error("cold-start E0308 failure");
        }
        return fx.report;
      },
    });

    const attachAndInspect = (compiler) => {
      const tapped = [];
      const makeHook = (name) => ({
        tap: (_p, fn) => tapped.push({ name, fn }),
        tapPromise: (_p, fn) => tapped.push({ name, fn }),
      });
      const fullCompiler = {
        context: tmp.dir,
        hooks: {
          beforeCompile: makeHook("beforeCompile"),
          watchRun: makeHook("watchRun"),
          thisCompilation: makeHook("thisCompilation"),
          afterCompile: makeHook("afterCompile"),
          normalModuleFactory: makeHook("normalModuleFactory"),
          watchClose: makeHook("watchClose"),
          shutdown: makeHook("shutdown"),
        },
        ...compiler,
      };
      const plugin = new MiresWebpackPlugin({ crateDir: tmp.dir, daemon: false }, sharedSession);
      plugin.apply(fullCompiler);
      return tapped;
    };

    // Direct plugin application onto Next dev fallback compilers must be a complete no-op.
    assert.equal(
      attachAndInspect({
        name: "client",
        watchMode: true,
        options: {
          name: "client",
          mode: "development",
          cache: { name: "client-development-fallback" },
          output: { filename: "static/chunks/fallback/[name].js" },
        },
      }).length,
      0
    );
    assert.equal(
      attachAndInspect({
        name: "client-fallback",
        watchMode: true,
        options: { mode: "development" },
      }).length,
      0
    );
    assert.equal(
      isNextDevFallbackWebpackConfig({
        name: "server",
        mode: "development",
        output: { filename: "static/chunks/fallback/[name].js" },
      }),
      false,
      "server compiler must never be classified as dev fallback"
    );
    assert.equal(
      isNextDevFallbackWebpackConfig({
        name: "client",
        mode: "development",
        target: "node",
        cache: { name: "client-development-fallback" },
      }),
      false,
      "node-targeted compiler must never be classified as dev client fallback"
    );

    // Direct plugin application onto the real dev client compiler MUST still report cold-start
    // failures even before `beforeResolve` ever runs, and recover after repair!
    const realHooks = attachAndInspect({
      name: "client",
      watchMode: true,
      options: {
        name: "client",
        mode: "development",
        target: ["web", "es6"],
        cache: { name: "client-development" },
        output: { filename: "static/chunks/[name].js" },
      },
    });
    assert.ok(realHooks.length > 0);

    const runByName = async (name, ...args) => {
      for (const h of realHooks.filter((entry) => entry.name === name)) {
        await h.fn(...args);
      }
    };

    await runByName("watchRun", { modifiedFiles: new Set(), removedFiles: new Set() });
    await runByName("beforeCompile");
    const coldSealHooks = [];
    const coldCompilation = {
      errors: [],
      fileDependencies: new Set(),
      contextDependencies: new Set(),
      hooks: { seal: { tap: (_n, cb) => coldSealHooks.push(cb) } },
    };
    await runByName("thisCompilation", coldCompilation);
    for (const cb of coldSealHooks) cb();
    await runByName("afterCompile", coldCompilation);

    assert.equal(buildCalls, 1);
    assert.equal(coldCompilation.errors.length, 1);
    assert.match(coldCompilation.errors[0].message, /cold-start E0308 failure/);

    shouldFail = false;
    await runByName("watchRun", { modifiedFiles: new Set([fx.rsFile]), removedFiles: new Set() });
    await runByName("beforeCompile");
    const recoveredCompilation = {
      errors: [],
      fileDependencies: new Set(),
      contextDependencies: new Set(),
      hooks: { seal: { tap: () => {} } },
    };
    await runByName("thisCompilation", recoveredCompilation);
    await runByName("afterCompile", recoveredCompilation);
    assert.equal(buildCalls, 2);
    assert.equal(recoveredCompilation.errors.length, 0);
    await runByName("shutdown");
  } finally {
    tmp.cleanup();
  }
});

test("Cargo/rustc build errors surface the Rust diagnostic and source location as the overlay headline while preserving full stderr", async () => {
  const tmp = makeTempWorkspace();
  try {
    const realisticStderr = [
      "Blocking waiting for file lock on package cache",
      "   Compiling existing v0.1.0 (/Users/dev/app)",
      "warning: unused variable: `unused`",
      " --> src/lib.rs:2:9",
      "  |",
      "2 |     let unused = 1;",
      "  |         ^^^^^^",
      "",
      "error[E0308]: mismatched types",
      " --> src/lib.rs:8:34",
      "  |",
      "8 |     let _bad_verification: i32 = false;",
      "  |                            ---   ^^^^^ expected `i32`, found `bool`",
      "",
      "For more information about this error, try `rustc --explain E0308`.",
      "error: could not compile `existing` (lib) due to 1 previous error",
      "error: `cargo rustc` failed: exited with exit status: 101",
    ].join("\n");

    assert.equal(
      extractRustErrorHeadline(realisticStderr),
      "error[E0308]: mismatched types (src/lib.rs:8:34)"
    );

    // ANSI color codes are stripped cleanly from the headline.
    const ansiStderr = [
      "\x1b[1;32m   Compiling\x1b[0m demo v0.1.0 (/tmp/demo)",
      "\x1b[1;31merror[E0425]\x1b[0m\x1b[1m: cannot find value `missing` in this scope\x1b[0m",
      " \x1b[1;34m-->\x1b[0m src/app.rs:15:5",
    ].join("\n");
    assert.equal(
      extractRustErrorHeadline(ansiStderr),
      "error[E0425]: cannot find value `missing` in this scope (src/app.rs:15:5)"
    );

    // Parallel Cargo `error: build failed, waiting for other jobs...` is skipped in favor of real rustc error.
    const parallelStderr = [
      "   Compiling sub v0.1.0 (/tmp/sub)",
      "error: build failed, waiting for other jobs to finish...",
      "error[E0277]: the trait bound `Foo: Bar` is not satisfied",
      " --> crates/sub/src/lib.rs:4:12",
    ].join("\n");
    assert.equal(
      extractRustErrorHeadline(parallelStderr),
      "error[E0277]: the trait bound `Foo: Bar` is not satisfied (crates/sub/src/lib.rs:4:12)"
    );

    // Falls back to generic Cargo error only when no specific diagnostic line exists.
    assert.equal(
      extractRustErrorHeadline("   Compiling app v0.1.0\nerror: could not compile `app` (lib)"),
      "error: could not compile `app` (lib)"
    );

    // Plain single-line errors are not duplicated.
    assert.equal(
      formatCargoBuildError("`cargo-mires build`", "exit code 1", "simulated rustc error"),
      "`cargo-mires build` failed (exit code 1):\nsimulated rustc error"
    );
    assert.equal(
      formatCargoBuildError("`cargo-mires build`", "exit code 1", "error[E0308]: mismatched types"),
      "`cargo-mires build` failed (exit code 1):\nerror[E0308]: mismatched types"
    );

    // End-to-end subprocess check for runCargoMiresBuild, runCargoMiresBuildSync, and turbopack-loader.cjs.
    const fx = writeFixtureArtifacts(tmp.dir);
    const mockBin = path.join(tmp.dir, "fake-rustc-err.mjs");
    fs.writeFileSync(
      mockBin,
      `process.stderr.write(${JSON.stringify(`${realisticStderr}\n`)});\nprocess.exit(1);\n`,
      "utf8"
    );

    let asyncErr = null;
    try {
      await runCargoMiresBuild({
        crateDir: tmp.dir,
        cargoMiresBin: [process.execPath, mockBin],
      });
    } catch (err) {
      asyncErr = err;
    }
    assert.ok(asyncErr instanceof Error);
    const asyncLines = asyncErr.message.split("\n");
    assert.match(asyncLines[0], /failed \(exit code 1\):$/);
    assert.equal(asyncLines[1], "error[E0308]: mismatched types (src/lib.rs:8:34)");
    assert.ok(asyncErr.message.includes("Compiling existing v0.1.0 (/Users/dev/app)"));
    assert.ok(asyncErr.message.includes("For more information about this error"));

    let syncErr = null;
    try {
      runCargoMiresBuildSync({
        crateDir: tmp.dir,
        cargoMiresBin: [process.execPath, mockBin],
      });
    } catch (err) {
      syncErr = err;
    }
    assert.ok(syncErr instanceof Error);
    const syncLines = syncErr.message.split("\n");
    assert.match(syncLines[0], /failed \(exit code 1\):$/);
    assert.equal(syncLines[1], "error[E0308]: mismatched types (src/lib.rs:8:34)");
    assert.ok(syncErr.message.includes("expected `i32`, found `bool`"));

    const turbopackLoader = require(path.join(__dirname, "turbopack-loader.cjs"));
    let turboErr = null;
    try {
      turbopackLoader.call(
        {
          resourcePath: path.join(tmp.dir, "entry.mires-entry.mjs"),
          addDependency() {},
          addContextDependency() {},
          getOptions: () => ({
            crateDir: tmp.dir,
            cargoMiresBin: [process.execPath, mockBin],
            profile: "dev",
            cacheFile: path.join(tmp.dir, "cache.json"),
            configKey: "headline-test",
            turbopackRoot: tmp.dir,
          }),
        },
        "// mires-turbopack-sentinel:{}\n"
      );
    } catch (err) {
      turboErr = err;
    }
    assert.ok(turboErr instanceof Error);
    const turboLines = turboErr.message.split("\n");
    assert.equal(turboLines[0], "mires-turbopack-loader: build failed (exit 1):");
    assert.equal(turboLines[1], "error[E0308]: mismatched types (src/lib.rs:8:34)");
    assert.ok(turboErr.message.includes("Compiling existing v0.1.0 (/Users/dev/app)"));
    assert.ok(fs.existsSync(fx.rsFile));
  } finally {
    tmp.cleanup();
  }
});

test("sibling crate bare-specifier re-anchoring works across Rollup, Webpack, esbuild, and Bun", async () => {
  const tmp = makeTempWorkspace("unplugin-sibling-reanchor-");
  try {
    const webDir = path.join(tmp.dir, "web");
    const rustDir = path.join(tmp.dir, "rust");
    const rustSrc = path.join(rustDir, "src");
    const rustOut = path.join(rustDir, "target", "mires");
    const webNodePkg = path.join(webDir, "node_modules", "sibling-ui");
    fs.mkdirSync(path.join(webDir, "src"), { recursive: true });
    fs.mkdirSync(webNodePkg, { recursive: true });
    fs.mkdirSync(rustSrc, { recursive: true });
    fs.mkdirSync(rustOut, { recursive: true });

    const pkgEntry = path.join(webNodePkg, "index.js");
    fs.writeFileSync(
      path.join(webNodePkg, "package.json"),
      JSON.stringify({ name: "sibling-ui", main: "index.js" }),
      "utf8"
    );
    fs.writeFileSync(pkgEntry, "export const ui = 'ok';\n", "utf8");
    fs.writeFileSync(path.join(webDir, "package.json"), JSON.stringify({ name: "web" }), "utf8");

    const bridgePath = path.join(rustSrc, "bridge.tsx");
    const entryPath = path.join(rustOut, "demo.mjs");
    fs.writeFileSync(bridgePath, 'import { ui } from "sibling-ui";\nexport { ui };\n', "utf8");
    fs.writeFileSync(entryPath, 'import { ui } from "sibling-ui";\nexport { ui };\n', "utf8");

    const report = {
      schema: 2,
      package: "demo",
      profile: "dev",
      format: "esm",
      runtime: "inline",
      out_dir: rustOut,
      program: entryPath,
      source_map: null,
      dts: null,
      runtime_file: null,
      package_json: null,
      manifest_path: null,
      manifest: null,
      chunks: [],
      external_imports: ["sibling-ui"],
      dep_files: [bridgePath],
      elapsed_secs: 0.01,
    };

    const expectedAnchor = path.join(webDir, "__mires_resolve_anchor__.mjs");

    // 1. Rollup adapter delegates bare/alias imports from emitted artifacts and crate-local sources.
    const rollupPlugin = miresRollupPlugin({
      crateDir: "../rust",
      projectRoot: webDir,
      execBuild: async (inv) => {
        assert.equal(inv.cwd, rustDir);
        return report;
      },
    });
    await rollupPlugin.buildStart.call({ addWatchFile() {} });
    const rollupResolveCalls = [];
    const rollupCtx = {
      async resolve(source, importer, opts) {
        rollupResolveCalls.push({ source, importer, opts });
        return { id: pkgEntry };
      },
    };
    assert.deepEqual(
      await rollupPlugin.resolveId.call(rollupCtx, "sibling-ui", entryPath, { isEntry: false }),
      { id: pkgEntry }
    );
    assert.deepEqual(
      await rollupPlugin.resolveId.call(rollupCtx, "@/utils/cn", bridgePath),
      { id: pkgEntry }
    );
    assert.equal(rollupResolveCalls[0].importer, expectedAnchor);
    assert.equal(rollupResolveCalls[0].opts.skipSelf, true);
    assert.equal(rollupResolveCalls[1].importer, expectedAnchor);
    assert.equal(await rollupPlugin.resolveId.call(rollupCtx, "sibling-ui", expectedAnchor), null);
    assert.equal(rollupResolveCalls.length, 2);

    // 2. Webpack adapter rewrites `resolveData.context = projectRoot` for out-of-root issuers.
    let beforeResolveCb = null;
    const wpPlugin = new MiresWebpackPlugin({
      crateDir: "../rust",
      execBuild: async (inv) => {
        assert.equal(inv.cwd, rustDir);
        return report;
      },
    });
    wpPlugin.apply({
      context: webDir,
      options: { mode: "development" },
      hooks: {
        beforeCompile: { tapPromise(_name, fn) { this._fn = fn; } },
        normalModuleFactory: {
          tap(_name, fn) {
            fn({
              hooks: {
                beforeResolve: { tapPromise(_n, cb) { beforeResolveCb = cb; } },
                afterResolve: { tap() {} },
              },
            });
          },
        },
      },
    });
    await wpPlugin.session.build();
    const wpFromArtifact = {
      request: "sibling-ui",
      context: rustOut,
      contextInfo: { issuer: entryPath },
    };
    await beforeResolveCb(wpFromArtifact);
    assert.equal(wpFromArtifact.context, webDir);

    const wpFromBridge = {
      request: "@/components/Button",
      context: rustSrc,
      contextInfo: { issuer: bridgePath },
    };
    await beforeResolveCb(wpFromBridge);
    assert.equal(wpFromBridge.context, webDir);

    const wpInRoot = {
      request: "sibling-ui",
      context: path.join(webDir, "src"),
      contextInfo: { issuer: path.join(webDir, "src", "App.tsx") },
    };
    await beforeResolveCb(wpInRoot);
    assert.equal(wpInRoot.context, path.join(webDir, "src"));

    const wpInlineLoader = {
      request: "!style-loader!css-loader!./a.css",
      context: rustSrc,
      contextInfo: { issuer: bridgePath },
    };
    await beforeResolveCb(wpInlineLoader);
    assert.equal(wpInlineLoader.context, rustSrc);

    // 3. esbuild adapter re-anchors bare imports from crate-local `.tsx` files outside `projectRoot`.
    const esbuildResolvers = [];
    const esbuildResolveCalls = [];
    const esbuildPlugin = miresEsbuildPlugin({
      crateDir: "../rust",
      execBuild: async (inv) => {
        assert.equal(inv.cwd, rustDir);
        return report;
      },
    });
    let esbuildOnStart = null;
    esbuildPlugin.setup({
      initialOptions: { absWorkingDir: webDir },
      onStart(cb) {
        esbuildOnStart = cb;
      },
      onResolve(opts, cb) {
        esbuildResolvers.push({ opts, cb });
      },
      onLoad() {},
      async resolve(spec, opts) {
        esbuildResolveCalls.push({ spec, opts });
        if (opts.resolveDir === webDir) {
          return { path: pkgEntry, namespace: "file" };
        }
        return { path: "", errors: [{ text: `Could not resolve "${spec}"` }] };
      },
    });
    await esbuildOnStart();
    const esbuildHit = await esbuildResolvers[0].cb({
      path: "sibling-ui",
      importer: bridgePath,
      namespace: "file",
      kind: "import-statement",
    });
    assert.deepEqual(esbuildHit, { path: pkgEntry, namespace: "file" });
    assert.equal(esbuildResolveCalls.length, 1);
    assert.equal(esbuildResolveCalls[0].opts.resolveDir, webDir);
    assert.equal(esbuildResolveCalls[0].opts.pluginData.miresReanchored, true);
    // Recursion guard stops re-entry when `pluginData.miresReanchored` is set.
    assert.equal(
      await esbuildResolvers[0].cb({
        path: "sibling-ui",
        importer: bridgePath,
        namespace: "file",
        kind: "import-statement",
        pluginData: { miresReanchored: true },
      }),
      null
    );
    assert.equal(esbuildResolveCalls.length, 1);

    // 4. Bun adapter resolves bare imports from out-of-root emitted artifacts and crate sources against `projectRoot`.
    const bunResolvers = [];
    let bunOnStart = null;
    const bunPlugin = miresBunPlugin({
      crateDir: "../rust",
      projectRoot: webDir,
      execBuild: async (inv) => {
        assert.equal(inv.cwd, rustDir);
        return report;
      },
    });
    bunPlugin.setup({
      config: { external: ["kept-external"] },
      onStart(cb) {
        bunOnStart = cb;
      },
      onResolve(opts, cb) {
        bunResolvers.push({ opts, cb });
      },
      onLoad() {},
    });
    await bunOnStart();
    const bareResolver = bunResolvers.find((r) => String(r.opts.filter) === "/^[^./\\\\]/");
    assert.ok(bareResolver, "bun plugin must register a bare-specifier onResolve hook");
    const bunFromArtifact = bareResolver.cb({ path: "sibling-ui", importer: entryPath });
    assert.deepEqual(bunFromArtifact, { path: fs.realpathSync(pkgEntry), namespace: "file" });
    const bunFromBridge = bareResolver.cb({ path: "sibling-ui", importer: bridgePath });
    assert.deepEqual(bunFromBridge, { path: fs.realpathSync(pkgEntry), namespace: "file" });
    assert.equal(bareResolver.cb({ path: "kept-external", importer: entryPath }), undefined);
    assert.equal(
      bareResolver.cb({ path: "sibling-ui", importer: path.join(webDir, "src", "App.tsx") }),
      undefined
    );
  } finally {
    tmp.cleanup();
  }
});

test("Next.js Turbopack defaults outDir inside projectRoot for out-of-root crates so all emitted files resolve projectRoot/node_modules natively", () => {
  const tmp = makeTempWorkspace("unplugin-turbopack-outdir-");
  try {
    const webDir = path.join(tmp.dir, "web");
    const rustDir = path.join(tmp.dir, "rust");
    fs.mkdirSync(webDir, { recursive: true });
    fs.mkdirSync(path.join(rustDir, "src"), { recursive: true });
    fs.writeFileSync(path.join(rustDir, "Cargo.toml"), '[package]\nname = "demo"\n', "utf8");
    fs.writeFileSync(path.join(rustDir, "src", "lib.rs"), "pub fn f() {}\n", "utf8");

    // Mock cargo-mires CLI that honors `--out-dir` and writes entry + chunk + `.parts/*.mjs` there.
    const mockBin = path.join(tmp.dir, "mock-cargo-mires.cjs");
    fs.writeFileSync(
      mockBin,
      [
        'const fs = require("node:fs");',
        'const path = require("node:path");',
        'const idx = process.argv.indexOf("--out-dir");',
        'const outDir = idx !== -1 ? process.argv[idx + 1] : path.join(process.cwd(), "target", "mires");',
        'fs.mkdirSync(path.join(outDir, "demo.parts"), { recursive: true });',
        'const program = path.join(outDir, "demo.mjs");',
        'const chunk = path.join(outDir, "ssr.mjs");',
        'const part = path.join(outDir, "demo.parts", "p0.mjs");',
        'fs.writeFileSync(part, "export const p = 1;\\n", "utf8");',
        'fs.writeFileSync(program, "import { p } from \\"./demo.parts/p0.mjs\\";\\nexport { p };\\n", "utf8");',
        'fs.writeFileSync(chunk, "export const ssr = 2;\\n", "utf8");',
        'process.stdout.write(JSON.stringify({',
        '  schema: 2, package: "demo", profile: "dev", format: "esm", runtime: "inline",',
        '  out_dir: outDir, program, source_map: null, dts: null, runtime_file: null,',
        '  package_json: null, manifest_path: null, manifest: null,',
        '  chunks: [{ name: "ssr", kind: "entry", path: chunk, source_map: null, dts: null, sha256: "0".repeat(64), bytes: 20 }],',
        '  external_imports: [], dep_files: [path.join(process.cwd(), "src", "lib.rs")], elapsed_secs: 0.01',
        '}));',
      ].join("\n"),
      "utf8"
    );

    const cfg = getMiresTurbopackConfig({
      projectRoot: webDir,
      crateDir: "../rust",
      cargoMiresBin: [process.execPath, mockBin],
    });

    const loaderOpts = cfg.rules["*.mires-entry.mjs"].loaders[0].options;
    const expectedPrefix = path.join(webDir, "target", "mires-turbopack", "out") + path.sep;
    assert.ok(
      typeof loaderOpts.outDir === "string" && loaderOpts.outDir.startsWith(expectedPrefix),
      `expected default outDir under ${expectedPrefix}, got: ${loaderOpts.outDir}`
    );
    assert.ok(fs.existsSync(path.join(loaderOpts.outDir, "demo.mjs")));
    assert.ok(fs.existsSync(path.join(loaderOpts.outDir, "ssr.mjs")));
    assert.ok(fs.existsSync(path.join(loaderOpts.outDir, "demo.parts", "p0.mjs")));
    // Sentinel lives beside the in-root emitted entry inside `target/mires-turbopack/out/<key>/`.
    assert.ok(
      cfg.resolveAlias["virtual:mires"].startsWith("./target/mires-turbopack/out/"),
      cfg.resolveAlias["virtual:mires"]
    );
    assert.ok(
      cfg.resolveAlias["virtual:mires/ssr"].startsWith("./target/mires-turbopack/out/"),
      cfg.resolveAlias["virtual:mires/ssr"]
    );

    // Explicit `outDir` is preserved verbatim.
    const explicitOut = path.join(webDir, "custom-out");
    const explicitCfg = getMiresTurbopackConfig({
      projectRoot: webDir,
      crateDir: "../rust",
      outDir: explicitOut,
      cargoMiresBin: [process.execPath, mockBin],
    });
    assert.equal(explicitCfg.rules["*.mires-entry.mjs"].loaders[0].options.outDir, explicitOut);

    // In-root crate leaves `outDir` unset.
    const inRootCrate = path.join(webDir, "rust-in-root");
    fs.mkdirSync(path.join(inRootCrate, "src"), { recursive: true });
    const inRootCfg = getMiresTurbopackConfig({
      projectRoot: webDir,
      crateDir: "./rust-in-root",
      cargoMiresBin: [process.execPath, mockBin],
    });
    assert.equal(inRootCfg.rules["*.mires-entry.mjs"].loaders[0].options.outDir, undefined);
  } finally {
    tmp.cleanup();
  }
});

test("mixed RSC barrel keeps use client off barrel, preserves client chunk boundary, and resolves cleanly in Turbopack", async () => {
  const tmp = makeTempWorkspace("unplugin-rsc-split-");
  try {
    const outDir = path.join(tmp.dir, "target", "mires");
    fs.mkdirSync(path.join(tmp.dir, "src"), { recursive: true });
    fs.mkdirSync(outDir, { recursive: true });
    const rsFile = path.join(tmp.dir, "src", "lib.rs");
    fs.writeFileSync(rsFile, "pub fn compute_tax(x: f64) -> f64 { x * 0.2 }\n", "utf8");

    const barrelPath = path.join(outDir, "demo.mjs");
    const clientPath = path.join(outDir, "demo.client.mjs");
    const sharedPath = path.join(outDir, "shared.mjs");

    const barrelCode = [
      'import { round } from "./shared.mjs";',
      "export function computeTax(x) { return round(x * 0.2); }",
      'export { CounterPanel, Toggle } from "./demo.client.mjs";',
      'export { default } from "./demo.client.mjs";',
      "",
    ].join("\n");
    const clientCode = [
      '"use client";',
      'import { c } from "react/compiler-runtime";',
      'import { createPortal } from "react-dom";',
      'import { round } from "./shared.mjs";',
      "export function CounterPanel() { return c(1) || createPortal(round(1), null); }",
      "export function Toggle() { return null; }",
      "export default function App() { return CounterPanel(); }",
      "",
    ].join("\n");
    const sharedCode = "export function round(x) { return Math.round(x); }\n";

    fs.writeFileSync(barrelPath, barrelCode, "utf8");
    fs.writeFileSync(clientPath, clientCode, "utf8");
    fs.writeFileSync(sharedPath, sharedCode, "utf8");

    // 1. `shouldPrependUseClient` in BOTH `"auto"` and `true` modes MUST NOT tag the mixed
    //    server barrel (which re-exports from `./demo.client.mjs`) or `react-dom/server` chunks.
    assert.equal(shouldPrependUseClient(barrelCode, "auto", barrelPath), false);
    assert.equal(shouldPrependUseClient(barrelCode, true, barrelPath), false);
    // Already-tagged client chunk is not double-tagged.
    assert.equal(shouldPrependUseClient(clientCode, "auto", clientPath), false);
    assert.equal(shouldPrependUseClient(clientCode, true, clientPath), false);
    // Untyped client chunk importing `react/compiler-runtime` or `react-dom` IS detected.
    assert.equal(
      shouldPrependUseClient('import { c } from "react/compiler-runtime";\nexport const X = () => c(1);\n', "auto"),
      true
    );
    assert.equal(
      shouldPrependUseClient('import { createPortal } from "react-dom";\nexport const P = createPortal;\n', "auto"),
      true
    );
    assert.equal(
      shouldPrependUseClient('import { renderToString } from "react-dom/server";\nexport const R = renderToString;\n', "auto"),
      false
    );
    assert.equal(
      shouldPrependUseClient('import { renderToString } from "react-dom/server";\nexport const R = renderToString;\n', true),
      false
    );

    // 1b. `loadModule` with `useClient: true` leaves mixed RSC server barrels AND pure-server
    //     primary entries alongside manual client chunks untagged, while keeping single-entry
    //     crates (e.g. third-party hook wrappers) tagged `"use client";`.
    const mixedReportForSession = {
      schema: 2,
      package: "demo",
      profile: "dev",
      format: "esm",
      runtime: "inline",
      out_dir: outDir,
      program: barrelPath,
      source_map: null,
      dts: null,
      runtime_file: null,
      package_json: null,
      manifest_path: null,
      manifest: null,
      chunks: [
        { name: "demo.client", kind: "shared", path: clientPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: clientCode.length },
        { name: "shared", kind: "shared", path: sharedPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: sharedCode.length },
      ],
      external_imports: [],
      dep_files: [],
    };
    const mixedSessionTrue = createMiresBuildSession({
      crateDir: tmp.dir,
      useClient: true,
      execBuild: async () => mixedReportForSession,
    });
    await mixedSessionTrue.ensureBuilt();
    const loadedMixedBarrel = await mixedSessionTrue.loadModule(barrelPath);
    assert.ok(!loadedMixedBarrel.code.startsWith('"use client";'), "mixed barrel must stay server-safe under useClient: true");
    const loadedMixedClient = await mixedSessionTrue.loadModule(clientPath);
    assert.ok(loadedMixedClient.code.startsWith('"use client";'));

    const pureServerPrimaryPath = path.join(outDir, "manual_primary.mjs");
    const manualClientChunkPath = path.join(outDir, "widget.mjs");
    fs.writeFileSync(pureServerPrimaryPath, "export function serverOnly(x) { return x * 2; }\n", "utf8");
    fs.writeFileSync(manualClientChunkPath, '"use client";\nexport function Widget() { return null; }\n', "utf8");
    const manualChunkSession = createMiresBuildSession({
      crateDir: tmp.dir,
      useClient: true,
      execBuild: async () => ({
        ...mixedReportForSession,
        program: pureServerPrimaryPath,
        chunks: [
          { name: "widget", kind: "entry", path: manualClientChunkPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: 64 },
        ],
      }),
    });
    await manualChunkSession.ensureBuilt();
    const loadedManualPrimary = await manualChunkSession.loadModule(pureServerPrimaryPath);
    assert.ok(!loadedManualPrimary.code.startsWith('"use client";'), "pure-server primary alongside manual client chunk must stay server-safe under useClient: true");
    const loadedManualWidget = await manualChunkSession.loadModule(manualClientChunkPath);
    assert.ok(loadedManualWidget.code.startsWith('"use client";'));

    // 2. `indexEmittedFiles` marks `demo.client` (`kind: "shared"`) as refreshEligible while
    //    leaving `shared` non-refresh-eligible, and `getVirtualAliases` does NOT leak
    //    `virtual:mires/demo.client`.
    const report = {
      schema: 2,
      package: "demo",
      profile: "dev",
      format: "esm",
      runtime: "inline",
      out_dir: outDir,
      program: barrelPath,
      source_map: null,
      dts: null,
      runtime_file: null,
      package_json: null,
      manifest_path: null,
      manifest: null,
      chunks: [
        { name: "demo.client", kind: "shared", path: clientPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: clientCode.length },
        { name: "shared", kind: "shared", path: sharedPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: sharedCode.length },
      ],
      external_imports: ["react-dom", "react/compiler-runtime"],
      dep_files: [rsFile],
      elapsed_secs: 0.01,
    };

    const session = createMiresBuildSession({
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      useClient: "auto",
      execBuild: async () => report,
    });
    await session.build();
    const emitted = session.getEmittedFiles();
    assert.equal(emitted.get(clientPath)?.refreshEligible, true);
    assert.equal(emitted.get(sharedPath)?.refreshEligible, false);
    assert.equal(session.getVirtualAliases()["virtual:mires/demo.client"], undefined);

    const loadedBarrel = await session.loadModule(barrelPath);
    assert.ok(!loadedBarrel.code.includes('"use client"'), loadedBarrel.code);
    const loadedClient = await session.loadModule(clientPath);
    assert.equal(loadedClient.code.match(/"use client"/g)?.length, 1);

    // 3. `buildCargoMiresArgs` forwards `--use-client=auto` for `useClient: "auto"`,
    //    `--use-client` for `true`, `--no-use-client` for `false`, and omits all when `undefined`.
    assert.ok(buildCargoMiresArgs({ crateDir: tmp.dir, useClient: "auto" }, "dev").includes("--use-client=auto"));
    assert.ok(!buildCargoMiresArgs({ crateDir: tmp.dir, useClient: "auto" }, "dev").includes("--use-client"));
    assert.ok(buildCargoMiresArgs({ crateDir: tmp.dir, useClient: true }, "dev").includes("--use-client"));
    assert.ok(buildCargoMiresArgs({ crateDir: tmp.dir, useClient: false }, "dev").includes("--no-use-client"));
    const defaultArgs = buildCargoMiresArgs({ crateDir: tmp.dir }, "dev");
    assert.ok(
      !defaultArgs.includes("--use-client") &&
        !defaultArgs.includes("--use-client=auto") &&
        !defaultArgs.includes("--no-use-client")
    );

    // 4. `getMiresTurbopackConfig` + `turbopack-loader.cjs`: passes `--use-client=auto`, omits bogus
    //    `virtual:mires/demo.client` alias, resolves `./demo.client.mjs` relative to sentinel (and
    //    rewrites cleanly when sentinel lives in a different dir), and rebuilds `demo.client.mjs`
    //    on Rust source edits!
    const argsLogFile = path.join(tmp.dir, "turbo-args.json");
    const countFile = path.join(tmp.dir, "turbo-count.txt");
    fs.writeFileSync(countFile, "0", "utf8");
    const mockBin = path.join(tmp.dir, "mock-rsc-cargo-mires.cjs");
    fs.writeFileSync(
      mockBin,
      [
        'const fs = require("node:fs");',
        `const argsLogFile = ${JSON.stringify(argsLogFile)};`,
        `const countFile = ${JSON.stringify(countFile)};`,
        `const clientPath = ${JSON.stringify(clientPath)};`,
        `const report = ${JSON.stringify(report)};`,
        'const n = Number(fs.readFileSync(countFile, "utf8") || "0") + 1;',
        'fs.writeFileSync(countFile, String(n), "utf8");',
        'fs.writeFileSync(argsLogFile, JSON.stringify(process.argv.slice(2)), "utf8");',
        'const curClient = fs.readFileSync(clientPath, "utf8").replace(/build-\\d+/g, `build-${n}`);',
        'fs.writeFileSync(clientPath, curClient.includes("build-") ? curClient : `${curClient}// build-${n}\\n`, "utf8");',
        "process.stdout.write(JSON.stringify(report));",
      ].join("\n"),
      "utf8"
    );

    const turboCfg = getMiresTurbopackConfig({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });
    const startupArgs = JSON.parse(fs.readFileSync(argsLogFile, "utf8"));
    assert.ok(
      startupArgs.includes("--use-client-default=auto"),
      `expected --use-client-default=auto in ${JSON.stringify(startupArgs)}`
    );
    assert.ok(
      !startupArgs.includes("--use-client=auto"),
      `default getMiresTurbopackConfig must not override Cargo.toml with --use-client=auto: ${JSON.stringify(startupArgs)}`
    );
    assert.equal(turboCfg.resolveAlias["virtual:mires/demo.client"], undefined);

    const entrySentinelAbs = path.resolve(tmp.dir, turboCfg.resolveAlias["virtual:mires"]);
    assert.equal(path.dirname(entrySentinelAbs), outDir);

    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoader = require(
      path.isAbsolute(ruleLoader.loader) ? ruleLoader.loader : path.resolve(tmp.dir, ruleLoader.loader)
    );
    const invokeLoader = (resourcePath) => {
      const sentinelSource = fs.readFileSync(entrySentinelAbs, "utf8");
      const deps = [];
      let outCode = null;
      turboLoader.call(
        {
          resourcePath,
          getOptions: () => ruleLoader.options,
          addDependency: (d) => deps.push(d),
          addContextDependency: () => {},
          callback: (err, code) => {
            if (err) throw err;
            outCode = code;
          },
        },
        sentinelSource
      );
      return { code: outCode, deps };
    };

    // Cached startup load: zero extra builds, barrel stays non-client and keeps `./demo.client.mjs`.
    const firstLoad = invokeLoader(entrySentinelAbs);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 1);
    assert.ok(!firstLoad.code.includes('"use client"'), firstLoad.code);
    assert.ok(firstLoad.code.includes('export { CounterPanel, Toggle } from "./demo.client.mjs";'));
    assert.ok(firstLoad.code.includes('export { default } from "./demo.client.mjs";'));
    assert.ok(firstLoad.deps.includes(rsFile));

    // When sentinel lives in a separate directory (e.g. cold-start cacheDir), re-export specifiers
    // are rewritten accurately to reach `demo.client.mjs` on disk!
    const altSentinel = path.join(tmp.dir, "target", "mires-turbopack", "entry.mires-entry.mjs");
    const rewrittenLoad = invokeLoader(altSentinel);
    assert.ok(
      rewrittenLoad.code.includes('export { CounterPanel, Toggle } from "../mires/demo.client.mjs";'),
      rewrittenLoad.code
    );
    assert.ok(
      rewrittenLoad.code.includes('export { default } from "../mires/demo.client.mjs";'),
      rewrittenLoad.code
    );

    // Editing `src/lib.rs` invalidates the loader cache and rebuilds `demo.client.mjs` cleanly!
    const nextMtime = new Date(Date.now() + 2000);
    fs.writeFileSync(rsFile, "pub fn compute_tax(x: f64) -> f64 { x * 0.25 }\n", "utf8");
    fs.utimesSync(rsFile, nextMtime, nextMtime);
    invokeLoader(entrySentinelAbs);
    assert.equal(Number(fs.readFileSync(countFile, "utf8")), 2);
    assert.match(fs.readFileSync(clientPath, "utf8"), /\/\/ build-2/);
  } finally {
    tmp.cleanup();
  }
});

test("resolveCargoMiresCommand enforces precedence: explicit option > MIRES_CLI_BINARY > @mires/cli > ancestor node_modules/.bin > global fallback", () => {
  const tmp = makeTempWorkspace("unplugin-cli-discover-");
  try {
    const appDir = path.join(tmp.dir, "apps", "web");
    const crateDir = path.join(tmp.dir, "crates", "core");
    fs.mkdirSync(appDir, { recursive: true });
    fs.mkdirSync(crateDir, { recursive: true });
    fs.writeFileSync(path.join(appDir, "package.json"), '{"name":"web","private":true}\n', "utf8");

    const buildArgs = ["build", "--message-format", "json"];

    // 1. Clean project falls back to global `cargo-mires` with `cargo mires` fallback enabled.
    const fallback = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "darwin",
      "arm64"
    );
    assert.deepEqual(fallback, {
      command: "cargo-mires",
      args: buildArgs,
      allowCargoFallback: true,
    });

    // 2. Ancestor `node_modules/.bin/cargo-mires` is discovered from `projectRoot` on Unix.
    const rootBinDir = path.join(tmp.dir, "node_modules", ".bin");
    fs.mkdirSync(rootBinDir, { recursive: true });
    const unixLocalBin = path.join(rootBinDir, "cargo-mires");
    fs.writeFileSync(unixLocalBin, "#!/bin/sh\n", "utf8");

    const fromLocalBin = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "linux",
      "x64"
    );
    assert.deepEqual(fromLocalBin, {
      command: unixLocalBin,
      args: buildArgs,
      allowCargoFallback: false,
    });

    // 3. Cross-platform Windows `.cmd` and `.exe` handling in `node_modules/.bin/` (`.exe` wins over `.cmd`).
    const winCmdBin = path.join(rootBinDir, "cargo-mires.cmd");
    fs.writeFileSync(winCmdBin, "@echo off\r\n", "utf8");
    const fromWinCmd = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "win32",
      "x64"
    );
    assert.equal(fromWinCmd.command, winCmdBin);
    assert.equal(fromWinCmd.allowCargoFallback, false);

    const winExeBin = path.join(rootBinDir, "cargo-mires.exe");
    fs.writeFileSync(winExeBin, "MZ-stub", "utf8");
    const fromWinExe = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "win32",
      "x64"
    );
    assert.equal(fromWinExe.command, winExeBin);
    assert.equal(fromWinExe.allowCargoFallback, false);

    // 4. Installed `@mires/cli` + platform optional package (including nested pnpm-style layout)
    //    takes precedence over `node_modules/.bin/cargo-mires` and resolves the native binary directly.
    const cliPkgDir = path.join(tmp.dir, "node_modules", "@mires", "cli");
    const darwinArmDir = path.join(cliPkgDir, "node_modules", "@mires", "cli-darwin-arm64");
    const winArmDir = path.join(tmp.dir, "node_modules", "@mires", "cli-win32-arm64-msvc");
    fs.mkdirSync(path.join(darwinArmDir, "bin"), { recursive: true });
    fs.mkdirSync(path.join(winArmDir, "bin"), { recursive: true });
    fs.writeFileSync(
      path.join(cliPkgDir, "package.json"),
      JSON.stringify({ name: "@mires/cli", version: "0.2.2", exports: { "./package.json": "./package.json" } }),
      "utf8"
    );
    fs.writeFileSync(
      path.join(darwinArmDir, "package.json"),
      JSON.stringify({ name: "@mires/cli-darwin-arm64", version: "0.2.2" }),
      "utf8"
    );
    const darwinNativeBin = path.join(darwinArmDir, "bin", "cargo-mires");
    fs.writeFileSync(darwinNativeBin, "macho-stub", "utf8");

    fs.writeFileSync(
      path.join(winArmDir, "package.json"),
      JSON.stringify({ name: "@mires/cli-win32-arm64-msvc", version: "0.2.2" }),
      "utf8"
    );
    const winArmNativeBin = path.join(winArmDir, "bin", "cargo-mires.exe");
    fs.writeFileSync(winArmNativeBin, "pe-stub", "utf8");

    const fromDarwinPkg = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "darwin",
      "arm64"
    );
    assert.equal(fs.realpathSync(fromDarwinPkg.command), fs.realpathSync(darwinNativeBin));
    assert.equal(fromDarwinPkg.allowCargoFallback, false);

    const fromWinArmPkg = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "win32",
      "arm64"
    );
    assert.equal(fs.realpathSync(fromWinArmPkg.command), fs.realpathSync(winArmNativeBin));
    assert.equal(fromWinArmPkg.allowCargoFallback, false);

    // 5. `MIRES_CLI_BINARY` overrides `@mires/cli` and `node_modules/.bin/cargo-mires`.
    const fromEnv = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      { MIRES_CLI_BINARY: "/custom/env/cargo-mires" },
      "darwin",
      "arm64"
    );
    assert.deepEqual(fromEnv, {
      command: "/custom/env/cargo-mires",
      args: buildArgs,
      allowCargoFallback: false,
    });

    const fromOptionsEnv = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir, env: { MIRES_CLI_BINARY: "/from/options/env/cargo-mires" } },
      buildArgs,
      { MIRES_CLI_BINARY: "/from/process/env/cargo-mires" },
      "darwin",
      "arm64"
    );
    assert.equal(fromOptionsEnv.command, "/from/options/env/cargo-mires");
    assert.equal(fromOptionsEnv.allowCargoFallback, false);

    // 6. Explicit `options.cargoMiresBin` and `options.cargoMires` beat everything else.
    const fromExplicitStr = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir, cargoMiresBin: "/explicit/bin/cargo-mires" },
      buildArgs,
      { MIRES_CLI_BINARY: "/custom/env/cargo-mires" },
      "darwin",
      "arm64"
    );
    assert.deepEqual(fromExplicitStr, {
      command: "/explicit/bin/cargo-mires",
      args: buildArgs,
      allowCargoFallback: false,
    });

    const fromExplicitTuple = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir, cargoMiresBin: ["cargo", "mires"] },
      buildArgs,
      { MIRES_CLI_BINARY: "/custom/env/cargo-mires" },
      "darwin",
      "arm64"
    );
    assert.deepEqual(fromExplicitTuple, {
      command: "cargo",
      args: ["mires", ...buildArgs],
      allowCargoFallback: false,
    });

    const fromExplicitAlias = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir, cargoMires: "/explicit/alias/cargo-mires" },
      buildArgs,
      { MIRES_CLI_BINARY: "/custom/env/cargo-mires" },
      "darwin",
      "arm64"
    );
    assert.equal(fromExplicitAlias.command, "/explicit/alias/cargo-mires");
    assert.equal(fromExplicitAlias.allowCargoFallback, false);
  } finally {
    tmp.cleanup();
  }
});

test("resolveCargoMiresCommand supports @mires/cli resolveBinaryPath() helper and runCargoMiresBuild executes auto-discovered local CLI", async () => {
  const tmp = makeTempWorkspace("unplugin-cli-exec-");
  try {
    const fixture = writeFixtureArtifacts(tmp.dir);
    const cliPkgDir = path.join(tmp.dir, "node_modules", "@mires", "cli");
    fs.mkdirSync(cliPkgDir, { recursive: true });

    const mockNative = path.join(tmp.dir, "mock-native-cargo-mires.mjs");
    fs.writeFileSync(
      mockNative,
      `#!${process.execPath}\nprocess.stdout.write(${JSON.stringify(JSON.stringify(fixture.report))});\n`,
      "utf8"
    );
    if (process.platform !== "win32") {
      fs.chmodSync(mockNative, 0o755);
    }

    fs.writeFileSync(
      path.join(cliPkgDir, "package.json"),
      JSON.stringify({
        name: "@mires/cli",
        version: "0.2.2",
        main: "./index.cjs",
      }),
      "utf8"
    );
    fs.writeFileSync(
      path.join(cliPkgDir, "index.cjs"),
      `exports.resolveBinaryPath = () => ${JSON.stringify(mockNative)};\n`,
      "utf8"
    );

    const resolved = resolveCargoMiresCommand({ projectRoot: tmp.dir, crateDir: tmp.dir }, ["build"], {});
    assert.equal(resolved.command, mockNative);
    assert.equal(resolved.allowCargoFallback, false);

    if (process.platform !== "win32") {
      const asyncReport = await runCargoMiresBuild({
        projectRoot: tmp.dir,
        crateDir: tmp.dir,
        env: { MIRES_CLI_BINARY: "" },
      });
      assert.equal(asyncReport.program, fixture.report.program);

      const syncReport = runCargoMiresBuildSync({
        projectRoot: tmp.dir,
        crateDir: tmp.dir,
        env: { MIRES_CLI_BINARY: "" },
      });
      assert.equal(syncReport.program, fixture.report.program);
    }
  } finally {
    tmp.cleanup();
  }
});

test("loadModule never prepends use client onto shared.mjs or shared.react.mjs in auto or true mode", async () => {
  const tmp = makeTempWorkspace("unplugin-shared-react-use-client-");
  try {
    const outDir = path.join(tmp.dir, "target", "mires");
    fs.mkdirSync(outDir, { recursive: true });
    const rsFile = path.join(tmp.dir, "src", "lib.rs");
    fs.mkdirSync(path.dirname(rsFile), { recursive: true });
    fs.writeFileSync(rsFile, "// stub\n", "utf8");

    const barrelPath = path.join(outDir, "app.mjs");
    const sharedPath = path.join(outDir, "shared.mjs");
    const sharedReactPath = path.join(outDir, "shared.react.mjs");
    const sharedReactMapPath = `${sharedReactPath}.map`;
    const clientPath = path.join(outDir, "app.client.mjs");
    const modalPath = path.join(outDir, "modal.mjs");
    const manifestOnlySharedReactPath = path.join(outDir, "extra.react.mjs");

    const barrelCode =
      'import { helper } from "./shared.mjs";\nexport function compute(x) { return helper(x); }\nexport { Counter } from "./app.client.mjs";\n';
    const sharedCode = "export function helper(x) { return x + 1; }\n";
    const sharedReactCode =
      'import { useState } from "react";\nexport function Counter() { return useState(0); }\n//# sourceMappingURL=shared.react.mjs.map\n';
    const sharedReactMap = {
      version: 3,
      file: "shared.react.mjs",
      sources: ["src/lib.rs"],
      names: [],
      mappings: "AAAA;AACA",
    };
    const clientCode =
      '"use client";\nimport { Counter } from "./shared.react.mjs";\nexport { Counter };\n';
    const modalCode =
      'import { jsx } from "react/jsx-runtime";\nexport function Modal() { return jsx("dialog", {}); }\n';
    const manifestOnlySharedReactCode =
      'import { useState } from "react";\nexport function ExtraShared() { return useState(1); }\n';

    fs.writeFileSync(barrelPath, barrelCode, "utf8");
    fs.writeFileSync(sharedPath, sharedCode, "utf8");
    fs.writeFileSync(sharedReactPath, sharedReactCode, "utf8");
    fs.writeFileSync(sharedReactMapPath, JSON.stringify(sharedReactMap), "utf8");
    fs.writeFileSync(clientPath, clientCode, "utf8");
    fs.writeFileSync(modalPath, modalCode, "utf8");
    fs.writeFileSync(manifestOnlySharedReactPath, manifestOnlySharedReactCode, "utf8");

    const report = {
      schema: 1,
      package: "app",
      profile: "dev",
      format: "esm",
      out_dir: outDir,
      program: barrelPath,
      source_map: null,
      dts: null,
      runtime_file: null,
      package_json: null,
      manifest_path: null,
      manifest: {
        entries: {
          shared: { kind: "shared", program: "shared.mjs" },
          "shared.react": { kind: "shared", program: "shared.react.mjs" },
          "app.client": { kind: "shared", program: "app.client.mjs" },
          "extra.react": { kind: "shared", program: "extra.react.mjs" },
          modal: { kind: "entry", program: "modal.mjs" },
        },
        artifacts: {
          "app.mjs": { kind: "program", source_map: null },
          "shared.mjs": { kind: "program", source_map: null },
          "shared.react.mjs": { kind: "program", source_map: "shared.react.mjs.map" },
          "app.client.mjs": { kind: "program", source_map: null },
          "extra.react.mjs": { kind: "program", source_map: null },
          "modal.mjs": { kind: "program", source_map: null },
        },
      },
      chunks: [
        { name: "shared", kind: "shared", path: sharedPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: sharedCode.length },
        { name: "shared.react", kind: "shared", path: sharedReactPath, source_map: sharedReactMapPath, dts: null, sha256: "0".repeat(64), bytes: sharedReactCode.length },
        { name: "app.client", kind: "shared", path: clientPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: clientCode.length },
        { name: "modal", kind: "entry", path: modalPath, source_map: null, dts: null, sha256: "0".repeat(64), bytes: modalCode.length },
      ],
      external_imports: ["react", "react/jsx-runtime"],
      dep_files: [rsFile],
      elapsed_secs: 0.01,
    };

    for (const useClient of ["auto", true]) {
      const session = createMiresBuildSession({
        crateDir: tmp.dir,
        projectRoot: tmp.dir,
        useClient,
        execBuild: async () => report,
      });
      await session.build();
      const emitted = session.getEmittedFiles();
      assert.equal(emitted.get(sharedPath)?.kind, "shared");
      assert.equal(emitted.get(sharedReactPath)?.kind, "shared");
      assert.equal(emitted.get(manifestOnlySharedReactPath)?.kind, "shared");
      assert.equal(emitted.get(clientPath)?.kind, "chunk");
      assert.equal(emitted.get(clientPath)?.refreshEligible, true);

      const loadedShared = await session.loadModule(sharedPath);
      assert.ok(
        !loadedShared.code.includes("use client"),
        `useClient=${String(useClient)} must never tag shared.mjs:\n${loadedShared.code}`
      );

      const loadedSharedReact = await session.loadModule(sharedReactPath);
      assert.ok(
        !loadedSharedReact.code.includes("use client"),
        `useClient=${String(useClient)} must never tag shared.react.mjs:\n${loadedSharedReact.code}`
      );
      assert.equal(loadedSharedReact.map?.mappings, "AAAA;AACA");

      const loadedManifestOnlySharedReact = await session.loadModule(manifestOnlySharedReactPath);
      assert.ok(
        !loadedManifestOnlySharedReact.code.includes("use client"),
        `useClient=${String(useClient)} must never tag manifest-indexed shared chunk:\n${loadedManifestOnlySharedReact.code}`
      );

      const loadedClient = await session.loadModule(clientPath);
      assert.equal(loadedClient.code.match(/"use client"/g)?.length, 1);

      const loadedModal = await session.loadModule(modalPath);
      assert.ok(loadedModal.code.startsWith('"use client";\n'));
    }
  } finally {
    tmp.cleanup();
  }
});

test("react-refresh ASI newline check treats unary prefix keywords as continuations in const/let/var bindings", () => {
  const codeA = [
    "const helper = 1",
    "export const tag = typeof",
    "  helper",
    "export function Card() { return tag; }",
  ].join("\n");
  const codeB = [
    "const helper = 2",
    "export const tag = typeof",
    "  helper",
    "export function Card() { return tag; }",
  ].join("\n");
  const exportsA = extractModuleExports(codeA);
  const exportsB = extractModuleExports(codeB);
  const fpA = computeNonComponentExportFingerprints(codeA, exportsA);
  const fpB = computeNonComponentExportFingerprints(codeB, exportsB);
  assert.equal(
    nonComponentFingerprintsEqual(fpA, fpB),
    false,
    "editing `helper` referenced across `typeof\\nhelper` must change `tag` fingerprint"
  );
});

test("re-anchoring preserves crate-local node_modules across Vite, Rollup, esbuild, Webpack, and Bun, falls back to app node_modules, and esbuild forwards pluginData/watchFiles/watchDirs", async () => {
  const tmp = makeTempWorkspace("unplugin-crate-local-nm-");
  try {
    const webDir = path.join(tmp.dir, "web");
    const rustDir = path.join(tmp.dir, "rust");
    const rustSrc = path.join(rustDir, "src");
    const rustOut = path.join(rustDir, "target", "mires");

    // Package `dual-pkg` exists in BOTH `rust/node_modules` (v1) and `web/node_modules` (v2).
    // Package `app-only-pkg` exists ONLY in `web/node_modules` (monorepo/pnpm fallback case).
    const crateDualDir = path.join(rustDir, "node_modules", "dual-pkg");
    const appDualDir = path.join(webDir, "node_modules", "dual-pkg");
    const appOnlyDir = path.join(webDir, "node_modules", "app-only-pkg");
    for (const d of [path.join(webDir, "src"), rustSrc, rustOut, crateDualDir, appDualDir, appOnlyDir]) {
      fs.mkdirSync(d, { recursive: true });
    }

    const crateDualEntry = path.join(crateDualDir, "index.js");
    const appDualEntry = path.join(appDualDir, "index.js");
    const appOnlyEntry = path.join(appOnlyDir, "index.js");
    fs.writeFileSync(path.join(crateDualDir, "package.json"), JSON.stringify({ name: "dual-pkg", version: "1.0.0", main: "index.js" }));
    fs.writeFileSync(crateDualEntry, "export const ver = 'crate-v1';\n");
    fs.writeFileSync(path.join(appDualDir, "package.json"), JSON.stringify({ name: "dual-pkg", version: "2.0.0", main: "index.js" }));
    fs.writeFileSync(appDualEntry, "export const ver = 'app-v2';\n");
    fs.writeFileSync(path.join(appOnlyDir, "package.json"), JSON.stringify({ name: "app-only-pkg", version: "1.0.0", main: "index.js" }));
    fs.writeFileSync(appOnlyEntry, "export const only = 'app';\n");
    fs.writeFileSync(path.join(webDir, "package.json"), JSON.stringify({ name: "web" }));

    const bridgePath = path.join(rustSrc, "bridge.tsx");
    const entryPath = path.join(rustOut, "demo.mjs");
    fs.writeFileSync(bridgePath, 'import { ver } from "dual-pkg";\nimport { only } from "app-only-pkg";\nexport { ver, only };\n');
    fs.writeFileSync(entryPath, 'import { ver } from "dual-pkg";\nimport { only } from "app-only-pkg";\nexport { ver, only };\n');

    const report = {
      schema: 2,
      package: "demo",
      profile: "dev",
      format: "esm",
      runtime: "inline",
      out_dir: rustOut,
      program: entryPath,
      source_map: null,
      dts: null,
      runtime_file: null,
      package_json: null,
      manifest_path: null,
      manifest: null,
      chunks: [],
      external_imports: ["dual-pkg", "app-only-pkg"],
      dep_files: [bridgePath],
      elapsed_secs: 0.01,
    };

    assert.equal(canResolveBareInCrate("dual-pkg", entryPath, rustDir), true);
    assert.equal(canResolveBareInCrate("dual-pkg", bridgePath, rustDir), true);
    assert.equal(canResolveBareInCrate("app-only-pkg", entryPath, rustDir), false);

    const anchorPath = path.join(webDir, "__mires_resolve_anchor__.mjs");

    // 1. Vite: tries importer first for crate-local `dual-pkg`, falls back to anchor for `app-only-pkg`.
    const vitePlugin = miresVitePlugin({
      crateDir: "../rust",
      execBuild: async () => report,
    });
    vitePlugin.configResolved({ command: "build", root: webDir });
    await vitePlugin.buildStart.call({});
    const viteCalls = [];
    const viteCtx = {
      async resolve(source, importer, opts) {
        viteCalls.push({ source, importer, opts });
        if (source === "dual-pkg" && importer === entryPath) {
          return { id: crateDualEntry };
        }
        if (source === "dual-pkg" && importer === anchorPath) {
          return { id: appDualEntry };
        }
        if (source === "app-only-pkg" && importer === anchorPath) {
          return { id: appOnlyEntry };
        }
        return null;
      },
    };
    assert.deepEqual(await vitePlugin.resolveId.call(viteCtx, "dual-pkg", entryPath, {}), {
      id: crateDualEntry,
    });
    assert.equal(viteCalls[0].importer, entryPath);
    assert.equal(viteCalls[0].opts.skipSelf, true);
    assert.deepEqual(await vitePlugin.resolveId.call(viteCtx, "app-only-pkg", entryPath, {}), {
      id: appOnlyEntry,
    });
    assert.equal(viteCalls[1].importer, anchorPath);

    // 2. Rollup: same behavior — crate-local wins, missing falls back to anchor.
    const rollupPlugin = miresRollupPlugin({
      crateDir: "../rust",
      projectRoot: webDir,
      execBuild: async () => report,
    });
    await rollupPlugin.buildStart.call({ addWatchFile() {} });
    const rollupCalls = [];
    const rollupCtx = {
      async resolve(source, importer, opts) {
        rollupCalls.push({ source, importer, opts });
        if (source === "dual-pkg" && importer === bridgePath) {
          return { id: crateDualEntry };
        }
        if (source === "app-only-pkg" && importer === anchorPath) {
          return { id: appOnlyEntry };
        }
        return null;
      },
    };
    assert.deepEqual(await rollupPlugin.resolveId.call(rollupCtx, "dual-pkg", bridgePath, {}), {
      id: crateDualEntry,
    });
    assert.equal(rollupCalls[0].importer, bridgePath);
    assert.deepEqual(await rollupPlugin.resolveId.call(rollupCtx, "app-only-pkg", bridgePath, {}), {
      id: appOnlyEntry,
    });
    assert.equal(rollupCalls[1].importer, anchorPath);

    // 3. Webpack: keeps crate context for `dual-pkg`, re-anchors `resolveData.context = webDir` for `app-only-pkg`.
    let beforeResolveCb = null;
    const wpPlugin = new MiresWebpackPlugin({
      crateDir: "../rust",
      execBuild: async () => report,
    });
    wpPlugin.apply({
      context: webDir,
      options: { mode: "development" },
      hooks: {
        beforeCompile: { tapPromise() {} },
        normalModuleFactory: {
          tap(_n, fn) {
            fn({
              hooks: {
                beforeResolve: { tapPromise(_m, cb) { beforeResolveCb = cb; } },
                afterResolve: { tap() {} },
              },
            });
          },
        },
      },
    });
    await wpPlugin.session.build();
    const wpLocal = { request: "dual-pkg", context: rustOut, contextInfo: { issuer: entryPath } };
    await beforeResolveCb(wpLocal);
    assert.equal(wpLocal.context, rustOut, "Webpack must not overwrite context for crate-local package");
    const wpFallback = { request: "app-only-pkg", context: rustOut, contextInfo: { issuer: entryPath } };
    await beforeResolveCb(wpFallback);
    assert.equal(wpFallback.context, webDir, "Webpack must re-anchor missing crate package to projectRoot");

    // 4. esbuild: resolves crate-local first (for BOTH emitted artifact and bridge), falls back to
    //    projectRoot, preserves pluginData/watchFiles/watchDirs, and returns null on total failure.
    const esbuildResolvers = [];
    const esbuildLoads = [];
    let esbuildOnStart = null;
    const esbuildPlugin = miresEsbuildPlugin({
      crateDir: "../rust",
      execBuild: async () => report,
    });
    esbuildPlugin.setup({
      initialOptions: { absWorkingDir: webDir },
      onStart(cb) { esbuildOnStart = cb; },
      onResolve(opts, cb) { esbuildResolvers.push({ opts, cb }); },
      onLoad(opts, cb) { esbuildLoads.push({ opts, cb }); },
      async resolve(spec, opts) {
        if (spec === "dual-pkg" && opts.resolveDir === rustOut) {
          return {
            path: crateDualEntry,
            namespace: "file",
            pluginData: { ...opts.pluginData, fromOtherPlugin: "crate-meta" },
            watchFiles: [path.join(crateDualDir, "package.json")],
            watchDirs: [crateDualDir],
          };
        }
        if (spec === "app-only-pkg" && opts.resolveDir === webDir) {
          return {
            path: appOnlyEntry,
            namespace: "file",
            pluginData: { owner: "css-plugin", tag: 7 },
            watchFiles: [path.join(appOnlyDir, "package.json")],
            watchDirs: [appOnlyDir],
          };
        }
        return { path: "", errors: [{ text: `Could not resolve "${spec}"` }] };
      },
    });
    await esbuildOnStart();

    // Emitted artifact onLoad resolveDir stays inside crateDir (never bypassed to projectRoot).
    const esbuildLoaded = await esbuildLoads[0].cb({ path: entryPath });
    assert.equal(esbuildLoaded.resolveDir, rustOut);

    // Emitted artifact importing crate-local `dual-pkg` uses crate version and strips internal sentinel from pluginData.
    const esbuildCrateRes = await esbuildResolvers[0].cb({
      path: "dual-pkg",
      importer: entryPath,
      resolveDir: rustOut,
      namespace: "mires-file",
      kind: "import-statement",
    });
    assert.deepEqual(esbuildCrateRes, {
      path: crateDualEntry,
      namespace: "file",
      pluginData: { fromOtherPlugin: "crate-meta" },
      watchFiles: [path.join(crateDualDir, "package.json")],
      watchDirs: [crateDualDir],
    });

    // Missing from crate -> falls back to projectRoot and preserves other plugin's pluginData verbatim.
    const esbuildAppRes = await esbuildResolvers[0].cb({
      path: "app-only-pkg",
      importer: entryPath,
      resolveDir: rustOut,
      namespace: "mires-file",
      kind: "import-statement",
    });
    assert.deepEqual(esbuildAppRes, {
      path: appOnlyEntry,
      namespace: "file",
      pluginData: { owner: "css-plugin", tag: 7 },
      watchFiles: [path.join(appOnlyDir, "package.json")],
      watchDirs: [appOnlyDir],
    });

    // Completely unresolved package returns null (NEVER `{ errors }`) so other plugins/esbuild handle it.
    const esbuildUnresolved = await esbuildResolvers[0].cb({
      path: "totally-missing-pkg",
      importer: bridgePath,
      resolveDir: rustSrc,
      namespace: "file",
      kind: "import-statement",
    });
    assert.equal(esbuildUnresolved, null);

    // 5. Bun: resolves crate-local `dual-pkg` first, falls back to `webDir` for `app-only-pkg`.
    const bunResolvers = [];
    let bunOnStart = null;
    const bunPlugin = miresBunPlugin({
      crateDir: "../rust",
      projectRoot: webDir,
      execBuild: async () => report,
    });
    bunPlugin.setup({
      config: {},
      onStart(cb) { bunOnStart = cb; },
      onResolve(opts, cb) { bunResolvers.push({ opts, cb }); },
      onLoad() {},
    });
    await bunOnStart();
    const bunBare = bunResolvers.find((r) => String(r.opts.filter) === "/^[^./\\\\]/");
    assert.deepEqual(bunBare.cb({ path: "dual-pkg", importer: entryPath }), {
      path: fs.realpathSync(crateDualEntry),
      namespace: "file",
    });
    assert.deepEqual(bunBare.cb({ path: "app-only-pkg", importer: entryPath }), {
      path: fs.realpathSync(appOnlyEntry),
      namespace: "file",
    });
  } finally {
    tmp.cleanup();
  }
});

test("resolveCrateDir preserves cwd fallback when Vite root differs and build reports missing crateDir cleanly", async () => {
  const tmp = makeTempWorkspace("unplugin-cratedir-enoent-");
  const prevCwd = process.cwd();
  try {
    const repoDir = path.join(tmp.dir, "repo");
    const viteRoot = path.join(repoDir, "frontend");
    const cwdCrateDir = path.join(repoDir, "crates", "app");
    fs.mkdirSync(viteRoot, { recursive: true });
    fs.mkdirSync(cwdCrateDir, { recursive: true });

    process.chdir(repoDir);

    // 1. Relative `crateDir` without explicit `options.projectRoot`: Vite root does not contain
    //    `./crates/app`, so it falls back to `process.cwd()` where `./crates/app` DOES exist.
    assert.equal(
      fs.realpathSync(resolveCrateDir({ crateDir: "./crates/app" }, viteRoot)),
      fs.realpathSync(cwdCrateDir)
    );

    // 2. When `options.projectRoot` IS explicitly provided, do NOT silently fall back to cwd.
    assert.equal(
      resolveCrateDir({ crateDir: "./crates/app", projectRoot: viteRoot }, viteRoot),
      path.join(viteRoot, "crates", "app")
    );

    // 3. When the directory DOES exist under `viteRoot`, prefer `viteRoot`-relative path.
    const nestedInVite = path.join(viteRoot, "crates", "app");
    fs.mkdirSync(nestedInVite, { recursive: true });
    assert.equal(
      resolveCrateDir({ crateDir: "./crates/app" }, viteRoot),
      nestedInVite
    );

    // 4. Nonexistent `crateDir` throws a clear crate-directory error before spawn (never ENOENT -> "not found on PATH").
    const missingDir = path.join(tmp.dir, "does-not-exist-crate");
    await assert.rejects(
      () => runCargoMiresBuild({ crateDir: missingDir, cargoMiresBin: process.execPath }),
      (err) => {
        assert.match(err.message, /crate directory does not exist/i);
        assert.ok(err.message.includes(missingDir), err.message);
        assert.doesNotMatch(err.message, /not found on PATH/i);
        return true;
      }
    );
    assert.throws(
      () => runCargoMiresBuildSync({ crateDir: missingDir, cargoMiresBin: process.execPath }),
      (err) => {
        assert.match(err.message, /crate directory does not exist/i);
        assert.ok(err.message.includes(missingDir), err.message);
        assert.doesNotMatch(err.message, /not found on PATH/i);
        return true;
      }
    );
  } finally {
    process.chdir(prevCwd);
    tmp.cleanup();
  }
});

test("computeNonComponentExportFingerprints normalizes compiler Rust Location literals while preserving user { filename, line, col } and { file, line, col } objects", () => {
  // 1. Inline compiler Location forms: `{ filename: __rt.bstr_bytes("..."), line: N, col: M }`,
  //    fat-slice `{ filename: { $b: ..., $o: 0, $l: 10 }, line: N, col: M }`, and `new Uint8Array(...)`.
  const inlineA = [
    'import { jsx } from "react/jsx-runtime";',
    'function check(x) {',
    '  if (x < 0) __rt.panic({ filename: { $b: __rt.bstr_bytes("src/app.rs"), $o: 0, $l: 10 }, line: 12, col: 5 });',
    '  if (x > 99) __rt.panic({ filename: __rt.bstr_bytes("src/lib.rs"), line: 1, col: 2 });',
    '  if (x === 50) __rt.panic({ filename: new Uint8Array([115, 114, 99]), line: 3, col: 4 });',
    '  return x + 1;',
    '}',
    'export function loader() { return check(10); }',
    'export function App() { return jsx("div", {}); }',
  ].join("\n");

  const inlineShifted = [
    'import { jsx } from "react/jsx-runtime";',
    'function check(x) {',
    '  if (x < 0) __rt.panic({ filename: { $b: __rt.bstr_bytes("src/app.rs"), $o: 0, $l: 10 }, line: 42, col: 9 });',
    '  if (x > 99) __rt.panic({ filename: __rt.bstr_bytes("src/lib.rs"), line: 44, col: 15 });',
    '  if (x === 50) __rt.panic({ filename: new Uint8Array([115, 114, 99]), line: 88, col: 12 });',
    '  return x + 1;',
    '}',
    'export function loader() { return check(10); }',
    'export function App() { return jsx("div", {}); }',
  ].join("\n");

  const inlineChangedFile = inlineA.replace('"src/app.rs"', '"src/other.rs"');
  const inlineChangedLogic = inlineA.replace("return x + 1;", "return x + 2;");
  const inlineChangedUserConst = inlineA.replace("if (x > 99)", "if (x > 100)");

  const fpA = computeNonComponentExportFingerprints(inlineA);
  const fpShifted = computeNonComponentExportFingerprints(inlineShifted);
  const fpChangedFile = computeNonComponentExportFingerprints(inlineChangedFile);
  const fpChangedLogic = computeNonComponentExportFingerprints(inlineChangedLogic);
  const fpChangedUserConst = computeNonComponentExportFingerprints(inlineChangedUserConst);

  assert.equal(
    nonComponentFingerprintsEqual(fpA, fpShifted),
    true,
    "shifting Rust Location line/col numbers must keep non-component fingerprint identical"
  );
  assert.equal(
    nonComponentFingerprintsEqual(fpA, fpChangedFile),
    false,
    "changing Location file path must change fingerprint"
  );
  assert.equal(
    nonComponentFingerprintsEqual(fpA, fpChangedLogic),
    false,
    "changing real user logic must change fingerprint"
  );
  assert.equal(
    nonComponentFingerprintsEqual(fpA, fpChangedUserConst),
    false,
    "changing user numeric constant must change fingerprint"
  );

  // 2. Compiler-hoisted Location consts (`$hc_h*`) with content-hashed names and shared `$fn_h*` filename.
  const hoistedA = [
    'const $fn_h01 = __rt.bstr_bytes_const("src/loader.rs");',
    'const $hc_h1111 = { filename: $fn_h01, line: 10, col: 3 };',
    'export function loader(n) { if (!n) __rt.panic($hc_h1111); return n * 2; }',
    'export function Page() { return null; }',
  ].join("\n");
  const hoistedShifted = [
    'const $fn_h01 = __rt.bstr_bytes_const("src/loader.rs");',
    'const $hc_h9999 = { filename: $fn_h01, line: 27, col: 8 };',
    'export function loader(n) { if (!n) __rt.panic($hc_h9999); return n * 2; }',
    'export function Page() { return null; }',
  ].join("\n");
  assert.equal(
    nonComponentFingerprintsEqual(
      computeNonComponentExportFingerprints(hoistedA),
      computeNonComponentExportFingerprints(hoistedShifted)
    ),
    true,
    "shifting line/col in hoisted $hc_h* Location consts must keep fingerprint identical"
  );

  // 3. Non-Location user objects (including plain string `{ filename: "foo.rs", line, col }`,
  //    `{ file, line, col }`, missing filename, or extra keys) must NOT be normalized.
  const userFilenameStrA = [
    'export const loc = { filename: "foo.rs", line: 10, col: 4 };',
    'export function Page() { return null; }',
  ].join("\n");
  const userFilenameStrB = [
    'export const loc = { filename: "foo.rs", line: 42, col: 9 };',
    'export function Page() { return null; }',
  ].join("\n");
  assert.equal(
    nonComponentFingerprintsEqual(
      computeNonComponentExportFingerprints(userFilenameStrA),
      computeNonComponentExportFingerprints(userFilenameStrB)
    ),
    false,
    'user `{ filename: "foo.rs", line, col }` object with bare string literal must NOT be normalized'
  );

  const userFileObjA = [
    'export const loc = { file: "a.txt", line: 1, col: 2 };',
    'export function Page() { return null; }',
  ].join("\n");
  const userFileObjB = [
    'export const loc = { file: "a.txt", line: 2, col: 2 };',
    'export function Page() { return null; }',
  ].join("\n");
  assert.equal(
    nonComponentFingerprintsEqual(
      computeNonComponentExportFingerprints(userFileObjA),
      computeNonComponentExportFingerprints(userFileObjB)
    ),
    false,
    "user `{ file, line, col }` object must NOT be normalized as a Rust Location"
  );

  const userObjA = [
    'export const pos = { line: 10, col: 5 };',
    'export const meta = { filename: "a", line: 10, col: 5, extra: 1 };',
    'export function Page() { return null; }',
  ].join("\n");
  const userObjB = [
    'export const pos = { line: 20, col: 5 };',
    'export const meta = { filename: "a", line: 10, col: 5, extra: 1 };',
    'export function Page() { return null; }',
  ].join("\n");
  const userObjC = [
    'export const pos = { line: 10, col: 5 };',
    'export const meta = { filename: "a", line: 20, col: 5, extra: 1 };',
    'export function Page() { return null; }',
  ].join("\n");
  assert.equal(
    nonComponentFingerprintsEqual(
      computeNonComponentExportFingerprints(userObjA),
      computeNonComponentExportFingerprints(userObjB)
    ),
    false,
    "2-field user `{ line, col }` object must not be normalized"
  );
  assert.equal(
    nonComponentFingerprintsEqual(
      computeNonComponentExportFingerprints(userObjA),
      computeNonComponentExportFingerprints(userObjC)
    ),
    false,
    "4-field user object must not be normalized"
  );
});

test("broken @mires/cli install without optional platform binaries is skipped so working PATH cargo-mires runs", async () => {
  const tmp = makeTempWorkspace("unplugin-broken-cli-shim-");
  try {
    const appDir = path.join(tmp.dir, "app");
    const crateDir = path.join(appDir, "rust");
    const cliPkgDir = path.join(appDir, "node_modules", "@mires", "cli");
    const cliBinDir = path.join(cliPkgDir, "bin");
    const nmBinDir = path.join(appDir, "node_modules", ".bin");
    const globalBinDir = path.join(tmp.dir, "global-bin");
    for (const d of [crateDir, cliBinDir, nmBinDir, globalBinDir]) {
      fs.mkdirSync(d, { recursive: true });
    }

    // Broken `@mires/cli`: has `bin/cargo-mires.mjs` and `index.mjs` that throws (no platform pkg).
    fs.writeFileSync(path.join(appDir, "package.json"), JSON.stringify({ name: "app" }));
    fs.writeFileSync(
      path.join(cliPkgDir, "package.json"),
      JSON.stringify({
        name: "@mires/cli",
        version: "0.2.2",
        bin: { "cargo-mires": "./bin/cargo-mires.mjs" },
        exports: { ".": "./index.mjs", "./package.json": "./package.json" },
      })
    );
    fs.writeFileSync(
      path.join(cliPkgDir, "index.mjs"),
      'export function resolveBinaryPath() { throw new Error("missing optional platform package"); }\n'
    );
    const brokenMjs = path.join(cliBinDir, "cargo-mires.mjs");
    fs.writeFileSync(
      brokenMjs,
      '#!/usr/bin/env node\nimport { resolveBinaryPath } from "../index.mjs";\nresolveBinaryPath();\n'
    );
    // Simulate both Unix symlink/pnpm shim and Windows `.cmd` shim in `node_modules/.bin/`.
    const unixBin = path.join(nmBinDir, "cargo-mires");
    if (process.platform === "win32") {
      fs.writeFileSync(unixBin, '#!/bin/sh\nexec node "$basedir/../@mires/cli/bin/cargo-mires.mjs" "$@"\n');
    } else {
      fs.symlinkSync("../@mires/cli/bin/cargo-mires.mjs", unixBin);
    }
    const winCmdBin = path.join(nmBinDir, "cargo-mires.cmd");
    fs.writeFileSync(
      winCmdBin,
      '@ECHO off\r\n"%~dp0\\..\\@mires\\cli\\bin\\cargo-mires.mjs" %*\r\n'
    );

    const buildArgs = ["build", "--message-format", "json"];
    const resolvedUnix = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "darwin",
      "arm64"
    );
    assert.deepEqual(resolvedUnix, {
      command: "cargo-mires",
      args: buildArgs,
      allowCargoFallback: true,
    });

    const resolvedWin = resolveCargoMiresCommand(
      { projectRoot: appDir, crateDir },
      buildArgs,
      {},
      "win32",
      "x64"
    );
    assert.deepEqual(resolvedWin, {
      command: "cargo-mires",
      args: buildArgs,
      allowCargoFallback: true,
    });

    // End-to-end: with a working global `cargo-mires` on PATH, both async and sync builds succeed!
    if (process.platform !== "win32") {
      const fx = writeFixtureArtifacts(crateDir);
      const workingGlobalBin = path.join(globalBinDir, "cargo-mires");
      fs.writeFileSync(
        workingGlobalBin,
        `#!${process.execPath}\nprocess.stdout.write(${JSON.stringify(JSON.stringify(fx.report))});\n`,
        "utf8"
      );
      fs.chmodSync(workingGlobalBin, 0o755);

      const envWithGlobal = {
        MIRES_CLI_BINARY: "",
        PATH: `${globalBinDir}${path.delimiter}${process.env.PATH ?? ""}`,
      };
      const asyncReport = await runCargoMiresBuild({
        projectRoot: appDir,
        crateDir,
        env: envWithGlobal,
      });
      assert.equal(asyncReport.program, fx.report.program);

      const syncReport = runCargoMiresBuildSync({
        projectRoot: appDir,
        crateDir,
        env: envWithGlobal,
      });
      assert.equal(syncReport.program, fx.report.program);
    }
  } finally {
    tmp.cleanup();
  }
});

test("Next.js Turbopack config forwards resolved local CLI and turbopack-loader.cjs honors MIRES_CLI_BINARY, cargoMires, and local CLI", () => {
  const tmp = makeTempWorkspace("unplugin-turbopack-local-cli-");
  try {
    const appDir = path.join(tmp.dir, "app");
    const crateDir = path.join(appDir, "rust");
    fs.mkdirSync(crateDir, { recursive: true });
    fs.writeFileSync(path.join(appDir, "package.json"), JSON.stringify({ name: "app" }));
    const fx = writeFixtureArtifacts(crateDir);

    // 1. Install local `@mires/cli` native binary via resolveBinaryPath helper.
    const cliPkgDir = path.join(appDir, "node_modules", "@mires", "cli");
    fs.mkdirSync(cliPkgDir, { recursive: true });
    const localNativeBin = path.join(tmp.dir, "local-native-cargo-mires.mjs");
    fs.writeFileSync(
      localNativeBin,
      `#!${process.execPath}\nprocess.stdout.write(${JSON.stringify(JSON.stringify(fx.report))});\n`,
      "utf8"
    );
    if (process.platform !== "win32") {
      fs.chmodSync(localNativeBin, 0o755);
    }
    fs.writeFileSync(
      path.join(cliPkgDir, "package.json"),
      JSON.stringify({ name: "@mires/cli", version: "0.2.2", main: "./index.cjs" })
    );
    fs.writeFileSync(
      path.join(cliPkgDir, "index.cjs"),
      `exports.resolveBinaryPath = () => ${JSON.stringify(localNativeBin)};\n`
    );

    if (process.platform !== "win32") {
      const tpConfig = getMiresTurbopackConfig({
        projectRoot: appDir,
        crateDir: "./rust",
        env: { MIRES_CLI_BINARY: "" },
      });
      const ruleEntry = Object.values(tpConfig.rules)[0];
      const loaderOpts = ruleEntry.loaders[0].options;
      assert.equal(
        loaderOpts.cargoMiresBin,
        localNativeBin,
        "getMiresTurbopackConfig must pass resolved local CLI in loaderOptions.cargoMiresBin"
      );
      assert.equal(loaderOpts.projectRoot, appDir);

      // 2. Directly invoke `turbopack-loader.cjs` WITHOUT `cargoMiresBin` in loader options:
      //    (a) discovers local `@mires/cli` automatically,
      //    (b) honors `MIRES_CLI_BINARY` override,
      //    (c) honors `opts.cargoMires` alias.
      const loader = require("./turbopack-loader.cjs");
      const runLoader = (opts) => {
        let outCode = null;
        let outErr = null;
        loader.call(
          {
            getOptions: () => opts,
            addDependency() {},
            addContextDependency() {},
            callback(err, code) {
              outErr = err;
              outCode = code;
            },
          },
          '// mires-turbopack-sentinel:{"chunk":null}\n'
        );
        return { outErr, outCode };
      };

      const fromLocalCli = runLoader({
        crateDir,
        projectRoot: appDir,
        configKey: "test-local-cli",
        cacheFile: path.join(tmp.dir, "cache-local.json"),
        env: { MIRES_CLI_BINARY: "" },
      });
      assert.equal(fromLocalCli.outErr, null);
      assert.match(fromLocalCli.outCode, /export/);

      const envBin = path.join(tmp.dir, "env-cargo-mires.cjs");
      const envHitFile = path.join(tmp.dir, "env-hit.txt");
      fs.writeFileSync(
        envBin,
        `#!${process.execPath}\nconst fs=require("node:fs");fs.writeFileSync(${JSON.stringify(envHitFile)},"env");process.stdout.write(${JSON.stringify(JSON.stringify(fx.report))});\n`,
        "utf8"
      );
      fs.chmodSync(envBin, 0o755);

      const fromEnvVar = runLoader({
        crateDir,
        projectRoot: appDir,
        configKey: "test-env-cli",
        cacheFile: path.join(tmp.dir, "cache-env.json"),
        env: { MIRES_CLI_BINARY: envBin },
      });
      assert.equal(fromEnvVar.outErr, null);
      assert.equal(fs.readFileSync(envHitFile, "utf8"), "env");

      const aliasBin = path.join(tmp.dir, "alias-cargo-mires.cjs");
      const aliasHitFile = path.join(tmp.dir, "alias-hit.txt");
      fs.writeFileSync(
        aliasBin,
        `#!${process.execPath}\nconst fs=require("node:fs");fs.writeFileSync(${JSON.stringify(aliasHitFile)},"alias");process.stdout.write(${JSON.stringify(JSON.stringify(fx.report))});\n`,
        "utf8"
      );
      fs.chmodSync(aliasBin, 0o755);

      const fromAlias = runLoader({
        crateDir,
        projectRoot: appDir,
        cargoMires: aliasBin,
        configKey: "test-alias-cli",
        cacheFile: path.join(tmp.dir, "cache-alias.json"),
        env: { MIRES_CLI_BINARY: envBin },
      });
      assert.equal(fromAlias.outErr, null);
      assert.equal(fs.readFileSync(aliasHitFile, "utf8"), "alias");
    }
  } finally {
    tmp.cleanup();
  }
});

test("withMires default (useClient: auto) leaves plain Rust word_count() without use client while explicit useClient: true tags single-entry third-party hooks", async () => {
  const tmp = makeTempWorkspace("unplugin-next-use-client-auto-");
  try {
    const outDir = path.join(tmp.dir, "target", "mires");
    fs.mkdirSync(outDir, { recursive: true });
    const purePath = path.join(outDir, "word_count.mjs");
    const hookPath = path.join(outDir, "query_hooks.mjs");
    const rsFile = path.join(tmp.dir, "src", "lib.rs");
    fs.mkdirSync(path.dirname(rsFile), { recursive: true });
    fs.writeFileSync(rsFile, "pub fn word_count() {}\n", "utf8");
    fs.writeFileSync(
      purePath,
      "export function word_count(s) { return s.trim().split(/\\s+/).length; }\n",
      "utf8"
    );
    fs.writeFileSync(
      hookPath,
      'import { useQuery } from "@tanstack/react-query";\nexport function useItems() { return useQuery({ queryKey: ["items"] }); }\n',
      "utf8"
    );

    const pureReport = {
      schema_version: 1,
      package: "word_count",
      target: "word_count",
      profile: "dev",
      format: "esm",
      out_dir: outDir,
      program: purePath,
      source_map: null,
      dts: null,
      runtime_file: null,
      package_json: null,
      manifest_path: null,
      manifest: null,
      chunks: [],
      external_imports: [],
      dep_files: [rsFile],
      elapsed_secs: 0.01,
    };
    const hookReport = {
      ...pureReport,
      package: "query_hooks",
      target: "query_hooks",
      program: hookPath,
      external_imports: ["@tanstack/react-query"],
    };

    // 1. Default `withMires({}, { crateDir })` -> `useClient: "auto"`, passes `--use-client=auto`,
    //    and leaves pure-Rust `word_count()` WITHOUT `"use client";`.
    const defaultNextCfg = withMires(
      {},
      {
        crateDir: tmp.dir,
        projectRoot: tmp.dir,
        execBuild: async () => pureReport,
      }
    );
    const wpCfg = defaultNextCfg.webpack({ plugins: [] }, { dev: true, isServer: true, dir: tmp.dir });
    const wpPlugin = wpCfg.plugins[0];
    await wpPlugin.session.ensureBuilt();
    const loadedPure = await wpPlugin.session.loadModule(purePath);
    assert.ok(
      !loadedPure.code.includes('"use client"'),
      `default withMires() must leave word_count() as Server Component:\n${loadedPure.code}`
    );

    // 2. Turbopack loader with default `withMires()` passes `--use-client-default=auto` (yielding
    //    to Cargo.toml `use-client = true`) and leaves `word_count()` WITHOUT `"use client";`.
    const autoArgsLog = path.join(tmp.dir, "auto-args.json");
    const mockAutoBin = path.join(tmp.dir, "mock-auto.cjs");
    fs.writeFileSync(
      mockAutoBin,
      [
        'const fs = require("node:fs");',
        `fs.writeFileSync(${JSON.stringify(autoArgsLog)}, JSON.stringify(process.argv.slice(2)), "utf8");`,
        `process.stdout.write(${JSON.stringify(JSON.stringify(pureReport))});`,
      ].join("\n"),
      "utf8"
    );
    const turboAuto = getMiresTurbopackConfig({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      cargoMiresBin: [process.execPath, mockAutoBin],
    });
    const autoArgs = JSON.parse(fs.readFileSync(autoArgsLog, "utf8"));
    assert.ok(autoArgs.includes("--use-client-default=auto"), JSON.stringify(autoArgs));
    assert.ok(!autoArgs.includes("--use-client=auto"), JSON.stringify(autoArgs));
    const autoRule = turboAuto.rules["*.mires-entry.mjs"].loaders[0];
    assert.equal(autoRule.options.useClient, undefined);
    assert.equal(autoRule.options.useClientDefault, "auto");
    const autoLoader = require(
      path.isAbsolute(autoRule.loader) ? autoRule.loader : path.resolve(tmp.dir, autoRule.loader)
    );
    let turboPureCode = null;
    autoLoader.call(
      {
        resourcePath: path.resolve(tmp.dir, turboAuto.resolveAlias["virtual:mires"]),
        getOptions: () => autoRule.options,
        addDependency: () => {},
        addContextDependency: () => {},
        callback: (err, code) => {
          if (err) throw err;
          turboPureCode = code;
        },
      },
      '// mires-turbopack-sentinel:{"chunk":null}\n'
    );
    assert.ok(
      !turboPureCode.includes('"use client"'),
      `default Turbopack loader must leave word_count() without use client:\n${turboPureCode}`
    );

    // 2b. Explicit `useClient: false` overrides Cargo.toml via `--no-use-client` (no `--use-client-default`).
    const offArgs = buildCargoMiresArgs({ crateDir: tmp.dir, useClient: false }, "dev");
    assert.ok(offArgs.includes("--no-use-client"), JSON.stringify(offArgs));
    assert.ok(!offArgs.some((a) => a.startsWith("--use-client-default")), JSON.stringify(offArgs));

    // 2c. Default `withMires({}, { crateDir })` webpack session passes `--use-client-default=auto`
    //     (never overriding Cargo.toml `use-client = true`).
    let capturedDefaultWpArgs = null;
    const defaultWpNextCfg = withMires(
      {},
      {
        crateDir: tmp.dir,
        projectRoot: tmp.dir,
        execBuild: async ({ args }) => {
          capturedDefaultWpArgs = args;
          return pureReport;
        },
      }
    );
    const defaultWpCfg = defaultWpNextCfg.webpack({ plugins: [] }, { dev: true, isServer: true, dir: tmp.dir });
    await defaultWpCfg.plugins[0].session.ensureBuilt();
    assert.ok(
      capturedDefaultWpArgs.includes("--use-client-default=auto"),
      JSON.stringify(capturedDefaultWpArgs)
    );
    assert.ok(
      !capturedDefaultWpArgs.includes("--use-client=auto"),
      JSON.stringify(capturedDefaultWpArgs)
    );

    // 3. Explicit `useClient: true` passes bare `--use-client` and tags a single-entry
    //    third-party-hook crate (`@tanstack/react-query`) with `"use client";`.
    const alwaysArgsLog = path.join(tmp.dir, "always-args.json");
    const mockAlwaysBin = path.join(tmp.dir, "mock-always.cjs");
    fs.writeFileSync(
      mockAlwaysBin,
      [
        'const fs = require("node:fs");',
        `fs.writeFileSync(${JSON.stringify(alwaysArgsLog)}, JSON.stringify(process.argv.slice(2)), "utf8");`,
        `process.stdout.write(${JSON.stringify(JSON.stringify(hookReport))});`,
      ].join("\n"),
      "utf8"
    );
    const turboAlways = getMiresTurbopackConfig({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      useClient: true,
      cargoMiresBin: [process.execPath, mockAlwaysBin],
    });
    const alwaysArgs = JSON.parse(fs.readFileSync(alwaysArgsLog, "utf8"));
    assert.ok(alwaysArgs.includes("--use-client"), JSON.stringify(alwaysArgs));
    assert.ok(!alwaysArgs.includes("--use-client=auto"), JSON.stringify(alwaysArgs));
    const alwaysRule = turboAlways.rules["*.mires-entry.mjs"].loaders[0];
    let turboHookCode = null;
    autoLoader.call(
      {
        resourcePath: path.resolve(tmp.dir, turboAlways.resolveAlias["virtual:mires"]),
        getOptions: () => alwaysRule.options,
        addDependency: () => {},
        addContextDependency: () => {},
        callback: (err, code) => {
          if (err) throw err;
          turboHookCode = code;
        },
      },
      '// mires-turbopack-sentinel:{"chunk":null}\n'
    );
    assert.ok(
      turboHookCode.startsWith('"use client";\n'),
      `explicit useClient: true must tag single-entry third-party hook crate:\n${turboHookCode}`
    );
  } finally {
    tmp.cleanup();
  }
});

test("monorepo root react@18 never shadows app react@19 across Vite, Rollup, Webpack, esbuild, and Bun while crate-local node_modules still wins", async () => {
  const tmp = makeTempWorkspace("unplugin-monorepo-react-shadow-");
  try {
    const monoRoot = tmp.dir;
    const appDir = path.join(monoRoot, "app");
    const rustDir = path.join(monoRoot, "rust");
    const rootReactDir = path.join(monoRoot, "node_modules", "react");
    const appReactDir = path.join(appDir, "node_modules", "react");
    const rustLocalPkgDir = path.join(rustDir, "node_modules", "crate-local-pkg");
    for (const d of [rootReactDir, appReactDir, rustLocalPkgDir]) {
      fs.mkdirSync(d, { recursive: true });
    }

    const rootReactEntry = path.join(rootReactDir, "index.js");
    const appReactEntry = path.join(appReactDir, "index.js");
    const rustLocalPkgEntry = path.join(rustLocalPkgDir, "index.js");

    fs.writeFileSync(
      path.join(rootReactDir, "package.json"),
      JSON.stringify({ name: "react", version: "18.3.1", main: "index.js" }),
      "utf8"
    );
    fs.writeFileSync(rootReactEntry, 'module.exports = { version: "18.3.1" };\n', "utf8");

    fs.writeFileSync(
      path.join(appReactDir, "package.json"),
      JSON.stringify({ name: "react", version: "19.1.0", main: "index.js" }),
      "utf8"
    );
    fs.writeFileSync(appReactEntry, 'module.exports = { version: "19.1.0" };\n', "utf8");

    fs.writeFileSync(
      path.join(rustLocalPkgDir, "package.json"),
      JSON.stringify({ name: "crate-local-pkg", version: "1.0.0", main: "index.js" }),
      "utf8"
    );
    fs.writeFileSync(rustLocalPkgEntry, 'module.exports = { local: true };\n', "utf8");

    const fx = writeFixtureArtifacts(rustDir, { withReactImport: true });
    const emittedImporter = fx.programPath;

    // Helper simulating Node's ancestor node_modules lookup from a given directory/importer.
    const resolveFromAncestors = (specifier, fromDir) => {
      let cur = path.resolve(fromDir);
      while (true) {
        const candidate = path.join(cur, "node_modules", specifier, "index.js");
        if (fs.existsSync(candidate)) {
          return fs.realpathSync(candidate);
        }
        const parent = path.dirname(cur);
        if (parent === cur) return null;
        cur = parent;
      }
    };

    const expectedAppReact = fs.realpathSync(appReactEntry);
    const expectedCrateLocal = fs.realpathSync(rustLocalPkgEntry);

    // Sanity check: naive ancestor resolution from `rustDir` WOULD hit stale root `react@18`!
    assert.equal(
      resolveFromAncestors("react", path.dirname(emittedImporter)),
      fs.realpathSync(rootReactEntry)
    );

    const commonOpts = {
      crateDir: rustDir,
      projectRoot: appDir,
      daemon: false,
      execBuild: async () => fx.report,
      execBuildSync: () => fx.report,
    };

    // 1. Vite
    const vite = miresVitePlugin(commonOpts);
    vite.configResolved({ command: "build", root: appDir, plugins: [] });
    await vite.buildStart();
    const viteCtx = {
      async resolve(spec, importer) {
        const hit = resolveFromAncestors(spec, path.dirname(importer));
        return hit ? { id: hit } : null;
      },
    };
    const viteReact = await vite.resolveId.call(viteCtx, "react", emittedImporter);
    const viteLocal = await vite.resolveId.call(viteCtx, "crate-local-pkg", emittedImporter);
    assert.equal(viteReact?.id, expectedAppReact, "Vite must resolve app react@19");
    assert.equal(viteLocal?.id, expectedCrateLocal, "Vite must preserve crate-local pkg");

    // 2. Rollup
    const rollup = miresRollupPlugin(commonOpts);
    await rollup.buildStart.call({});
    const rollupReact = await rollup.resolveId.call(viteCtx, "react", emittedImporter);
    const rollupLocal = await rollup.resolveId.call(viteCtx, "crate-local-pkg", emittedImporter);
    assert.equal(rollupReact?.id, expectedAppReact, "Rollup must resolve app react@19");
    assert.equal(rollupLocal?.id, expectedCrateLocal, "Rollup must preserve crate-local pkg");

    // 3. Webpack
    const wp = new MiresWebpackPlugin(commonOpts);
    let beforeResolveTap = null;
    const nmf = {
      hooks: {
        beforeResolve: { tapPromise: (_n, fn) => { beforeResolveTap = fn; } },
        afterResolve: { tap: () => {} },
      },
    };
    wp.apply({
      context: appDir,
      options: { mode: "production" },
      hooks: {
        beforeCompile: { tapPromise: async (_n, fn) => { await fn(); } },
        normalModuleFactory: { tap: (_n, fn) => fn(nmf) },
      },
    });
    await wp.session.ensureBuilt();
    const wpReactData = { request: "react", context: path.dirname(emittedImporter), contextInfo: { issuer: emittedImporter } };
    await beforeResolveTap(wpReactData);
    assert.equal(
      resolveFromAncestors("react", wpReactData.context),
      expectedAppReact,
      "Webpack must re-anchor react to appDir (react@19)"
    );
    const wpLocalData = { request: "crate-local-pkg", context: path.dirname(emittedImporter), contextInfo: { issuer: emittedImporter } };
    await beforeResolveTap(wpLocalData);
    assert.equal(
      resolveFromAncestors("crate-local-pkg", wpLocalData.context),
      expectedCrateLocal,
      "Webpack must preserve crate-local pkg"
    );

    // 4. esbuild
    const esbuild = miresEsbuildPlugin(commonOpts);
    let esbuildStart = null;
    let esbuildResolve = null;
    esbuild.setup({
      initialOptions: { absWorkingDir: appDir },
      onStart: (fn) => { esbuildStart = fn; },
      onResolve: (_filter, fn) => { esbuildResolve = fn; },
      onLoad: () => {},
      async resolve(spec, opts) {
        const hit = resolveFromAncestors(spec, opts.resolveDir);
        return hit ? { path: hit } : { errors: [{ text: "not found" }] };
      },
    });
    await esbuildStart();
    const esbuildReact = await esbuildResolve({
      path: "react",
      importer: emittedImporter,
      resolveDir: path.dirname(emittedImporter),
      kind: "import-statement",
    });
    const esbuildLocal = await esbuildResolve({
      path: "crate-local-pkg",
      importer: emittedImporter,
      resolveDir: path.dirname(emittedImporter),
      kind: "import-statement",
    });
    assert.equal(esbuildReact?.path, expectedAppReact, "esbuild must resolve app react@19 (not root react@18)");
    assert.equal(esbuildLocal?.path, expectedCrateLocal, "esbuild must preserve crate-local pkg");

    // 5. Bun
    const bun = miresBunPlugin(commonOpts);
    let bunStart = null;
    const bunResolvers = [];
    bun.setup({
      config: { root: appDir },
      onStart: (fn) => { bunStart = fn; },
      onResolve: (opts, fn) => { bunResolvers.push({ opts, fn }); },
      onLoad: () => {},
    });
    await bunStart();
    const bareResolver = bunResolvers.find((r) => r.opts.filter.test("react") && !r.opts.filter.test("./x"));
    const bunReact = bareResolver.fn({ path: "react", importer: emittedImporter });
    const bunLocal = bareResolver.fn({ path: "crate-local-pkg", importer: emittedImporter });
    assert.equal(
      bunReact ? fs.realpathSync(bunReact.path) : null,
      expectedAppReact,
      "Bun must resolve app react@19 (not root react@18)"
    );
    assert.equal(
      bunLocal ? fs.realpathSync(bunLocal.path) : null,
      expectedCrateLocal,
      "Bun must preserve crate-local pkg"
    );
  } finally {
    tmp.cleanup();
  }
});

test("webpack plugin resolves dependency hoisted beside an out-of-app crate without clobbering context", async () => {
  const tmp = makeTempWorkspace("unplugin-webpack-hoisted-beside-");
  try {
    const appDir = path.join(tmp.dir, "apps", "web");
    const externalZone = path.join(tmp.dir, "external-zone");
    const crateDir = path.join(externalZone, "crates", "widget");
    const hoistedPkgDir = path.join(externalZone, "node_modules", "hoisted-beside");
    const appReactDir = path.join(appDir, "node_modules", "react");
    for (const d of [appDir, crateDir, hoistedPkgDir, appReactDir]) {
      fs.mkdirSync(d, { recursive: true });
    }
    const hoistedEntry = path.join(hoistedPkgDir, "index.js");
    const appReactEntry = path.join(appReactDir, "index.js");
    fs.writeFileSync(
      path.join(hoistedPkgDir, "package.json"),
      JSON.stringify({ name: "hoisted-beside", main: "index.js" }),
      "utf8"
    );
    fs.writeFileSync(hoistedEntry, "module.exports = { hoisted: true };\n", "utf8");
    fs.writeFileSync(
      path.join(appReactDir, "package.json"),
      JSON.stringify({ name: "react", version: "19.1.0", main: "index.js" }),
      "utf8"
    );
    fs.writeFileSync(appReactEntry, 'module.exports = { version: "19.1.0" };\n', "utf8");

    const fx = writeFixtureArtifacts(crateDir, { withReactImport: true });
    const emittedImporter = fx.programPath;

    assert.equal(canResolveBareFromDir("hoisted-beside", path.dirname(emittedImporter)), true);
    assert.equal(canResolveBareFromDir("hoisted-beside", appDir), false);
    assert.equal(canResolveBareFromDir("react", appDir), true);

    const wp = new MiresWebpackPlugin({
      crateDir,
      projectRoot: appDir,
      daemon: false,
      execBuild: async () => fx.report,
      execBuildSync: () => fx.report,
    });
    let beforeResolveTap = null;
    const nmf = {
      hooks: {
        beforeResolve: { tapPromise: (_n, fn) => { beforeResolveTap = fn; } },
        afterResolve: { tap: () => {} },
      },
    };
    wp.apply({
      context: appDir,
      options: { mode: "production" },
      hooks: {
        beforeCompile: { tapPromise: async (_n, fn) => { await fn(); } },
        normalModuleFactory: { tap: (_n, fn) => fn(nmf) },
      },
    });
    await wp.session.ensureBuilt();

    const issuerDir = path.dirname(emittedImporter);
    const hoistedData = {
      request: "hoisted-beside",
      context: issuerDir,
      contextInfo: { issuer: emittedImporter },
    };
    await beforeResolveTap(hoistedData);
    assert.equal(
      hoistedData.context,
      issuerDir,
      "Webpack must preserve issuer context for dependency hoisted beside out-of-app crate"
    );

    const appReactData = {
      request: "react",
      context: issuerDir,
      contextInfo: { issuer: emittedImporter },
    };
    await beforeResolveTap(appReactData);
    assert.equal(
      appReactData.context,
      appDir,
      "Webpack must still re-anchor app-installed react to projectRoot"
    );

    const aliasData = {
      request: "@/components/Card",
      context: issuerDir,
      contextInfo: { issuer: emittedImporter },
    };
    await beforeResolveTap(aliasData);
    assert.equal(
      aliasData.context,
      appDir,
      "Webpack must still re-anchor non-node_modules app path aliases to projectRoot"
    );
  } finally {
    tmp.cleanup();
  }
});

test("runCargoMiresBuild, runCargoMiresBuildSync, and turbopack-loader forward linker stderr warnings on success without cargo progress spam", async () => {
  const tmp = makeTempWorkspace("unplugin-forward-warnings-");
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const stderrSample = [
      "   Compiling demo v0.1.0 (/tmp/demo)",
      "warning: mires: RSC auto-split left export(s) (`useStore`) with non-React external import(s) (`zustand`) in the server barrel",
      "  = note: annotate with `#[js_export(client)]` if needed",
      "    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.42s",
      "",
    ].join("\n");

    const extracted = extractBuildWarnings(stderrSample);
    assert.equal(extracted.length, 1);
    assert.ok(extracted[0].includes("RSC auto-split left export(s)"));
    assert.ok(extracted[0].includes("= note: annotate with"));
    assert.ok(!extracted[0].includes("Compiling"));
    assert.ok(!extracted[0].includes("Finished"));

    const mockBin = path.join(tmp.dir, "mock-warn-cli.cjs");
    fs.writeFileSync(
      mockBin,
      [
        `process.stderr.write(${JSON.stringify(stderrSample)});`,
        `process.stdout.write(${JSON.stringify(JSON.stringify(fx.report))});`,
      ].join("\n"),
      "utf8"
    );

    const captured = [];
    const origWarn = console.warn;
    console.warn = (...args) => {
      captured.push(args.join(" "));
    };
    try {
      await runCargoMiresBuild({
        crateDir: tmp.dir,
        cargoMiresBin: [process.execPath, mockBin],
      });
      assert.equal(captured.length, 1, `expected 1 async warning, got ${JSON.stringify(captured)}`);
      assert.ok(captured[0].includes("RSC auto-split left export(s)"));

      captured.length = 0;
      runCargoMiresBuildSync({
        crateDir: tmp.dir,
        cargoMiresBin: [process.execPath, mockBin],
      });
      assert.equal(captured.length, 1, `expected 1 sync warning, got ${JSON.stringify(captured)}`);
      assert.ok(captured[0].includes("RSC auto-split left export(s)"));

      captured.length = 0;
      const turboLoader = require(path.join(__dirname, "turbopack-loader.cjs"));
      turboLoader.call(
        {
          resourcePath: fx.programPath,
          getOptions: () => ({
            crateDir: tmp.dir,
            projectRoot: tmp.dir,
            cargoMiresBin: [process.execPath, mockBin],
            cacheFile: path.join(tmp.dir, "warn-cache.json"),
          }),
          addDependency: () => {},
          addContextDependency: () => {},
          callback: (err) => {
            if (err) throw err;
          },
        },
        '// mires-turbopack-sentinel:{"chunk":null}\n'
      );
      assert.equal(captured.length, 1, `expected 1 turbopack warning, got ${JSON.stringify(captured)}`);
      assert.ok(captured[0].includes("RSC auto-split left export(s)"));
    } finally {
      console.warn = origWarn;
    }
  } finally {
    tmp.cleanup();
  }
});

test("unknown --use-client-default CLI failure surfaces actionable upgrade hint in core and turbopack-loader", async () => {
  const tmp = makeTempWorkspace("unplugin-cli-version-hint-");
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const oldCliStderr = "error: unknown option `--use-client-default=auto` for `build`\n";
    const unexpectedArgStderr = "error: unexpected argument '--use-client-default' found\n";

    // 1. Direct `formatCargoBuildError` appends upgrade hint for both unknown/unexpected forms,
    //    and omits it for ordinary Rust compile errors.
    const formattedUnknown = formatCargoBuildError("`cargo-mires build`", "exit code 2", oldCliStderr);
    assert.match(formattedUnknown, /older than `unplugin-mires`/);
    assert.match(formattedUnknown, /@mires\/cli@latest/);
    assert.match(formattedUnknown, /cargo-mires setup|cargo mires setup/);

    const formattedUnexpected = formatCargoBuildError("`cargo-mires build`", "exit code 2", unexpectedArgStderr);
    assert.match(formattedUnexpected, /older than `unplugin-mires`/);

    const normalRustErr = formatCargoBuildError(
      "`cargo-mires build`",
      "exit code 101",
      "error[E0425]: cannot find value `x` in this scope\n --> src/lib.rs:3:5\n"
    );
    assert.ok(!normalRustErr.includes("older than `unplugin-mires`"));

    // 2. `runCargoMiresBuild` (async), `runCargoMiresBuildSync` (sync), and `turbopack-loader.cjs`
    //    all surface the upgrade hint when an older `cargo-mires` rejects `--use-client-default`.
    const mockOldCli = path.join(tmp.dir, "mock-old-022-cli.cjs");
    fs.writeFileSync(
      mockOldCli,
      `process.stderr.write(${JSON.stringify(oldCliStderr)});\nprocess.exit(2);\n`,
      "utf8"
    );

    await assert.rejects(
      () =>
        runCargoMiresBuild({
          crateDir: tmp.dir,
          useClientDefault: "auto",
          cargoMiresBin: [process.execPath, mockOldCli],
        }),
      (err) => {
        assert.match(err.message, /--use-client-default/);
        assert.match(err.message, /older than `unplugin-mires`/);
        assert.match(err.message, /@mires\/cli@latest/);
        return true;
      }
    );

    assert.throws(
      () =>
        runCargoMiresBuildSync({
          crateDir: tmp.dir,
          useClientDefault: "auto",
          cargoMiresBin: [process.execPath, mockOldCli],
        }),
      (err) => {
        assert.match(err.message, /--use-client-default/);
        assert.match(err.message, /older than `unplugin-mires`/);
        assert.match(err.message, /@mires\/cli@latest/);
        return true;
      }
    );

    const turboLoader = require(path.join(__dirname, "turbopack-loader.cjs"));
    assert.throws(
      () =>
        turboLoader.call(
          {
            resourcePath: fx.programPath,
            getOptions: () => ({
              crateDir: tmp.dir,
              projectRoot: tmp.dir,
              useClientDefault: "auto",
              cargoMiresBin: [process.execPath, mockOldCli],
              cacheFile: path.join(tmp.dir, "old-cli-cache.json"),
            }),
            addDependency: () => {},
            addContextDependency: () => {},
            callback: () => {},
          },
          '// mires-turbopack-sentinel:{"chunk":null}\n'
        ),
      (err) => {
        assert.match(err.message, /--use-client-default/);
        assert.match(err.message, /older than `unplugin-mires`/);
        assert.match(err.message, /@mires\/cli@latest/);
        return true;
      }
    );
  } finally {
    tmp.cleanup();
  }
});

test("createMiresBuildSession with trackDepSnapshots: false skips eager dep_files walks while lazily computing snapshots on demand", async () => {
  const tmp = makeTempWorkspace("lazy-dep-snapshot-");
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const nestedDir = path.join(fx.srcDir, "nested");
    fs.mkdirSync(nestedDir, { recursive: true });
    fs.writeFileSync(path.join(nestedDir, "mod.rs"), "pub fn x() -> i32 { 1 }\n", "utf8");

    const walkedDirs = [];
    const origReaddirSync = fs.readdirSync;
    fs.readdirSync = function spiedReaddirSync(targetPath, ...rest) {
      if (typeof targetPath === "string") {
        walkedDirs.push(path.resolve(targetPath));
      }
      return origReaddirSync.call(this, targetPath, ...rest);
    };

    try {
      const lazySession = createMiresBuildSession(
        {
          crateDir: tmp.dir,
          projectRoot: tmp.dir,
          execBuild: async () => fx.report,
        },
        {
          label: "test-lazy",
          trackDepSnapshots: false,
        }
      );
      await lazySession.build();

      // Eager directory walk of `src/` and `src/nested/` must NOT happen during build().
      assert.ok(
        !walkedDirs.includes(path.resolve(fx.srcDir)),
        `expected trackDepSnapshots: false to skip walking src/, saw: ${JSON.stringify(walkedDirs)}`
      );
      assert.ok(
        !walkedDirs.includes(path.resolve(nestedDir)),
        "expected trackDepSnapshots: false to skip walking nested Rust dirs"
      );

      // Calling getDepSnapshot() computes the snapshot lazily on demand.
      const snap = lazySession.getDepSnapshot();
      assert.ok(snap && typeof snap === "object");
      assert.ok(walkedDirs.includes(path.resolve(fx.srcDir)));
      assert.ok(path.resolve(fx.rsFile) in snap.files);

      // Default session (trackDepSnapshots omitted -> true) still snapshots eagerly at build time.
      walkedDirs.length = 0;
      const eagerSession = createMiresBuildSession({
        crateDir: tmp.dir,
        projectRoot: tmp.dir,
        execBuild: async () => fx.report,
      });
      await eagerSession.build();
      assert.ok(walkedDirs.includes(path.resolve(fx.srcDir)));
      assert.equal(eagerSession.hasTrackedInputsChanged(), false);
      fs.writeFileSync(fx.rsFile, "// changed rust input\n", "utf8");
      assert.equal(eagerSession.hasTrackedInputsChanged(), true);
    } finally {
      fs.readdirSync = origReaddirSync;
    }
  } finally {
    tmp.cleanup();
  }
});

test("createReactRefreshTargetCache caches by (filePath, mtimeMs, size), invalidates on change, and bounds entries", () => {
  const tmp = makeTempWorkspace("refresh-target-cache-");
  try {
    const fileA = path.join(tmp.dir, "a.mjs");
    const fileB = path.join(tmp.dir, "b.mjs");
    const fileC = path.join(tmp.dir, "c.mjs");

    fs.writeFileSync(fileA, "export function Alpha() { return null; }\n", "utf8");
    fs.writeFileSync(fileB, "export function beta() { return 1; }\n", "utf8");
    fs.writeFileSync(fileC, "function c___mires_component$h1234567890abcdef() { return null; }\n", "utf8");

    let inspectCalls = 0;
    const cache = createReactRefreshTargetCache({
      maxEntries: 2,
      inspect(code) {
        inspectCalls += 1;
        return inspectReactRefreshTargets(code);
      },
    });

    // 1. First inspectFile misses and parses once.
    const hitA1 = cache.inspectFile(fileA);
    assert.equal(inspectCalls, 1);
    assert.equal(hitA1.targets.hasTargets, true);
    assert.deepEqual(hitA1.targets.components, [{ localName: "Alpha", exportName: "Alpha" }]);
    assert.equal(hitA1.rawCode, "export function Alpha() { return null; }\n");

    // 2. Repeated inspectFile, getMatching, and inspectLoaded hit cache with ZERO extra inspect calls.
    const hitA2 = cache.inspectFile(fileA);
    assert.equal(inspectCalls, 1);
    assert.strictEqual(hitA2, hitA1);

    const matchedA = cache.getMatching(fileA);
    assert.strictEqual(matchedA, hitA1);

    const loadedTargets = cache.inspectLoaded(fileA, hitA1.rawCode);
    assert.equal(inspectCalls, 1);
    assert.strictEqual(loadedTargets, hitA1.targets);

    // 3. Changing file size (or mtimeMs) invalidates cache automatically and re-parses.
    fs.writeFileSync(fileA, "export function plainUtil(x) { return x + 1; }\n", "utf8");
    const hitA3 = cache.inspectFile(fileA);
    assert.equal(inspectCalls, 2);
    assert.equal(hitA3.targets.hasTargets, false);

    // Same-size file edit with bumped mtimeMs also invalidates cleanly.
    const prevStat = fs.statSync(fileA);
    const bumpedTime = new Date(prevStat.mtimeMs + 5000);
    fs.writeFileSync(fileA, "export function CardComp(x)  { return x + 1; }\n", "utf8");
    fs.utimesSync(fileA, bumpedTime, bumpedTime);
    const hitA4 = cache.inspectFile(fileA);
    assert.equal(inspectCalls, 3);
    assert.equal(hitA4.targets.hasTargets, true);
    assert.deepEqual(hitA4.targets.components, [{ localName: "CardComp", exportName: "CardComp" }]);

    // 4. Bounded LRU eviction (maxEntries: 2): fill A, B; touch A; add C -> evicts B, keeps A & C.
    cache.inspectFile(fileB);
    assert.equal(inspectCalls, 4);
    assert.equal(cache.size, 2);

    cache.getMatching(fileA); // refresh A recency
    const hitC = cache.inspectFile(fileC);
    assert.equal(inspectCalls, 5);
    assert.equal(cache.size, 2);
    assert.equal(hitC.targets.hasTargets, true);
    assert.deepEqual(hitC.targets.componentFactories, [
      "c___mires_component$h1234567890abcdef",
    ]);

    // A is still cached; B was evicted.
    assert.ok(cache.getMatching(fileA) !== null);
    assert.equal(cache.getMatching(fileB), null);

    // 5. Explicit invalidate & clear work cleanly.
    cache.invalidate(fileA);
    assert.equal(cache.getMatching(fileA), null);
    cache.clear();
    assert.equal(cache.size, 0);
  } finally {
    tmp.cleanup();
  }
});

test("DEFAULT_DEBOUNCE_MS is 15ms and Vite plugin coalesces rapid edits quickly and forwards devEsm faithfully", async () => {
  assert.equal(DEFAULT_DEBOUNCE_MS, 15);

  const tmp = makeTempWorkspace("vite-debounce-devesm-");
  try {
    const fx = writeFixtureArtifacts(tmp.dir);
    const recordedInvocations = [];

    // 1. Default debounce (no explicit debounceMs): coalesces rapid burst and triggers rebuild within ~15ms.
    const defaultPlugin = miresVitePlugin({
      crateDir: tmp.dir,
      execBuild: async (inv) => {
        recordedInvocations.push({ profile: inv.profile, args: [...inv.args] });
        return fx.report;
      },
    });
    const mock = createMockViteServer(fx);
    defaultPlugin.configResolved({ command: "serve", root: tmp.dir });
    defaultPlugin.configureServer(mock.server);
    await defaultPlugin.buildStart.call({});
    assert.equal(recordedInvocations.length, 1);
    // Omitted devEsm passes neither --dev-esm nor --no-dev-esm (preserving Cargo.toml metadata and CI E2E).
    assert.ok(!recordedInvocations[0].args.includes("--dev-esm"));
    assert.ok(!recordedInvocations[0].args.includes("--no-dev-esm"));

    const t0 = Date.now();
    mock.watcher.emit("change", fx.rsFile);
    mock.watcher.emit("change", fx.cargoToml);
    await new Promise((r) => setTimeout(r, 65));
    const elapsed = Date.now() - t0;
    assert.equal(
      recordedInvocations.length,
      2,
      `expected 15ms default debounce to coalesce and fire well under 65ms (elapsed=${elapsed}ms)`
    );
    mock.httpServer.emit("close");

    // 2. Explicit devEsm: true and devEsm: false forward --dev-esm / --no-dev-esm cleanly.
    const devEsmArgs = [];
    const devEsmOn = miresVitePlugin({
      crateDir: tmp.dir,
      devEsm: true,
      execBuild: async (inv) => {
        devEsmArgs.push({ profile: inv.profile, args: [...inv.args] });
        return fx.report;
      },
    });
    devEsmOn.configResolved({ command: "serve", root: tmp.dir });
    await devEsmOn.buildStart.call({});
    devEsmOn.configResolved({ command: "build", root: tmp.dir });
    await devEsmOn.buildStart.call({});
    assert.equal(devEsmArgs[0].profile, "dev");
    assert.ok(devEsmArgs[0].args.includes("--dev-esm"));
    assert.equal(devEsmArgs[1].profile, "release-speed");

    const devEsmOffArgs = [];
    const devEsmOff = miresVitePlugin({
      crateDir: tmp.dir,
      devEsm: false,
      execBuild: async (inv) => {
        devEsmOffArgs.push([...inv.args]);
        return fx.report;
      },
    });
    devEsmOff.configResolved({ command: "serve", root: tmp.dir });
    await devEsmOff.buildStart.call({});
    assert.ok(devEsmOffArgs[0].includes("--no-dev-esm"));
  } finally {
    tmp.cleanup();
  }
});

test("Cargo.toml use-client = false (report.use_client = 'off') suppresses use client in core loadModule and turbopack-loader", async () => {
  const tmp = makeTempWorkspace("use-client-off-");
  try {
    const srcDir = path.join(tmp.dir, "src");
    const outDir = path.join(tmp.dir, "target", "mires");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(outDir, { recursive: true });

    const rsFile = path.join(srcDir, "lib.rs");
    fs.writeFileSync(rsFile, "pub fn Counter() {}\n", "utf8");
    const programPath = path.join(outDir, "app.mjs");
    const reactModuleCode =
      'import { createElement } from "react";\nexport function Counter() { return createElement("div", null, "hi"); }\n';
    fs.writeFileSync(programPath, reactModuleCode, "utf8");

    const report = {
      program: programPath,
      exports: ["Counter"],
      entries: {},
      dep_files: [rsFile],
      use_client: "off",
    };

    // 1. Core `createMiresBuildSession` / `loadModule` (used by Webpack/Vite/Rollup/esbuild/Bun):
    //    even with `useClientDefault: "auto"`, `report.use_client = "off"` must NOT prepend `"use client";`.
    const sessionAutoDefault = createMiresBuildSession({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      useClientDefault: "auto",
      execBuild: async () => report,
    });
    await sessionAutoDefault.ensureBuilt();
    const loadedOff = await sessionAutoDefault.loadModule(programPath);
    assert.ok(
      !loadedOff.code.includes('"use client"'),
      `expected Cargo.toml use-client=false (report.use_client="off") to suppress use client:\n${loadedOff.code}`
    );

    // Explicit `useClient: true` option still overrides `report.use_client = "off"`.
    const sessionExplicitTrue = createMiresBuildSession({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      useClient: true,
      execBuild: async () => report,
    });
    await sessionExplicitTrue.ensureBuilt();
    const loadedExplicit = await sessionExplicitTrue.loadModule(programPath);
    assert.ok(
      loadedExplicit.code.startsWith('"use client";\n'),
      `explicit useClient: true must override report.use_client="off":\n${loadedExplicit.code}`
    );

    // 2. Next.js Turbopack (`getMiresTurbopackConfig` + `turbopack-loader.cjs`), including dev fallback on error:
    const mockBin = path.join(tmp.dir, "mock-cargo-mires.mjs");
    const failFlag = path.join(tmp.dir, "should-fail");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const failFlag = ${JSON.stringify(failFlag)};`,
        `const report = ${JSON.stringify(report)};`,
        "if (fs.existsSync(failFlag)) { process.stderr.write('error[E0308]: mismatched types\\n'); process.exit(1); }",
        "process.stdout.write(JSON.stringify(report));",
      ].join("\n"),
      "utf8"
    );

    const turboCfg = getMiresTurbopackConfig({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      cargoMiresBin: [process.execPath, mockBin],
    });
    const entrySentinelAbs = path.resolve(tmp.dir, turboCfg.resolveAlias["virtual:mires"]);
    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoader = require(
      path.isAbsolute(ruleLoader.loader)
        ? ruleLoader.loader
        : path.resolve(tmp.dir, ruleLoader.loader)
    );

    let loadedTurbo = null;
    turboLoader.call(
      {
        resourcePath: entrySentinelAbs,
        getOptions: () => ruleLoader.options,
        addDependency: () => {},
        addContextDependency: () => {},
        callback: (err, code) => {
          if (err) throw err;
          loadedTurbo = code;
        },
      },
      fs.readFileSync(entrySentinelAbs, "utf8")
    );
    assert.ok(
      !loadedTurbo.includes('"use client"'),
      `turbopack-loader must honor report.use_client="off":\n${loadedTurbo}`
    );

    // Trigger dev compile error fallback and verify fallback code ALSO respects `prevGoodReport.use_client = "off"`.
    const nextMtime = new Date(Date.now() + 2000);
    fs.writeFileSync(failFlag, "1", "utf8");
    fs.writeFileSync(rsFile, "pub fn Counter() { broken }\n", "utf8");
    fs.utimesSync(rsFile, nextMtime, nextMtime);
    let emittedErr = null;
    let fallbackTurbo = null;
    turboLoader.call(
      {
        resourcePath: entrySentinelAbs,
        mode: "development",
        getOptions: () => ruleLoader.options,
        addDependency: () => {},
        addContextDependency: () => {},
        emitError: (e) => {
          emittedErr = e;
        },
        callback: (err, code) => {
          if (err) throw err;
          fallbackTurbo = code;
        },
      },
      fs.readFileSync(entrySentinelAbs, "utf8")
    );
    assert.ok(emittedErr instanceof Error, "expected emitError on failed rebuild");
    assert.ok(
      typeof fallbackTurbo === "string" && !fallbackTurbo.includes('"use client"'),
      `turbopack-loader dev fallback must honor prevGoodReport.use_client="off":\n${fallbackTurbo}`
    );
  } finally {
    tmp.cleanup();
  }
});

test("Next.js Webpack and Turbopack keep secondary server/ssr chunks and dev error fallback off use-client", async () => {
  const tmp = makeTempWorkspace("next-chunks-fallback-");
  try {
    const outDir = path.join(tmp.dir, "out");
    const partsDir = path.join(outDir, "app.parts");
    fs.mkdirSync(partsDir, { recursive: true });
    const rsFile = path.join(tmp.dir, "lib.rs");
    fs.writeFileSync(rsFile, "pub fn server_fn() -> i32 { 1 }\n", "utf8");

    const primaryPath = path.join(outDir, "app.mjs");
    const ssrPath = path.join(outDir, "ssr.mjs");
    const logicPath = path.join(outDir, "logic.mjs");
    const clientPath = path.join(outDir, "app.client.mjs");
    const partPath = path.join(partsDir, "p0.mjs");
    fs.writeFileSync(primaryPath, "export function serverEntry() { return 1; }\n", "utf8");
    fs.writeFileSync(
      ssrPath,
      'import { useState } from "react";\nexport function renderSsr() { return useState; }\n',
      "utf8"
    );
    fs.writeFileSync(logicPath, "export function compute() { return 42; }\n", "utf8");
    fs.writeFileSync(
      clientPath,
      '"use client";\nimport { useState } from "react";\nexport function Widget() { return useState(0); }\n',
      "utf8"
    );
    fs.writeFileSync(
      partPath,
      'import { useState } from "react";\nexport function internalPart() { return useState; }\n',
      "utf8"
    );

    const makeReport = (useClientMode) => ({
      program: primaryPath,
      source_map: null,
      runtime_file: null,
      out_dir: outDir,
      use_client: useClientMode,
      dep_files: [rsFile],
      entries: {
        ssr: ssrPath,
        logic: logicPath,
        "app.client": clientPath,
      },
      chunks: [
        { name: "ssr", kind: "entry", path: ssrPath, source_map: null },
        { name: "logic", kind: "entry", path: logicPath, source_map: null },
        { name: "app.client", kind: "shared", path: clientPath, source_map: null },
      ],
    });

    // 1. Even under `useClient: true` / `use_client: "always"`, when a separate client chunk
    //    (`app.client`) is present, primary server entry, secondary server chunks (`logic`),
    //    `ssr` chunks, and `.parts/*.mjs` internal dev-ESM files MUST NOT be force-tagged `"use client"`.
    const sessionAlways = createMiresBuildSession({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      useClient: true,
      execBuild: async () => makeReport("always"),
    });
    await sessionAlways.ensureBuilt();

    for (const [label, filePath] of [
      ["primary server entry", primaryPath],
      ["ssr", ssrPath],
      ["logic", logicPath],
      ["internal part", partPath],
    ]) {
      const loaded = await sessionAlways.loadModule(filePath);
      assert.ok(
        !loaded.code.startsWith('"use client"'),
        `Webpack/core must not tag ${label} as "use client":\n${loaded.code}`
      );
    }
    const loadedClient = await sessionAlways.loadModule(clientPath);
    assert.ok(
      loadedClient.code.startsWith('"use client"'),
      `client chunk must retain "use client":\n${loadedClient.code}`
    );

    // 2. Under `useClient: "auto"` with a server primary entry, Turbopack must keep primary, `ssr`,
    //    and `logic` off `"use client"`, AND a dev compile-error fallback must NOT flip primary to `"use client"`.
    const autoReport = makeReport("auto");
    const mockBin = path.join(tmp.dir, "mock-cargo-mires.mjs");
    const failFlag = path.join(tmp.dir, "should-fail");
    fs.writeFileSync(
      mockBin,
      [
        'import fs from "node:fs";',
        `const failFlag = ${JSON.stringify(failFlag)};`,
        `const report = ${JSON.stringify(autoReport)};`,
        "if (fs.existsSync(failFlag)) { process.stderr.write('error[E0308]: broken\\n'); process.exit(1); }",
        "process.stdout.write(JSON.stringify(report));",
      ].join("\n"),
      "utf8"
    );

    const turboCfg = getMiresTurbopackConfig({
      projectRoot: tmp.dir,
      crateDir: tmp.dir,
      useClient: "auto",
      chunks: ["ssr", "logic"],
      cargoMiresBin: [process.execPath, mockBin],
    });
    const ruleLoader = turboCfg.rules["*.mires-entry.mjs"].loaders[0];
    const turboLoader = require(
      path.isAbsolute(ruleLoader.loader)
        ? ruleLoader.loader
        : path.resolve(tmp.dir, ruleLoader.loader)
    );
    const runTurbo = (aliasKey, mode = "development") => {
      const sentinelAbs = path.resolve(tmp.dir, turboCfg.resolveAlias[aliasKey]);
      let out = null;
      let emittedErr = null;
      turboLoader.call(
        {
          resourcePath: sentinelAbs,
          mode,
          getOptions: () => ruleLoader.options,
          addDependency: () => {},
          addContextDependency: () => {},
          emitError: (e) => {
            emittedErr = e;
          },
          callback: (err, code) => {
            if (err) throw err;
            out = code;
          },
        },
        fs.readFileSync(sentinelAbs, "utf8")
      );
      return { code: out, emittedErr };
    };

    for (const aliasKey of ["virtual:mires", "virtual:mires/ssr", "virtual:mires/logic"]) {
      const res = runTurbo(aliasKey);
      assert.equal(res.emittedErr, null);
      assert.ok(
        !res.code.startsWith('"use client"'),
        `Turbopack must not tag ${aliasKey} as "use client":\n${res.code}`
      );
    }

    // Trigger dev compile error fallback on primary server module: must remain server (no "use client").
    const nextMtime = new Date(Date.now() + 2000);
    fs.writeFileSync(failFlag, "1", "utf8");
    fs.writeFileSync(rsFile, "pub fn server_fn() -> i32 { broken }\n", "utf8");
    fs.utimesSync(rsFile, nextMtime, nextMtime);
    const fb = runTurbo("virtual:mires");
    assert.ok(fb.emittedErr instanceof Error, "expected emitError on failed rebuild");
    assert.ok(
      typeof fb.code === "string" && !fb.code.startsWith('"use client"'),
      `Turbopack dev fallback must keep primary server module off "use client":\n${fb.code}`
    );
  } finally {
    tmp.cleanup();
  }
});

test("core.d.mts exposes report.use_client, report.extra_files, chunkName, and isInternalPart under strict tsc", () => {
  const tscBin = path.join(repoRoot, "node_modules", ".bin", "tsc");
  if (!fs.existsSync(tscBin)) {
    return;
  }
  const tmp = makeTempWorkspace("unplugin-mires-dts-");
  try {
    const coreMjsUrl = path.join(repoRoot, "packages", "unplugin-mires", "core.mjs");
    fs.writeFileSync(
      path.join(tmp.dir, "tsconfig.json"),
      JSON.stringify(
        {
          compilerOptions: {
            target: "ES2022",
            module: "NodeNext",
            moduleResolution: "NodeNext",
            strict: true,
            noEmit: true,
            skipLibCheck: false,
          },
          include: ["check-report.mts"],
        },
        null,
        2
      ),
      "utf8"
    );
    fs.writeFileSync(
      path.join(tmp.dir, "check-report.mts"),
      [
        `import type { MiresBuildSession } from ${JSON.stringify(coreMjsUrl)};`,
        "export async function inspectSession(session: MiresBuildSession): Promise<void> {",
        "  const report = await session.ensureBuilt();",
        "  const mode: 'auto' | 'always' | 'off' | null | undefined = report.use_client;",
        "  const extras: readonly string[] | undefined = report.extra_files;",
        "  void mode;",
        "  void extras;",
        "  for (const entry of session.getEmittedFiles().values()) {",
        "    if (entry.kind === 'chunk') {",
        "      const chunkName: string | null = entry.chunkName;",
        "      const isInternal: boolean = entry.isInternalPart;",
        "      void chunkName;",
        "      void isInternal;",
        "    }",
        "  }",
        "}",
        "",
      ].join("\n"),
      "utf8"
    );
    const tscRes = spawnSync(tscBin, ["--noEmit", "-p", path.join(tmp.dir, "tsconfig.json")], {
      encoding: "utf8",
    });
    assert.equal(
      tscRes.status,
      0,
      `tsc strict check on core.d.mts failed:\n${tscRes.stdout}\n${tscRes.stderr}`
    );
  } finally {
    tmp.cleanup();
  }
});

test("real cargo-mires build keeps ssr chunk with react-dom preconnect off use-client across CLI, Next Webpack, and Turbopack", async () => {
  const cargoMiresBin = path.join(
    repoRoot,
    "target",
    "release",
    process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires"
  );
  if (!fs.existsSync(cargoMiresBin)) {
    return;
  }
  const tmp = makeTempWorkspace("unplugin-mires-ssr-e2e-");
  try {
    fs.mkdirSync(path.join(tmp.dir, "src"), { recursive: true });
    fs.copyFileSync(path.join(repoRoot, "Cargo.lock"), path.join(tmp.dir, "Cargo.lock"));
    fs.writeFileSync(
      path.join(tmp.dir, "Cargo.toml"),
      [
        "[package]",
        'name = "split_probe"',
        'version = "0.1.0"',
        'edition = "2021"',
        "",
        "[lib]",
        'crate-type = ["cdylib", "rlib"]',
        "",
        "[dependencies]",
        `mires = { path = ${JSON.stringify(path.join(repoRoot, "mires"))} }`,
        "",
        "[package.metadata.mires]",
        "use-client = true",
        "",
      ].join("\n"),
      "utf8"
    );
    fs.writeFileSync(
      path.join(tmp.dir, "src", "lib.rs"),
      [
        "use mires::{js_bindings, js_export, JsValue};",
        "js_bindings! {",
        '    module = "react-dom";',
        '    #[js(call = "preconnect")]',
        "    fn preconnect(url: JsValue);",
        "}",
        "js_bindings! {",
        '    module = "react";',
        '    #[js(call = "useId")]',
        "    fn use_id() -> JsValue;",
        "}",
        '#[js_export(client, chunk = "widget")]',
        "pub fn client_hook() -> JsValue { use_id() }",
        "#[js_export]",
        "pub fn primary(n: i32) -> i32 { n + 1 }",
        '#[js_export(chunk = "ssr")]',
        "pub fn server_hint(url: JsValue) { preconnect(url); }",
        '#[js_export(chunk = "logic")]',
        "pub fn square(n: i32) -> i32 { n * n }",
        "",
      ].join("\n"),
      "utf8"
    );

    const options = {
      crateDir: tmp.dir,
      projectRoot: tmp.dir,
      profile: "dev",
      cargoMiresBin,
      miresRoot: repoRoot,
      devEsm: false,
    };
    const nextCfg = withMires({}, options);
    const wp = nextCfg.webpack({ plugins: [] }, { dev: true, isServer: true, dir: tmp.dir });
    const session = wp.plugins[0].session;
    const report = await session.ensureBuilt();
    const turbo = getMiresTurbopackConfig(options);
    const rule = turbo.rules["*.mires-entry.mjs"].loaders[0];
    const loader = require(
      path.isAbsolute(rule.loader) ? rule.loader : path.resolve(tmp.dir, rule.loader)
    );

    for (const name of ["primary", "ssr", "logic", "widget"]) {
      const file =
        name === "primary"
          ? report.program
          : report.chunks.find((c) => c.name === name)?.path;
      assert.ok(file, `missing chunk file for ${name}`);
      const raw = fs.readFileSync(file, "utf8");
      const webpack = await session.loadModule(file);
      const aliasKey = name === "primary" ? "virtual:mires" : `virtual:mires/${name}`;
      const resourcePath = path.resolve(tmp.dir, turbo.resolveAlias[aliasKey]);
      let turboCode = null;
      const syncResult = loader.call(
        {
          resourcePath,
          getOptions: () => rule.options,
          addDependency() {},
          addContextDependency() {},
          callback(err, code) {
            if (err) throw err;
            turboCode = code;
          },
        },
        fs.readFileSync(resourcePath, "utf8")
      );
      if (typeof syncResult === "string") {
        turboCode = syncResult;
      }
      const expectClient = name === "widget";
      assert.equal(raw.startsWith('"use client"'), expectClient, `CLI ${name} use-client mismatch`);
      assert.equal(
        webpack.code.startsWith('"use client"'),
        expectClient,
        `Next Webpack ${name} use-client mismatch`
      );
      assert.equal(
        turboCode.startsWith('"use client"'),
        expectClient,
        `Next Turbopack ${name} use-client mismatch`
      );
    }
  } finally {
    tmp.cleanup();
  }
});

test("shouldPrependUseClient auto mode ignores react-dom server resource hints (preconnect/preload)", () => {
  const preconnectOnly = `import { preconnect, preload as p } from "react-dom";\nexport function warm() { preconnect("https://cdn.example"); return p; }\n`;
  assert.equal(shouldPrependUseClient(preconnectOnly, "auto"), false);
  assert.equal(shouldPrependUseClient(preconnectOnly, true), true);

  const portalClient = `import { preconnect, createPortal } from "react-dom";\nexport function f() { return createPortal; }\n`;
  assert.equal(shouldPrependUseClient(portalClient, "auto"), true);

  const nsReactDom = `import * as ReactDOM from "react-dom";\nexport function f() { return ReactDOM; }\n`;
  assert.equal(shouldPrependUseClient(nsReactDom, "auto"), true);

  const reactDomClient = `import { createRoot } from "react-dom/client";\nexport function f() { return createRoot; }\n`;
  assert.equal(shouldPrependUseClient(reactDomClient, "auto"), true);
});

