import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import * as unpluginIndex from "./index.mjs";
import { miresBunPlugin } from "./bun.mjs";
import {
  createMiresBuildSession,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
} from "./core.mjs";
import { miresEsbuildPlugin } from "./esbuild.mjs";
import { createWithMires, getMiresTurbopackAliases, withMires } from "./next.mjs";
import { miresRollupPlugin } from "./rollup.mjs";
import { MiresWebpackPlugin, miresWebpackPlugin } from "./webpack.mjs";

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
  assert.equal(typeof unpluginIndex.miresBunPlugin, "function");
  assert.equal(typeof unpluginIndex.createMiresBuildSession, "function");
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
    assert.equal(loaded.resolveDir, tmp.dir);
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
