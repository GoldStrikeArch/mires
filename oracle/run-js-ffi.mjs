#!/usr/bin/env node
// JS <-> Rust FFI, Multi-Chunk ESM & Multi-Engine Differential Test Suite runner for Mires.
//
// Verifies the entire Mires JS/TS boundary contract end-to-end across:
//   - Native Rust oracle (`oracle/js-ffi/native-oracle`)
//   - Mires optimization profiles: `dev`, `release-size`, `release-speed` (RCGJS_WITNESS_CHECK=1)
//   - JavaScript engines: Node (V8), Bun (JavaScriptCore), Deno (V8)
//   - Strict TypeScript `.d.mts` verification (positive + `@ts-expect-error` negative tests)
//
// Writes:
//   - build/oracle/js-ffi-receipt.json
//   - build/oracle/js-ffi-scorecard.md
//
// Fails non-zero on any compile failure, runtime failure, native-vs-JS mismatch,
// cross-profile mismatch, cross-engine mismatch, or TypeScript `.d.mts` check failure.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const MIRES_ROOT = process.env.MIRES_ROOT
  ? path.resolve(process.env.MIRES_ROOT)
  : REPO_ROOT;
const SUITE_DIR = path.join(__dirname, "js-ffi");
const WORK_DIR = path.join(REPO_ROOT, "target", "oracle-work", "js-ffi");

const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const PROFILE_ALIASES = {
  "release-balanced": "release-speed",
  release: "release-speed",
};
const VALID_ENGINES = ["node", "bun", "deno"];

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}

function parseArgs(argv) {
  let tier = "fast";
  let profiles = null;
  let enginesArg = "auto";
  let requireEngines = [];
  let requireTsc = false;
  let witness = "1";
  let outDir = path.join(REPO_ROOT, "build", "oracle");
  let cargoMires = path.join(
    MIRES_ROOT,
    "target",
    "release",
    process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires",
  );
  let verbose = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--tier" && i + 1 < argv.length) {
      tier = argv[++i];
    } else if (a.startsWith("--tier=")) {
      tier = a.slice("--tier=".length);
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--engines" && i + 1 < argv.length) {
      enginesArg = argv[++i].trim();
    } else if (a.startsWith("--engines=")) {
      enginesArg = a.slice("--engines=".length).trim();
    } else if (a === "--require-engines" && i + 1 < argv.length) {
      requireEngines = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--require-engines=")) {
      requireEngines = a.slice("--require-engines=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--require-tsc") {
      requireTsc = true;
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i].trim();
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length).trim();
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node oracle/run-js-ffi.mjs [OPTIONS]

Options:
  --tier <fast|full>         Suite tier (default: fast; fast=dev+release-speed, full=dev+release-size+release-speed)
  --profiles <p1,p2,...>     Explicit profiles: ${CANONICAL_PROFILES.join(", ")} (legacy alias: release-balanced -> release-speed)
  --engines <auto|e1,e2,...> Engines: auto (default) or subset of ${VALID_ENGINES.join(",")}
  --require-engines <csv>    Fail if any listed engine is not installed
  --require-tsc              Fail if TypeScript compiler (tsc) is not found
  --witness <0|1>            RCGJS_WITNESS_CHECK value (default: 1)
  --out-dir <path>           Receipt & scorecard output directory (default: build/oracle)
  --cargo-mires <path>       Path to cargo-mires binary
  -v, --verbose              Stream verbose build and harness output
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (tier !== "fast" && tier !== "full") {
    throw new Error(`Invalid --tier '${tier}'; expected 'fast' or 'full'`);
  }
  if (witness !== "0" && witness !== "1") {
    throw new Error(`Invalid --witness '${witness}'; expected '0' or '1'`);
  }
  const rawProfiles =
    profiles ?? (tier === "full" ? [...CANONICAL_PROFILES] : ["dev", "release-speed"]);
  const selectedProfiles = [];
  for (const raw of rawProfiles) {
    const p = normalizeProfile(raw);
    if (!CANONICAL_PROFILES.includes(p)) {
      throw new Error(
        `Unsupported profile '${raw}'; expected one of: ${CANONICAL_PROFILES.join(", ")} (or legacy alias 'release-balanced')`,
      );
    }
    if (!selectedProfiles.includes(p)) {
      selectedProfiles.push(p);
    }
  }

  let explicitEngines = null;
  if (enginesArg !== "auto") {
    explicitEngines = enginesArg.split(",").map((s) => s.trim()).filter(Boolean);
    if (explicitEngines.length === 0) {
      throw new Error("--engines must specify 'auto' or at least one engine");
    }
    for (const e of explicitEngines) {
      if (!VALID_ENGINES.includes(e)) {
        throw new Error(`Unsupported engine '${e}'; expected one of: ${VALID_ENGINES.join(", ")}`);
      }
    }
  }
  for (const e of requireEngines) {
    if (!VALID_ENGINES.includes(e)) {
      throw new Error(`Unsupported --require-engines entry '${e}'; expected one of: ${VALID_ENGINES.join(", ")}`);
    }
  }

  return {
    tier,
    profiles: selectedProfiles,
    explicitEngines,
    requireEngines,
    requireTsc,
    witness,
    outDir,
    cargoMires,
    verbose,
  };
}

function whichBinary(name, fallbackPaths = []) {
  const probe = spawnSync("which", [name], { encoding: "utf8" });
  if (probe.status === 0) {
    const resolved = probe.stdout.trim();
    if (resolved && fs.existsSync(resolved)) return resolved;
  }
  for (const candidate of fallbackPaths) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function resolveEngines(explicitEngines, requireEngines) {
  const candidates = {
    node: {
      bin: process.execPath || whichBinary("node"),
      versionArgs: ["--version"],
      runArgs: (script, args) => [script, ...args],
    },
    bun: {
      bin: whichBinary("bun", ["/opt/homebrew/bin/bun", "/usr/local/bin/bun"]),
      versionArgs: ["--version"],
      runArgs: (script, args) => [script, ...args],
    },
    deno: {
      bin: whichBinary("deno", ["/opt/homebrew/bin/deno", "/usr/local/bin/deno"]),
      versionArgs: ["--version"],
      runArgs: (script, args) => [
        "run",
        "--no-lock",
        "--allow-read",
        "--node-modules-dir=manual",
        script,
        ...args,
      ],
    },
  };

  const detected = {};
  for (const name of VALID_ENGINES) {
    const bin = candidates[name].bin;
    if (!bin) {
      detected[name] = { name, available: false, bin: null, version: null };
      continue;
    }
    const ver = spawnSync(bin, candidates[name].versionArgs, { encoding: "utf8" });
    const firstLine = (ver.stdout || "").split("\n")[0]?.trim() || "unknown";
    detected[name] = {
      name,
      available: ver.status === 0,
      bin,
      version: firstLine,
      runArgs: candidates[name].runArgs,
    };
  }

  const requiredSet = new Set(["node", ...requireEngines, ...(explicitEngines ?? [])]);
  for (const req of requiredSet) {
    if (!detected[req]?.available) {
      throw new Error(`Required JS engine '${req}' is not installed or not executable.`);
    }
  }

  const activeNames = explicitEngines
    ? explicitEngines
    : VALID_ENGINES.filter((name) => detected[name].available);

  return {
    active: activeNames.map((n) => detected[n]),
    skipped: VALID_ENGINES.filter((n) => !activeNames.includes(n)).map((n) => detected[n]),
  };
}

function resolveTsc(requireTsc) {
  const candidates = [
    path.join(REPO_ROOT, "node_modules", ".bin", "tsc"),
    path.join(process.cwd(), "node_modules", ".bin", "tsc"),
    ...(MIRES_ROOT !== REPO_ROOT ? [path.join(MIRES_ROOT, "node_modules", ".bin", "tsc")] : []),
    whichBinary("tsc"),
  ];
  for (const candidate of candidates) {
    if (candidate && fs.existsSync(candidate)) {
      const ver = spawnSync(candidate, ["--version"], { encoding: "utf8" });
      if (ver.status === 0) {
        return { available: true, bin: candidate, version: ver.stdout.trim() };
      }
    }
  }
  if (requireTsc) {
    throw new Error(
      "TypeScript compiler `tsc` not found (checked repo node_modules, cwd node_modules, and PATH), and --require-tsc was passed.",
    );
  }
  return { available: false, bin: null, version: null };
}

function getGitSha() {
  const res = spawnSync("git", ["rev-parse", "--short", "HEAD"], { cwd: REPO_ROOT, encoding: "utf8" });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function getRustcVersion() {
  const res = spawnSync("rustc", ["--version"], { cwd: REPO_ROOT, encoding: "utf8" });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function canonicalStringify(value) {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => canonicalStringify(v)).join(",")}]`;
  }
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalStringify(value[k])}`).join(",")}}`;
}

function diffDigests(labelA, objA, labelB, objB) {
  const diffs = [];
  const allKeys = new Set([...Object.keys(objA), ...Object.keys(objB)]);
  for (const key of [...allKeys].sort()) {
    const a = canonicalStringify(objA[key]);
    const b = canonicalStringify(objB[key]);
    if (a !== b) {
      diffs.push({
        key,
        [labelA]: a?.slice(0, 400),
        [labelB]: b?.slice(0, 400),
      });
    }
  }
  return diffs;
}

function runNativeOracle(verbose) {
  const manifestPath = path.join(SUITE_DIR, "Cargo.toml");
  const targetDir = path.join(WORK_DIR, "native-target");
  const started = Date.now();
  const res = spawnSync(
    "cargo",
    ["run", "--quiet", "--manifest-path", manifestPath, "-p", "native_oracle", "--target-dir", targetDir],
    { cwd: REPO_ROOT, encoding: "utf8", maxBuffer: 32 * 1024 * 1024 },
  );
  const durationMs = Date.now() - started;
  if (verbose && res.stderr) process.stderr.write(res.stderr);
  if (res.status !== 0) {
    throw new Error(`native_oracle failed (exit ${res.status}):\n${res.stdout}\n${res.stderr}`);
  }
  const digest = JSON.parse(res.stdout.trim());
  return { ok: true, durationMs, sections: Object.keys(digest).length, digest };
}

function buildMiresCrate({ cargoMires, pkg, profile, outDir, extraArgs, witness, verbose }) {
  const manifestPath = path.join(SUITE_DIR, "Cargo.toml");
  const targetDir = path.join(WORK_DIR, "mires-target");
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(outDir, { recursive: true });

  const args = [
    "build",
    "--manifest-path",
    manifestPath,
    "-p",
    pkg,
    "--profile",
    profile,
    "--mires-root",
    MIRES_ROOT,
    "--out-dir",
    outDir,
    "--target-dir",
    targetDir,
    "--message-format",
    "json",
    ...extraArgs,
  ];
  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  env.RCGJS_WITNESS_CHECK = witness;

  const started = Date.now();
  const res = spawnSync(cargoMires, args, {
    cwd: REPO_ROOT,
    env,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  const durationMs = Date.now() - started;
  if (verbose || res.status !== 0) {
    if (res.stderr) process.stderr.write(res.stderr);
  }
  if (res.status !== 0) {
    throw new Error(
      `cargo-mires build failed for ${pkg} [${profile}] (exit ${res.status}):\n${res.stdout}\n${res.stderr}`,
    );
  }

  // Last JSON line on stdout is the cargo-mires schema-1 build receipt.
  const lines = res.stdout.trim().split("\n").filter(Boolean);
  const meta = JSON.parse(lines[lines.length - 1]);
  return { ok: true, durationMs, meta };
}

function stageNpmConsumer(profile, chunksDir) {
  const consumerDir = path.join(WORK_DIR, `npm-consumer-${profile}`);
  fs.rmSync(consumerDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(consumerDir, "node_modules"), { recursive: true });
  fs.symlinkSync(chunksDir, path.join(consumerDir, "node_modules", "ffi_chunks"), "dir");
  fs.writeFileSync(
    path.join(consumerDir, "package.json"),
    JSON.stringify(
      {
        name: "ffi-npm-consumer",
        private: true,
        type: "module",
        dependencies: { ffi_chunks: "0.1.0" },
      },
      null,
      2,
    ) + "\n",
  );
  fs.writeFileSync(
    path.join(consumerDir, "resolve-subpaths.mjs"),
    `import { alphaReset, alphaPush } from "ffi_chunks/alpha";
import { betaBump, betaSummary, betaTakeDrops } from "ffi_chunks/beta";
import { ChunkCounter } from "ffi_chunks/counter_widget";
import { rpcFetchSummary } from "ffi_chunks/worker_rpc";

export async function verifySubpaths() {
  alphaReset();
  alphaPush("npm", 10);
  betaBump(4);
  const w = new ChunkCounter("npm-w", 5);
  w.stepBoth(3);
  w[Symbol.dispose]();
  const summary = betaSummary();
  const rpcOut = await rpcFetchSummary("npm");
  const drops = betaTakeDrops();
  return { summaryCounter: summary.sharedCounter, rpcOut, drops };
}
`,
  );
  return consumerDir;
}

function inspectDtsContracts(coreDir, chunksDir) {
  const coreDts = fs.readFileSync(path.join(coreDir, "ffi_core.d.mts"), "utf8");
  const alphaDts = fs.readFileSync(path.join(chunksDir, "alpha.d.mts"), "utf8");
  const betaDts = fs.readFileSync(path.join(chunksDir, "beta.d.mts"), "utf8");
  const widgetDts = fs.readFileSync(path.join(chunksDir, "counter_widget.d.mts"), "utf8");
  const rpcDts = fs.readFileSync(path.join(chunksDir, "worker_rpc.d.mts"), "utf8");

  const checks = [
    ["core.d.mts has camelCase UserRecord", coreDts.includes("userId: number; displayName: string; type: string")],
    ["core.d.mts has branded TokenHandle", coreDts.includes("readonly __TokenHandle: unique symbol")],
    ["core.d.mts has branded SessionHandle", coreDts.includes("readonly __SessionHandle: unique symbol")],
    ["core.d.mts has explicit ElementHandle ts", coreDts.includes("elementRef: Record<string, unknown>")],
    ["core.d.mts omits #[js_export(skip)] method", !coreDts.includes("internalSecret") && !coreDts.includes("internal_secret")],
    ["core.d.mts extends __MiresDisposableBase", coreDts.includes("export declare class Ledger extends __MiresDisposableBase")],
    ["core.d.mts maps JsUint8Array to Uint8Array", coreDts.includes("jsUint8ArrayTransform(input: Uint8Array): Uint8Array")],
    ["core.d.mts maps HostHandle to unknown", coreDts.includes("echoHostHandle(handle: unknown): unknown")],
    ["core.d.mts maps fixed-size [i32; 4] to 4-tuple", coreDts.includes("arrayAndTupleParity(arr: [number, number, number, number], tup: [number, string, boolean]): [[number, number, number, number], [boolean, string, number]]")],
    ["core.d.mts maps BTreeMap<String, i32> return to Record", coreDts.includes("btreemapStrReturnParity(map: Record<string, number>, extra_key: string, extra_val: number): Record<string, number>")],
    ["core.d.mts maps Result<BTreeMap<i32, String>, String> return to Map", coreDts.includes("btreemapI32ReturnParity(map: Map<number, string>): Map<number, string>")],
    ["core.d.mts emits recursive unboxed ExprTree", coreDts.includes('export type ExprTree = { TAG: "Lit"; _0: number } | { TAG: "Var"; _0: string } | { TAG: "Neg"; _0: ExprTree } | { TAG: "Add"; _0: ExprTree; _1: ExprTree } | { TAG: "Let"; name: string; val: ExprTree; body: ExprTree };')],
    ["core.d.mts emits recursive unboxed TreeNode", coreDts.includes("export type TreeNode = { label: string; next?: TreeNode; children: TreeNode[] };")],
    ["core.d.mts transparently unboxes Box<T> in fn signature", coreDts.includes("boxPrimitivesAndRecord(n: number, s: string, rec: UserRecord): [number, string, UserRecord]")],
    ["core.d.mts maps HashSet<String> to Set<string>", coreDts.includes("hashsetStrParity(set: Set<string>, extra: string): Set<string>")],
    ["core.d.mts maps BTreeSet<i32> to Set<number>", coreDts.includes("btreesetI32Parity(set: Set<number>): Set<number>")],
    ["core.d.mts maps nested TagBag.tags HashSet<String> to Set<string>", coreDts.includes("export type TagBag = { owner: string; tags: Set<string> };")],
    ["alpha.d.mts isolates alpha chunk", alphaDts.includes("alphaPush") && !alphaDts.includes("betaBump")],
    ["beta.d.mts isolates beta chunk", betaDts.includes("betaSummary") && !betaDts.includes("alphaPush")],
    ["counter_widget.d.mts exports disposable class", widgetDts.includes("export declare class ChunkCounter extends __MiresDisposableBase")],
    ["worker_rpc.d.mts exports async procedure", rpcDts.includes("export declare function rpcFetchSummary(tag: string): Promise<string>")],
  ];
  const failures = checks.filter(([, ok]) => !ok).map(([name]) => name);

  const dtsKnownBugs = {};

  return { ok: failures.length === 0, totalChecks: checks.length, failures, dtsKnownBugs };
}

function runTscSuite(tscInfo, profile, coreDir, chunksDir, verbose) {
  if (!tscInfo.available) {
    return { skipped: true, ok: true, durationMs: 0, output: "tsc not found" };
  }
  const tsDir = path.join(WORK_DIR, `ts-check-${profile}`);
  fs.rmSync(tsDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(tsDir, "node_modules"), { recursive: true });
  fs.symlinkSync(coreDir, path.join(tsDir, "ffi_core"), "dir");
  fs.symlinkSync(chunksDir, path.join(tsDir, "node_modules", "ffi_chunks"), "dir");

  const srcDir = path.join(SUITE_DIR, "ts-tests");
  for (const file of ["tsconfig.json", "disposable.d.ts", "positive.mts", "negative.mts"]) {
    fs.copyFileSync(path.join(srcDir, file), path.join(tsDir, file));
  }

  const started = Date.now();
  const res = spawnSync(tscInfo.bin, ["-p", path.join(tsDir, "tsconfig.json")], {
    cwd: tsDir,
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  const durationMs = Date.now() - started;
  const output = `${res.stdout ?? ""}${res.stderr ?? ""}`.trim();
  if ((verbose || res.status !== 0) && output) {
    process.stderr.write(output + "\n");
  }
  const negativeSrc = fs.readFileSync(path.join(srcDir, "negative.mts"), "utf8");
  const expectErrorCount = (negativeSrc.match(/@ts-expect-error/g) ?? []).length;
  return {
    skipped: false,
    ok: res.status === 0,
    exitCode: res.status ?? 1,
    durationMs,
    expectErrorCount,
    output: res.status === 0 ? "" : output,
  };
}

function runEngineHarness(engine, coreDir, chunksDir, npmConsumerDir, verbose) {
  const script = path.join(SUITE_DIR, "harness", "run-engine.mjs");
  const args = engine.runArgs(script, [coreDir, chunksDir, npmConsumerDir]);
  const started = Date.now();
  const res = spawnSync(engine.bin, args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  const durationMs = Date.now() - started;
  if (verbose && res.stderr) process.stderr.write(res.stderr);
  if (res.status !== 0 && !res.stdout.trim()) {
    return {
      ok: false,
      engine: engine.name,
      engineVersion: engine.version,
      durationMs,
      passed: 0,
      failed: 1,
      total: 1,
      error: `Engine exited with ${res.status}:\n${res.stderr}`,
      parityDigest: null,
      runtimeDigest: null,
      knownBugs: {},
      cases: [],
    };
  }
  let parsed;
  try {
    const lines = res.stdout.trim().split("\n").filter(Boolean);
    parsed = JSON.parse(lines[lines.length - 1]);
  } catch (e) {
    return {
      ok: false,
      engine: engine.name,
      engineVersion: engine.version,
      durationMs,
      passed: 0,
      failed: 1,
      total: 1,
      error: `Failed to parse harness JSON (${e.message}):\nSTDOUT:\n${res.stdout}\nSTDERR:\n${res.stderr}`,
      parityDigest: null,
      runtimeDigest: null,
      knownBugs: {},
      cases: [],
    };
  }
  return {
    ok: res.status === 0 && parsed.failed === 0,
    engine: engine.name,
    engineVersion: engine.version,
    durationMs,
    passed: parsed.passed,
    failed: parsed.failed,
    total: parsed.total,
    cases: parsed.cases,
    parityDigest: parsed.parityDigest,
    runtimeDigest: parsed.runtimeDigest,
    knownBugs: parsed.knownBugs ?? {},
  };
}

function fmtSec(ms) {
  return `${(ms / 1000).toFixed(2)}s`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires JS ↔ Rust FFI & Multi-Engine Differential Scorecard");
  lines.push("");
  lines.push(
    `- **Tier**: \`${receipt.tier}\` | **Witness**: \`RCGJS_WITNESS_CHECK=${receipt.witnessCheck}\` | **Toolchain**: \`${receipt.rustcVersion}\` | **Commit**: \`${receipt.gitSha}\``,
  );
  lines.push(
    `- **Engines**: ${receipt.engines.active.map((e) => `\`${e.name}\` (${e.version})`).join(", ")}${
      receipt.engines.skipped.length
        ? ` | **Skipped**: ${receipt.engines.skipped.map((e) => `\`${e.name}\``).join(", ")}`
        : ""
    }`,
  );
  lines.push(
    `- **TypeScript**: ${
      receipt.tsc.available ? `\`${receipt.tsc.version}\`` : "skipped (not installed)"
    }`,
  );
  lines.push(
    `- **Overall**: ${receipt.allPassed ? "**PASS (100% parity across native, profiles, engines, and strict `.d.mts`)**" : "**FAIL**"} — **${receipt.totals.passed} passed**, ${receipt.totals.failed} failed across ${receipt.totals.matrixRuns} profile×engine runs (${fmtSec(receipt.totals.durationMs)})`,
  );
  lines.push("");

  lines.push("## Profile × Engine Matrix");
  lines.push("");
  lines.push("| Profile | Engine | Harness | Native Parity | Cross-Profile | Cross-Engine | Duration |");
  lines.push("|---|---|---|---|---|---|---:|");
  for (const run of receipt.matrix) {
    lines.push(
      `| \`${run.profile}\` | \`${run.engine}\` | ${run.ok ? "PASS" : "FAIL"} (${run.passed}/${run.total}) | ${run.nativeParityOk ? "PASS" : "MISMATCH"} | ${run.crossProfileOk ? "PASS" : "MISMATCH"} | ${run.crossEngineOk ? "PASS" : "MISMATCH"} | ${fmtSec(run.durationMs)} |`,
    );
  }
  lines.push("");

  lines.push("## Build & Strict TypeScript `.d.mts` Matrix");
  lines.push("");
  lines.push("| Profile | `ffi_core` Build | `ffi_chunks` Build | `.d.mts` Checks | `tsc --strict` (+`@ts-expect-error`) |");
  lines.push("|---|---:|---:|---|---|");
  for (const p of receipt.profiles) {
    const tscCell = p.tsc.skipped
      ? "SKIP"
      : `${p.tsc.ok ? "PASS" : "FAIL"} (${p.tsc.expectErrorCount} neg, ${fmtSec(p.tsc.durationMs)})`;
    lines.push(
      `| \`${p.profile}\` | ${p.builds.ffiCore.ok ? "PASS" : "FAIL"} (${fmtSec(p.builds.ffiCore.durationMs)}) | ${p.builds.ffiChunks.ok ? "PASS" : "FAIL"} (${fmtSec(p.builds.ffiChunks.durationMs)}) | ${p.dtsChecks.ok ? "PASS" : "FAIL"} (${p.dtsChecks.totalChecks}/${p.dtsChecks.totalChecks}) | ${tscCell} |`,
    );
  }
  lines.push("");

  lines.push("## Tracked Known Compiler / `.d.mts` Bugs");
  lines.push("");
  lines.push("| Bug ID | Probe | Status |");
  lines.push("|---|---|---|");
  for (const [key, info] of Object.entries(receipt.knownBugs)) {
    const status = info.fixed
      ? "FIXED (ready to promote to hard assertion!)"
      : info.reproduced
        ? "REPRODUCED (documented in `js_ffi_findings.md`)"
        : "UNEXPECTED";
    lines.push(`| \`${info.bugId}\` | \`${key}\` | ${status} |`);
  }
  lines.push("");
  return lines.join("\n");
}

function main() {
  const totalStart = Date.now();
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Run 'cargo build --release --locked -p cargo-mires' first.`,
    );
  }

  const engines = resolveEngines(opts.explicitEngines, opts.requireEngines);
  const tscInfo = resolveTsc(opts.requireTsc);

  console.log(
    `==> Mires JS-FFI Differential Suite (tier=${opts.tier}, witness=${opts.witness}, profiles=[${opts.profiles.join(",")}], engines=[${engines.active.map((e) => e.name).join(",")}])`,
  );

  // 1. Native Rust Oracle
  console.log("==> [1/4] Running native Rust reference oracle...");
  const nativeOracle = runNativeOracle(opts.verbose);
  console.log(
    `    native_oracle OK (${nativeOracle.sections} canonical sections, ${fmtSec(nativeOracle.durationMs)})`,
  );

  // 2. Build + .d.mts + tsc for every selected profile
  console.log("==> [2/4] Building ffi_core & ffi_chunks and verifying strict TypeScript .d.mts...");
  const profileResults = [];
  for (const profile of opts.profiles) {
    const coreDir = path.join(WORK_DIR, `out-${profile}`, "ffi_core");
    const chunksDir = path.join(WORK_DIR, `out-${profile}`, "ffi_chunks");

    const coreBuild = buildMiresCrate({
      cargoMires: opts.cargoMires,
      pkg: "ffi_core",
      profile,
      outDir: coreDir,
      extraArgs: ["--panic-fmt", "full"],
      witness: opts.witness,
      verbose: opts.verbose,
    });
    const chunksBuild = buildMiresCrate({
      cargoMires: opts.cargoMires,
      pkg: "ffi_chunks",
      profile,
      outDir: chunksDir,
      extraArgs: ["--runtime", "external", "--npm", "--discover-chunks", "on"],
      witness: opts.witness,
      verbose: opts.verbose,
    });
    const npmConsumerDir = stageNpmConsumer(profile, chunksDir);
    const dtsChecks = inspectDtsContracts(coreDir, chunksDir);
    const tsc = runTscSuite(tscInfo, profile, coreDir, chunksDir, opts.verbose);

    console.log(
      `    [${profile}] build core=${fmtSec(coreBuild.durationMs)} chunks=${fmtSec(chunksBuild.durationMs)} dts=${dtsChecks.ok ? "PASS" : "FAIL"} tsc=${tsc.skipped ? "SKIP" : tsc.ok ? `PASS (${tsc.expectErrorCount} @ts-expect-error)` : "FAIL"}`,
    );

    profileResults.push({
      profile,
      coreDir,
      chunksDir,
      npmConsumerDir,
      builds: {
        ffiCore: { ok: coreBuild.ok, durationMs: coreBuild.durationMs },
        ffiChunks: {
          ok: chunksBuild.ok,
          durationMs: chunksBuild.durationMs,
          chunks: (chunksBuild.meta.chunks ?? []).map((c) => c.name),
        },
      },
      dtsChecks,
      tsc,
    });
  }

  // 3. Execute JS harness across every profile × engine
  console.log("==> [3/4] Running multi-engine JS FFI harness across profile × engine matrix...");
  const matrix = [];
  for (const prof of profileResults) {
    for (const eng of engines.active) {
      const res = runEngineHarness(eng, prof.coreDir, prof.chunksDir, prof.npmConsumerDir, opts.verbose);
      const nativeDiffs = res.parityDigest
        ? diffDigests("native", nativeOracle.digest, `${prof.profile}:${eng.name}`, res.parityDigest)
        : [{ key: "harness", error: res.error ?? "missing parityDigest" }];
      const nativeParityOk = nativeDiffs.length === 0;
      console.log(
        `    [${prof.profile} × ${eng.name}] cases=${res.passed}/${res.total} nativeParity=${nativeParityOk ? "PASS" : "MISMATCH"} (${fmtSec(res.durationMs)})`,
      );
      if (!res.ok) {
        for (const c of res.cases.filter((x) => !x.ok)) {
          console.error(`      FAIL ${c.id}: ${c.error}`);
        }
        if (res.error) console.error(`      ERROR: ${res.error}`);
      }
      if (!nativeParityOk) {
        console.error(`      NATIVE PARITY DIFFS:`, JSON.stringify(nativeDiffs, null, 2));
      }
      matrix.push({
        profile: prof.profile,
        ...res,
        nativeParityOk,
        nativeDiffs,
        crossProfileOk: true,
        crossProfileDiffs: [],
        crossEngineOk: true,
        crossEngineDiffs: [],
      });
    }
  }

  // 4. Cross-profile & cross-engine 100% digest identity checks
  console.log("==> [4/4] Verifying 100% cross-profile and cross-engine digest identity...");
  const baselineProfile = opts.profiles[0];
  const baselineEngine = engines.active[0].name;

  for (const run of matrix) {
    const baseSameEngine = matrix.find(
      (r) => r.profile === baselineProfile && r.engine === run.engine,
    );
    if (baseSameEngine && run !== baseSameEngine && run.parityDigest && baseSameEngine.parityDigest) {
      const pDiffs = [
        ...diffDigests(`${baselineProfile}:${run.engine}.parity`, baseSameEngine.parityDigest, `${run.profile}:${run.engine}.parity`, run.parityDigest),
        ...diffDigests(`${baselineProfile}:${run.engine}.runtime`, baseSameEngine.runtimeDigest, `${run.profile}:${run.engine}.runtime`, run.runtimeDigest),
      ];
      run.crossProfileDiffs = pDiffs;
      run.crossProfileOk = pDiffs.length === 0;
      if (!run.crossProfileOk) {
        console.error(`      CROSS-PROFILE MISMATCH (${run.profile} vs ${baselineProfile} on ${run.engine}):`, JSON.stringify(pDiffs, null, 2));
      }
    }

    const baseSameProfile = matrix.find(
      (r) => r.profile === run.profile && r.engine === baselineEngine,
    );
    if (baseSameProfile && run !== baseSameProfile && run.parityDigest && baseSameProfile.parityDigest) {
      const eDiffs = [
        ...diffDigests(`${run.profile}:${baselineEngine}.parity`, baseSameProfile.parityDigest, `${run.profile}:${run.engine}.parity`, run.parityDigest),
        ...diffDigests(`${run.profile}:${baselineEngine}.runtime`, baseSameProfile.runtimeDigest, `${run.profile}:${run.engine}.runtime`, run.runtimeDigest),
      ];
      run.crossEngineDiffs = eDiffs;
      run.crossEngineOk = eDiffs.length === 0;
      if (!run.crossEngineOk) {
        console.error(`      CROSS-ENGINE MISMATCH (${run.engine} vs ${baselineEngine} on ${run.profile}):`, JSON.stringify(eDiffs, null, 2));
      }
    }
  }

  // Aggregate known-bug probe telemetry
  const knownBugs = {
    ...(matrix[0]?.knownBugs ?? {}),
    ...(profileResults[0]?.dtsChecks.dtsKnownBugs ?? {}),
  };

  const allProfilesOk = profileResults.every(
    (p) => p.builds.ffiCore.ok && p.builds.ffiChunks.ok && p.dtsChecks.ok && p.tsc.ok,
  );
  const allMatrixOk = matrix.every(
    (r) => r.ok && r.nativeParityOk && r.crossProfileOk && r.crossEngineOk,
  );
  const allPassed = nativeOracle.ok && allProfilesOk && allMatrixOk;

  const totalDurationMs = Date.now() - totalStart;
  const receipt = {
    schema: 1,
    suite: "js-ffi-differential",
    tier: opts.tier,
    witnessCheck: opts.witness,
    rustcVersion: getRustcVersion(),
    gitSha: getGitSha(),
    timestamp: new Date().toISOString(),
    allPassed,
    engines: {
      active: engines.active.map((e) => ({ name: e.name, version: e.version })),
      skipped: engines.skipped.map((e) => ({ name: e.name })),
    },
    tsc: {
      available: tscInfo.available,
      version: tscInfo.version,
    },
    nativeOracle: {
      ok: nativeOracle.ok,
      durationMs: nativeOracle.durationMs,
      sections: nativeOracle.sections,
    },
    profiles: profileResults.map((p) => ({
      profile: p.profile,
      builds: p.builds,
      dtsChecks: p.dtsChecks,
      tsc: p.tsc,
    })),
    matrix: matrix.map((r) => ({
      profile: r.profile,
      engine: r.engine,
      engineVersion: r.engineVersion,
      ok: r.ok,
      passed: r.passed,
      failed: r.failed,
      total: r.total,
      durationMs: r.durationMs,
      nativeParityOk: r.nativeParityOk,
      nativeDiffs: r.nativeDiffs,
      crossProfileOk: r.crossProfileOk,
      crossProfileDiffs: r.crossProfileDiffs,
      crossEngineOk: r.crossEngineOk,
      crossEngineDiffs: r.crossEngineDiffs,
      cases: r.cases,
    })),
    knownBugs,
    totals: {
      matrixRuns: matrix.length,
      passed: matrix.reduce((acc, r) => acc + r.passed, 0),
      failed: matrix.reduce((acc, r) => acc + r.failed, 0),
      durationMs: totalDurationMs,
    },
  };

  fs.mkdirSync(opts.outDir, { recursive: true });
  const receiptPath = path.join(opts.outDir, "js-ffi-receipt.json");
  const scorecardPath = path.join(opts.outDir, "js-ffi-scorecard.md");
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
  fs.writeFileSync(scorecardPath, renderScorecard(receipt));

  console.log(`==> Wrote ${path.relative(REPO_ROOT, receiptPath)} and ${path.relative(REPO_ROOT, scorecardPath)}`);
  if (allPassed) {
    console.log(
      `==> JS-FFI DIFFERENTIAL SUITE PASSED (${receipt.totals.passed} case runs across ${matrix.length} profile×engine runs in ${fmtSec(totalDurationMs)})`,
    );
  } else {
    console.error("==> JS-FFI DIFFERENTIAL SUITE FAILED");
    process.exit(1);
  }
}

try {
  main();
} catch (err) {
  console.error(`error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}
