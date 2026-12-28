#!/usr/bin/env node
// Reproducible Real-Crate Benchmark & Bundle-Size Harness for Mires (Rust -> JS).
//
// Measures 17 real-world Rust & full-stack ecosystem workloads spanning every major Mires path:
//   1. serde_json       (fat_str = false, JSON parse + serialize)
//   2. pulldown-cmark   (fat_str = false, Markdown -> HTML)
//   3. regex            (fat_str = false, Unicode NFA/DFA search + captures)
//   4. toml             (fat_str = true,  TOML parse + serialize via winnow provenance)
//   5. yaml-rust2       (POD as_chunks + YAML parse + emit)
//   6. encoding_rs      (POD as_chunks UTF-8 / Shift-JIS / UTF-16LE / Windows-1252)
//   7. bytes            (_live_addrs bit-tagged Bytes::from(Vec<u8>) + BytesMut slicing)
//   8. flate2           (miniz_oxide pure-Rust zlib + DEFLATE compress/decompress)
//   9. url              (WHATWG URL parse, IDNA/punycode, relative resolution & query mutation)
//  10. sha2             (SHA-256 + SHA-512 multi-block & streaming crypto hashing)
//  11. rustfft          (Complex<f64> radix-2 / mixed-radix / Bluestein DSP)
//  12. sqlparser        (Large recursive AST/enum SQL parser + round-trip formatter)
//  13. chacha20poly1305 (ChaCha20/XChaCha20 ARX + Poly1305 130-bit AEAD)
//  14. dioxus           (dioxus-core VDOM mount + dirty text rerenders)
//  15. leptos           (reactive_graph signals + memos + owner cleanup)
//  16. ffi-core         (#[js_export] FFI throughput: structs, Box<T> tree, Map, Set, JsFn)
//  17. eco-fullstack    (mires-react SSR/hooks + mires-web DOM/Storage + mires-bindgen)
//
// For each workload, measures:
//   - Bundle sizes (raw, gzip-9, brotli-11) across Mires release profiles (default:
//     release-speed; plus `fat_str` flag) and LLVM wasm32 (`opt-level=3`).
//   - Execution time (median & p95 ms/iter, ops/sec) across Mires (Node/V8, Bun/JSC, Deno/V8),
//     LLVM wasm32 (WebAssembly.instantiate in Node), and Native `rustc -O`.
//   - Strict output checksum parity across Native, LLVM wasm32, and every Mires profile/engine.
//
// Outputs (never dirtying git):
//   - build/oracle/bench-receipt.json (or `--json <path>`)
//   - build/oracle/bench-scorecard.md (sibling of receipt JSON)

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const BENCH_MANIFEST = path.join(__dirname, "bench", "Cargo.toml");
const FFI_MANIFEST = path.join(__dirname, "js-ffi", "Cargo.toml");
const ECO_FULLSTACK_DIR = path.join(__dirname, "eco-fullstack");
const ECO_FULLSTACK_MANIFEST = path.join(ECO_FULLSTACK_DIR, "Cargo.toml");
const WORK_DIR = path.join(REPO_ROOT, "target", "oracle-work", "bench");

const DEFAULT_PROFILES = ["release-speed"];
const ALL_PROFILES = ["release-speed", "release-fast", "release-size"];
const VALID_ENGINES = ["node", "bun", "deno"];

const WORKLOADS = [
  {
    name: "serde_json",
    pkg: "bench_serde_json",
    manifest: BENCH_MANIFEST,
    archPath: "Native String + Vec + BTreeMap",
    expectedFatStr: false,
    defaultBatch: 40,
    isFfi: false,
  },
  {
    name: "pulldown-cmark",
    pkg: "bench_pulldown_cmark",
    manifest: BENCH_MANIFEST,
    archPath: "Byte scanner + HTML emitter",
    expectedFatStr: false,
    defaultBatch: 25,
    isFfi: false,
  },
  {
    name: "regex",
    pkg: "bench_regex",
    manifest: BENCH_MANIFEST,
    archPath: "Unicode NFA/DFA + captures",
    expectedFatStr: false,
    defaultBatch: 15,
    isFfi: false,
  },
  {
    name: "toml",
    pkg: "bench_toml",
    manifest: BENCH_MANIFEST,
    archPath: "fat_str = true (winnow provenance)",
    expectedFatStr: true,
    defaultBatch: 15,
    isFfi: false,
  },
  {
    name: "yaml-rust2",
    pkg: "bench_yaml_rust2",
    manifest: BENCH_MANIFEST,
    archPath: "POD as_chunks + fat_str = false YAML emit",
    expectedFatStr: false,
    defaultBatch: 15,
    isFfi: false,
  },
  {
    name: "encoding_rs",
    pkg: "bench_encoding_rs",
    manifest: BENCH_MANIFEST,
    archPath: "POD as_chunks UTF-8/Shift-JIS/UTF-16",
    expectedFatStr: false,
    defaultBatch: 15,
    isFfi: false,
  },
  {
    name: "bytes",
    pkg: "bench_bytes",
    manifest: BENCH_MANIFEST,
    archPath: "_live_addrs bit-tagged Bytes + BytesMut",
    expectedFatStr: false,
    defaultBatch: 80,
    isFfi: false,
  },
  {
    name: "flate2",
    pkg: "bench_flate2",
    manifest: BENCH_MANIFEST,
    archPath: "miniz_oxide pure-Rust zlib/DEFLATE",
    expectedFatStr: false,
    defaultBatch: 15,
    isFfi: false,
  },
  {
    name: "url",
    pkg: "bench_url",
    manifest: BENCH_MANIFEST,
    archPath: "WHATWG URL + IDNA/percent-encoding",
    expectedFatStr: false,
    defaultBatch: 25,
    isFfi: false,
  },
  {
    name: "sha2",
    pkg: "bench_sha2",
    manifest: BENCH_MANIFEST,
    archPath: "SHA-256 (u32) + SHA-512 (u64 pair)",
    expectedFatStr: false,
    defaultBatch: 15,
    isFfi: false,
  },
  {
    name: "rustfft",
    pkg: "bench_rustfft",
    manifest: BENCH_MANIFEST,
    archPath: "Complex<f64> radix-2 / mixed-radix / Bluestein DSP",
    expectedFatStr: false,
    defaultBatch: 10,
    isFfi: false,
  },
  {
    name: "sqlparser",
    pkg: "bench_sqlparser",
    manifest: BENCH_MANIFEST,
    archPath: "Large recursive AST/enum SQL parser + round-trip formatter",
    expectedFatStr: false,
    defaultBatch: 10,
    isFfi: false,
  },
  {
    name: "chacha20poly1305",
    pkg: "bench_chacha20poly1305",
    manifest: BENCH_MANIFEST,
    archPath: "ChaCha20/XChaCha20 ARX + Poly1305 130-bit AEAD",
    expectedFatStr: false,
    defaultBatch: 5,
    isFfi: false,
  },
  {
    name: "dioxus",
    pkg: "bench_dioxus",
    manifest: BENCH_MANIFEST,
    archPath: "dioxus-core VDOM mount + dirty text rerenders",
    expectedFatStr: false,
    defaultBatch: 5,
    isFfi: false,
    hasWasm: false,
  },
  {
    name: "leptos",
    pkg: "bench_leptos",
    manifest: BENCH_MANIFEST,
    archPath: "reactive_graph signals + memos + owner cleanup",
    expectedFatStr: false,
    defaultBatch: 5,
    isFfi: false,
    hasWasm: false,
  },
  {
    name: "ffi-core",
    pkg: "ffi_core",
    manifest: FFI_MANIFEST,
    archPath: "#[js_export] structs/Box tree/Map/Set/JsFn",
    expectedFatStr: false,
    defaultBatch: 25,
    isFfi: true,
    hasNative: true,
  },
  {
    name: "eco-fullstack",
    pkg: "eco_fullstack",
    manifest: ECO_FULLSTACK_MANIFEST,
    archPath: "mires-react SSR/hooks + mires-web DOM/Storage + mires-bindgen",
    expectedFatStr: false,
    defaultBatch: 100,
    isFfi: true,
    hasNative: false,
    customHarness: path.join(ECO_FULLSTACK_DIR, "harness", "run-eco-fullstack.mjs"),
    nodeModulesDir: path.join(ECO_FULLSTACK_DIR, "host", "react-runtime"),
  },
];

function parseArgs(argv) {
  let only = null;
  let profiles = null;
  let enginesArg = "auto";
  let itersOverride = null;
  let samples = 9;
  let warmup = 3;
  let jsonPath = path.join(REPO_ROOT, "build", "oracle", "bench-receipt.json");
  let cargoMires = path.join(
    REPO_ROOT,
    "target",
    "release",
    process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires",
  );
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let assertZeroWitnessFailures = null;
  let includeWasm = true;
  let includeNative = true;
  let timeAllProfiles = false;
  let verbose = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--engines" && i + 1 < argv.length) {
      enginesArg = argv[++i].trim();
    } else if (a.startsWith("--engines=")) {
      enginesArg = a.slice("--engines=".length).trim();
    } else if (a === "--iters" && i + 1 < argv.length) {
      itersOverride = Number(argv[++i]);
    } else if (a.startsWith("--iters=")) {
      itersOverride = Number(a.slice("--iters=".length));
    } else if (a === "--samples" && i + 1 < argv.length) {
      samples = Number(argv[++i]);
    } else if (a.startsWith("--samples=")) {
      samples = Number(a.slice("--samples=".length));
    } else if (a === "--warmup" && i + 1 < argv.length) {
      warmup = Number(argv[++i]);
    } else if (a.startsWith("--warmup=")) {
      warmup = Number(a.slice("--warmup=".length));
    } else if (a === "--json" && i + 1 < argv.length) {
      jsonPath = path.resolve(argv[++i]);
    } else if (a.startsWith("--json=")) {
      jsonPath = path.resolve(a.slice("--json=".length));
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i].trim();
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length).trim();
    } else if (a === "--assert-zero-witness-failures") {
      assertZeroWitnessFailures = true;
    } else if (a === "--no-assert-zero-witness-failures") {
      assertZeroWitnessFailures = false;
    } else if (a === "--no-wasm") {
      includeWasm = false;
    } else if (a === "--no-native") {
      includeNative = false;
    } else if (a === "--time-all-profiles") {
      timeAllProfiles = true;
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node oracle/run-bench.mjs [OPTIONS]

Options:
  --only <csv>               Subset of workloads: ${WORKLOADS.map((w) => w.name).join(",")}
  --profiles <csv>           Mires profiles (default: ${DEFAULT_PROFILES.join(",")}; supported: ${ALL_PROFILES.join(",")})
  --engines <auto|csv>       JS engines: auto (default) or subset of ${VALID_ENGINES.join(",")}
  --iters <N>                Override batch iterations per measured sample
  --samples <N>              Measured samples per run (default: 9)
  --warmup <N>               Warmup samples per run (default: 3)
  --json <path>              Receipt JSON output path (default: build/oracle/bench-receipt.json)
  --cargo-mires <path>       Path to cargo-mires binary
  --witness <0|1>                   MIRES_WITNESS_CHECK value during build (default: 1)
  --assert-zero-witness-failures    Hard-fail build if any optimizer witness fails (default: on when --witness 1)
  --no-assert-zero-witness-failures Allow silent witness fallbacks during build
  --time-all-profiles               Also execute release-size bundles when included in --profiles
  --no-wasm                  Skip LLVM wasm32 build & execution
  --no-native                Skip native rustc -O reference build & execution
  -v, --verbose              Print build logs
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  const selectedProfiles = profiles ?? [...DEFAULT_PROFILES];
  for (const p of selectedProfiles) {
    if (!ALL_PROFILES.includes(p)) {
      throw new Error(`Unsupported profile '${p}'; expected one of: ${ALL_PROFILES.join(", ")}`);
    }
  }
  const knownNames = new Set(WORKLOADS.map((w) => w.name));
  if (only) {
    for (const name of only) {
      if (!knownNames.has(name)) {
        throw new Error(`Unknown workload '${name}'; expected one of: ${[...knownNames].join(", ")}`);
      }
    }
  }
  if (itersOverride !== null && (!Number.isInteger(itersOverride) || itersOverride < 1)) {
    throw new Error(`Invalid --iters '${itersOverride}'; expected a positive integer`);
  }
  if (!Number.isInteger(samples) || samples < 1) {
    throw new Error(`Invalid --samples '${samples}'; expected a positive integer`);
  }
  if (!Number.isInteger(warmup) || warmup < 0) {
    throw new Error(`Invalid --warmup '${warmup}'; expected a non-negative integer`);
  }
  if (witness !== "0" && witness !== "1") {
    throw new Error(`Invalid --witness '${witness}'; expected 0 or 1`);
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

  const strictWitness = assertZeroWitnessFailures ?? (witness === "1");

  return {
    workloads: only ? WORKLOADS.filter((w) => only.includes(w.name)) : WORKLOADS,
    profiles: selectedProfiles,
    explicitEngines,
    itersOverride,
    samples,
    warmup,
    jsonPath,
    scorecardPath: path.join(path.dirname(jsonPath), "bench-scorecard.md"),
    cargoMires,
    witness,
    assertZeroWitnessFailures: strictWitness,
    includeWasm,
    includeNative,
    timeAllProfiles,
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

function resolveEngines(explicitEngines) {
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

  for (const req of ["node", ...(explicitEngines ?? [])]) {
    if (!detected[req]?.available) {
      throw new Error(`Required JS engine '${req}' is not installed or not executable.`);
    }
  }
  const activeNames = explicitEngines
    ? explicitEngines
    : VALID_ENGINES.filter((n) => detected[n].available);
  return activeNames.map((n) => detected[n]);
}

function getCmdOut(cmd, args) {
  const res = spawnSync(cmd, args, { cwd: REPO_ROOT, encoding: "utf8" });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function measureBytes(buffer) {
  const raw = buffer.length;
  const gzip9 = zlib.gzipSync(buffer, { level: 9 }).length;
  const brotli11 = zlib.brotliCompressSync(buffer, {
    params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 },
  }).length;
  return { raw, gzip9, brotli11 };
}

function measureDirJsBytes(outDir) {
  const files = fs
    .readdirSync(outDir)
    .filter((f) => f.endsWith(".mjs") || f.endsWith(".js"))
    .sort();
  if (files.length === 0) {
    throw new Error(`No JS/MJS bundle emitted in ${outDir}`);
  }
  const chunks = files.map((f) => fs.readFileSync(path.join(outDir, f)));
  const combined = Buffer.concat(chunks);
  return {
    files,
    ...measureBytes(combined),
  };
}

function buildNative(verbose) {
  const targetDir = path.join(WORK_DIR, "native-target");
  const env = { ...process.env, CARGO_NET_OFFLINE: "true" };
  delete env.CARGO_INCREMENTAL;
  const started = Date.now();
  const res = spawnSync(
    "cargo",
    [
      "build",
      "--offline",
      "--release",
      "--manifest-path",
      BENCH_MANIFEST,
      "-p",
      "bench_native",
      "--target-dir",
      targetDir,
    ],
    { cwd: REPO_ROOT, env, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 },
  );
  if (verbose || res.status !== 0) {
    if (res.stderr) process.stderr.write(res.stderr);
  }
  if (res.status !== 0) {
    throw new Error(`Native bench_native build failed (exit ${res.status})`);
  }
  const bin = path.join(
    targetDir,
    "release",
    process.platform === "win32" ? "bench_native.exe" : "bench_native",
  );
  return { bin, buildMs: Date.now() - started };
}

function runNativeBench(nativeBin, workloadName, warmup, samples, batch) {
  const res = spawnSync(
    nativeBin,
    [workloadName, String(warmup), String(samples), String(batch)],
    { cwd: REPO_ROOT, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
  );
  if (res.status !== 0) {
    throw new Error(
      `bench_native failed for ${workloadName} (exit ${res.status}):\n${res.stdout}\n${res.stderr}`,
    );
  }
  return JSON.parse(res.stdout.trim());
}

function buildWasm(workload, verbose) {
  const targetDir = path.join(WORK_DIR, "wasm-target");
  const env = { ...process.env, CARGO_NET_OFFLINE: "true" };
  delete env.CARGO_INCREMENTAL;
  const started = Date.now();
  const res = spawnSync(
    "cargo",
    [
      "build",
      "--offline",
      "--release",
      "--target",
      "wasm32-unknown-unknown",
      "--manifest-path",
      workload.manifest,
      "-p",
      workload.pkg,
      "--lib",
      "--target-dir",
      targetDir,
    ],
    { cwd: REPO_ROOT, env, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 },
  );
  if (verbose || res.status !== 0) {
    if (res.stderr) process.stderr.write(res.stderr);
  }
  if (res.status !== 0) {
    throw new Error(`wasm32 build failed for ${workload.pkg} (exit ${res.status})`);
  }
  const wasmPath = path.join(
    targetDir,
    "wasm32-unknown-unknown",
    "release",
    `${workload.pkg}.wasm`,
  );
  const buf = fs.readFileSync(wasmPath);
  return {
    wasmPath,
    buildMs: Date.now() - started,
    sizes: measureBytes(buf),
  };
}

function buildMires(cargoMires, workload, profile, witness, assertZeroWitnessFailures, verbose) {
  const outDir = path.join(WORK_DIR, "mires-out", workload.name, profile);
  const targetDir = path.join(WORK_DIR, "mires-target");
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(outDir, { recursive: true });

  const env = {
    ...process.env,
    CARGO_NET_OFFLINE: "true",
    MIRES_STR_PROV_DEBUG: "1",
  };
  delete env.CARGO_INCREMENTAL;
  if (witness === "1") {
    env.MIRES_WITNESS_CHECK = "1";
    if (assertZeroWitnessFailures) {
      env.MIRES_WITNESS_STRICT = "1";
    } else {
      delete env.MIRES_WITNESS_STRICT;
      delete env.MIRES_ASSERT_ZERO_WITNESS_FAILURES;
    }
  } else {
    delete env.MIRES_WITNESS_CHECK;
    delete env.MIRES_WITNESS_STRICT;
    delete env.MIRES_ASSERT_ZERO_WITNESS_FAILURES;
  }

  const started = Date.now();
  const res = spawnSync(
    cargoMires,
    [
      "build",
      "--manifest-path",
      workload.manifest,
      "-p",
      workload.pkg,
      "--profile",
      profile,
      "--mires-root",
      REPO_ROOT,
      "--out-dir",
      outDir,
      "--target-dir",
      targetDir,
      "--message-format",
      "json",
    ],
    { cwd: REPO_ROOT, env, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 },
  );
  const buildMs = Date.now() - started;
  if (verbose || res.status !== 0) {
    if (res.stderr) process.stderr.write(res.stderr);
  }
  if (res.status !== 0) {
    throw new Error(
      `cargo-mires build failed for ${workload.name} [${profile}] (exit ${res.status}):\n${res.stdout}\n${res.stderr}`,
    );
  }

  const stderr = res.stderr || "";
  const fatStrMatch = stderr.match(/\[str-prov\] result: fat_str=(true|false)/);
  const witnessMatches = [...stderr.matchAll(/\[witness\] recorded=(\d+) failed=(\d+)/g)];
  const lastWitness = witnessMatches[witnessMatches.length - 1];
  const witnesses = lastWitness
    ? { recorded: Number(lastWitness[1]), failed: Number(lastWitness[2]) }
    : null;
  if (assertZeroWitnessFailures && witness === "1" && witnesses && witnesses.failed > 0) {
    throw new Error(
      `Witness verification reported ${witnesses.failed} failure(s) out of ${witnesses.recorded} recorded on ${workload.name} [${profile}]`,
    );
  }
  const sizes = measureDirJsBytes(outDir);
  const entryPath = path.join(outDir, `${workload.pkg}.mjs`);
  const entryText = fs.readFileSync(entryPath, "utf8");
  const fatStr = fatStrMatch
    ? fatStrMatch[1] === "true"
    : /\$fs\$h|fstr_out|fstr_str_in/.test(entryText);

  return {
    outDir,
    entryPath,
    buildMs,
    fatStr,
    witnesses,
    sizes,
  };
}

function writeHarnessScripts() {
  const dir = path.join(WORK_DIR, "harnesses");
  fs.mkdirSync(dir, { recursive: true });

  const wasmHarness = path.join(dir, "run-wasm.mjs");
  fs.writeFileSync(
    wasmHarness,
    `import fs from "node:fs";
import { performance } from "node:perf_hooks";

const [wasmPath, warmupStr, samplesStr, batchStr] = process.argv.slice(2);
const warmup = Number(warmupStr);
const samples = Number(samplesStr);
const batch = Number(batchStr);

const bytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(bytes);
const { bench_checksum, bench_run } = instance.exports;

const checksum = bench_checksum() >>> 0;
for (let i = 0; i < warmup; i++) {
  bench_run(batch);
}
let batchChecksum = 0;
const perIter = [];
for (let i = 0; i < samples; i++) {
  const t0 = performance.now();
  batchChecksum = bench_run(batch) >>> 0;
  const elapsed = performance.now() - t0;
  perIter.push(elapsed / batch);
}
perIter.sort((a, b) => a - b);
const pct = (p) => perIter[Math.min(perIter.length - 1, Math.round((perIter.length - 1) * p))];
const median_ms = pct(0.5);
const p95_ms = pct(0.95);
const ops_per_sec = median_ms > 0 ? 1000 / median_ms : 0;
console.log(JSON.stringify({ checksum, batch_checksum: batchChecksum, batch_iters: batch, median_ms, p95_ms, ops_per_sec }));
`,
  );

  const miresCrateHarness = path.join(dir, "run-mires-crate.mjs");
  fs.writeFileSync(
    miresCrateHarness,
    `import { pathToFileURL } from "node:url";

const [entryPath, warmupStr, samplesStr, batchStr] = process.argv.slice(2);
const warmup = Number(warmupStr);
const samples = Number(samplesStr);
const batch = Number(batchStr);

const mod = await import(pathToFileURL(entryPath).href);
const benchChecksum = mod.bench_checksum ?? mod.benchChecksum;
const benchRun = mod.bench_run ?? mod.benchRun;
if (typeof benchChecksum !== "function" || typeof benchRun !== "function") {
  throw new Error("Expected bench_checksum and bench_run exports from " + entryPath + "; got: " + Object.keys(mod).join(", "));
}

const checksum = benchChecksum() >>> 0;
for (let i = 0; i < warmup; i++) {
  benchRun(batch);
}
let batchChecksum = 0;
const perIter = [];
for (let i = 0; i < samples; i++) {
  const t0 = performance.now();
  batchChecksum = benchRun(batch) >>> 0;
  const elapsed = performance.now() - t0;
  perIter.push(elapsed / batch);
}
perIter.sort((a, b) => a - b);
const pct = (p) => perIter[Math.min(perIter.length - 1, Math.round((perIter.length - 1) * p))];
const median_ms = pct(0.5);
const p95_ms = pct(0.95);
const ops_per_sec = median_ms > 0 ? 1000 / median_ms : 0;
console.log(JSON.stringify({ checksum, batch_checksum: batchChecksum, batch_iters: batch, median_ms, p95_ms, ops_per_sec }));
`,
  );

  const ffiCoreHarness = path.join(dir, "run-ffi-core.mjs");
  fs.writeFileSync(
    ffiCoreHarness,
    `import { pathToFileURL } from "node:url";

const [entryPath, warmupStr, samplesStr, batchStr] = process.argv.slice(2);
const warmup = Number(warmupStr);
const samples = Number(samplesStr);
const batch = Number(batchStr);

const mod = await import(pathToFileURL(entryPath).href);
const enc = new TextEncoder();

function fnv1aStep(h, str) {
  const bytes = enc.encode(str);
  for (let i = 0; i < bytes.length; i++) {
    h = Math.imul((h ^ bytes[i]) >>> 0, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function makeExprTree(depth) {
  if (depth === 0) {
    return { TAG: "Add", _0: { TAG: "Var", _0: "x" }, _1: { TAG: "Lit", _0: 7 } };
  }
  if (depth % 2 === 0) {
    return {
      TAG: "Let",
      name: "x",
      val: { TAG: "Add", _0: { TAG: "Lit", _0: depth }, _1: { TAG: "Var", _0: "x" } },
      body: makeExprTree(depth - 1),
    };
  }
  return {
    TAG: "Add",
    _0: { TAG: "Neg", _0: { TAG: "Lit", _0: depth * 3 } },
    _1: makeExprTree(depth - 1),
  };
}

function makeTreeNode(depth) {
  if (depth === 0) {
    return { label: "leaf", children: [] };
  }
  return {
    label: "n" + depth,
    next: { label: "s" + depth, children: [] },
    children: [makeTreeNode(depth - 1), makeTreeNode(depth - 1)],
  };
}

const cbZero = () => 7;
const cbTransform = (x) => (Math.imul(x, 3) + 1) | 0;
const cbHook = (x, tag) => (x + tag.length) | 0;
const cbPipeline = [(x) => (x + 10) | 0, (x) => Math.imul(x, 2) | 0];

function ffiCoreOnce() {
  let h = 0x811c9dc5 >>> 0;

  // 1. Nested struct + enum + Option + Vec + Result
  const outUser = mod.roundtripUser({
    userId: 42,
    displayName: "Alice",
    type: "admin",
    priority: "High",
    homeAddress: { streetName: "10 Downing St", postalCode: "SW1A", country: "gb" },
    backupAddress: { streetName: "221B Baker St", country: "uk" },
    tags: ["core", "bench"],
    scoreResult: { TAG: "Ok", _0: 90 },
  });
  h = (h + (outUser.userId >>> 0)) >>> 0;
  h = fnv1aStep(h, outUser.displayName);
  h = fnv1aStep(h, outUser.homeAddress.country);
  h = (h + outUser.tags.length) >>> 0;
  if (outUser.scoreResult.TAG === "Ok") {
    h = (h + (outUser.scoreResult._0 >>> 0)) >>> 0;
  }

  // 2. Recursive Box<ExprTree>
  const [evalRes, exprBack] = mod.evalAndRoundtripExpr(makeExprTree(6));
  const lo = Number(BigInt.asUintN(32, evalRes));
  const hi = Number(BigInt.asUintN(32, evalRes >> 32n));
  h = (h + ((lo ^ hi) >>> 0)) >>> 0;
  if (exprBack.TAG === "Let") {
    h = fnv1aStep(h, exprBack.name);
  }

  // 3. Recursive Option<Box<TreeNode>> + Vec<TreeNode>
  const [nodeCount, treeBack] = mod.roundtripTree(makeTreeNode(3));
  h = (h + Math.imul(nodeCount, 17)) >>> 0;
  h = fnv1aStep(h, treeBack.label);

  // 4. HashMap<String, ValidationError>
  const outMap = mod.hashmapStructParity(
    {
      alpha: { errorCode: 400, detailMsg: "bad" },
      beta: { errorCode: 404, detailMsg: "missing" },
    },
    "gamma",
    422,
    "invalid",
  );
  const mapLen = Object.keys(outMap).length;
  h = (h + Math.imul(mapLen, 29)) >>> 0;
  if (outMap.gamma) {
    h = (h + (outMap.gamma.errorCode >>> 0)) >>> 0;
    h = fnv1aStep(h, outMap.gamma.detailMsg);
  }

  // 5. HashSet<String> + BTreeSet<i32>
  const outSset = mod.hashsetStrParity(new Set(["rust", "js"]), "mires");
  h = (h + outSset.size) >>> 0;

  const outIset = mod.btreesetI32Parity(new Set([3, 1, 4, 1, 5, 9, 2, 6]));
  for (const v of outIset) {
    h = (Math.imul(h, 31) + (v >>> 0)) >>> 0;
  }

  // 6. JsFn callback pipeline
  const cbSummary = mod.invokeCallbacks(10, cbZero, cbTransform, cbHook, cbPipeline);
  h = (h ^ Math.imul(cbSummary.total >>> 0, 0x9e3779b9)) >>> 0;
  return h >>> 0;
}

function runIters(n) {
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc = (acc + ((ffiCoreOnce() ^ i) >>> 0)) >>> 0;
  }
  return acc >>> 0;
}

const checksum = ffiCoreOnce();
for (let i = 0; i < warmup; i++) {
  runIters(batch);
}
let batchChecksum = 0;
const perIter = [];
for (let i = 0; i < samples; i++) {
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
console.log(JSON.stringify({ checksum, batch_checksum: batchChecksum, batch_iters: batch, median_ms, p95_ms, ops_per_sec }));
`,
  );

  return { wasmHarness, miresCrateHarness, ffiCoreHarness };
}

function runSubprocessJson(bin, args, label) {
  const res = spawnSync(bin, args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  if (res.status !== 0) {
    throw new Error(`${label} failed (exit ${res.status}):\n${res.stdout}\n${res.stderr}`);
  }
  const lines = res.stdout.trim().split("\n").filter(Boolean);
  return JSON.parse(lines[lines.length - 1]);
}

function fmtKB(bytes) {
  if (bytes == null) return "—";
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function fmtMs(ms) {
  if (ms == null) return "—";
  if (ms < 0.01) return `${(ms * 1000).toFixed(2)} µs`;
  if (ms < 1) return `${ms.toFixed(3)} ms`;
  return `${ms.toFixed(2)} ms`;
}

function fmtRatio(a, b) {
  if (a == null || b == null || b <= 0) return "—";
  return `${(a / b).toFixed(2)}×`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires Real-Crate Benchmark & Bundle-Size Scorecard");
  lines.push("");
  lines.push(`- **Commit**: \`${receipt.gitSha}\``);
  lines.push(`- **Rustc**: \`${receipt.rustc}\``);
  lines.push(`- **Host**: \`${receipt.host.platform}/${receipt.host.arch}\`, \`${receipt.host.cpu}\``);
  lines.push(
    `- **Engines**: ${receipt.engines.map((e) => `\`${e.name} ${e.version}\``).join(", ")}`,
  );
  lines.push(`- **Sampling**: ${receipt.sampling.warmup} warmup + ${receipt.sampling.samples} measured batches per run`);
  const verified = receipt.verifiedTargets ?? [];
  const parityText = !receipt.parityPassed
    ? "FAIL"
    : verified.length >= 2
      ? `PASS (100% checksum match across ${verified.join(", ")})`
      : verified.length === 1
        ? `SINGLE-TARGET (${verified[0]} only; no cross-target parity run)`
        : "NOT RUN (no timed targets executed)";
  lines.push(`- **Parity**: ${parityText}`);
  lines.push("");

  const profiles = receipt.profiles?.length ? receipt.profiles : DEFAULT_PROFILES;
  const timedProfiles = receipt.timedProfiles?.length ? receipt.timedProfiles : profiles;

  lines.push("## 1. Bundle Sizes (Raw / Gzip-9 / Brotli-11)");
  lines.push("");
  const sizeHeaders = [
    "Workload",
    "`fat_str`",
    ...profiles.map((p) => `\`${p}\` (raw / gz / br)`),
    "LLVM `wasm32` (raw / gz / br)",
  ];
  lines.push(`| ${sizeHeaders.join(" | ")} |`);
  lines.push(`| ${sizeHeaders.map((_, idx) => (idx === 0 ? ":---" : ":---:")).join(" | ")} |`);
  for (const w of receipt.results) {
    const fmtTriple = (s) =>
      s ? `${fmtKB(s.raw)} / ${fmtKB(s.gzip9)} / ${fmtKB(s.brotli11)}` : "—";
    const sWasm = w.wasm32?.sizes;
    let fatStrVal;
    for (const p of profiles) {
      if (w.mires[p]?.fatStr !== undefined) {
        fatStrVal = w.mires[p].fatStr;
        break;
      }
    }
    const profileCells = profiles.map((p) => fmtTriple(w.mires[p]?.sizes));
    const wasmSizeCell = w.isFfi
      ? "n/a (JS FFI)"
      : w.hasWasm === false
        ? "n/a (wasm-bindgen)"
        : fmtTriple(sWasm);
    lines.push(
      `| \`${w.name}\` | \`${fatStrVal}\` | ${profileCells.join(" | ")} | ${wasmSizeCell} |`,
    );
  }
  lines.push("");

  lines.push("## 2. Execution Time — Median (p95) per Iteration");
  lines.push("");
  const engineCols = receipt.engines.map((e) => e.name);
  const shortProfileLabel = (p) => p.replace(/^release-/, "");
  const primaryProfile = timedProfiles.includes("release-speed")
    ? "release-speed"
    : timedProfiles[0];
  const headerCols = [
    "Workload",
    "Native `rustc -O`",
    "LLVM `wasm32` (Node)",
    ...timedProfiles.flatMap((p) =>
      engineCols.map((e) => `Mires ${shortProfileLabel(p)} (${e})`),
    ),
    `${shortProfileLabel(primaryProfile)} (Node) / wasm32`,
  ];
  lines.push(`| ${headerCols.join(" | ")} |`);
  lines.push(`| ${headerCols.map((_, idx) => (idx === 0 ? ":---" : "---:")).join(" | ")} |`);

  for (const w of receipt.results) {
    const fmtCell = (r) => (r ? `${fmtMs(r.median_ms)} (${fmtMs(r.p95_ms)})` : "—");
    const nat = w.native;
    const wasm = w.wasm32?.timing;
    const miresCells = timedProfiles.flatMap((p) =>
      engineCols.map((e) => fmtCell(w.mires[p]?.timings?.[e])),
    );
    const nodePrimary = w.mires[primaryProfile]?.timings?.node?.median_ms;
    const ratio = w.isFfi || w.hasWasm === false ? "n/a" : fmtRatio(nodePrimary, wasm?.median_ms);
    const wasmTimingCell = w.isFfi
      ? "n/a (JS FFI)"
      : w.hasWasm === false
        ? "n/a (wasm-bindgen)"
        : fmtCell(wasm);
    lines.push(
      `| \`${w.name}\` | ${fmtCell(nat)} | ${wasmTimingCell} | ${miresCells.join(" | ")} | ${ratio} |`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

function main() {
  const cfg = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(cfg.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${cfg.cargoMires}. Pass --cargo-mires <path> or run 'unset CARGO_INCREMENTAL && bash scripts/build.sh --locked' from the Mires repository root.`,
    );
  }

  const engines = resolveEngines(cfg.explicitEngines);
  const nodeEngine = engines.find((e) => e.name === "node") ?? resolveEngines(["node"])[0];
  fs.mkdirSync(WORK_DIR, { recursive: true });
  fs.mkdirSync(path.dirname(cfg.jsonPath), { recursive: true });

  const harnesses = writeHarnessScripts();
  const timedProfiles = cfg.timeAllProfiles
    ? cfg.profiles
    : cfg.profiles.filter((p) => p !== "release-size");
  if (timedProfiles.length === 0) timedProfiles.push(...cfg.profiles);

  console.log(
    `==> Mires Real-Crate Benchmark Suite (${cfg.workloads.length} workloads, profiles=${cfg.profiles.join(",")}, engines=${engines.map((e) => e.name).join(",")})`,
  );

  let nativeInfo = null;
  if (cfg.includeNative && cfg.workloads.some((w) => w.hasNative !== false)) {
    console.log("==> Building native rustc -O reference (bench_native)...");
    nativeInfo = buildNative(cfg.verbose);
  }

  const results = [];
  let parityPassed = true;
  const verifiedTargets = new Set();

  for (const w of cfg.workloads) {
    const batch = cfg.itersOverride ?? w.defaultBatch;
    console.log(`\n=== [${w.name}] (${w.archPath}, batch=${batch}) ===`);
    const entry = {
      name: w.name,
      pkg: w.pkg,
      archPath: w.archPath,
      expectedFatStr: w.expectedFatStr,
      isFfi: w.isFfi,
      hasWasm: w.hasWasm !== false,
      batchIters: batch,
      native: null,
      wasm32: null,
      mires: {},
      checksum: null,
      batchChecksum: null,
      parityOk: true,
    };

    if (nativeInfo && w.hasNative !== false) {
      const nat = runNativeBench(nativeInfo.bin, w.name, cfg.warmup, cfg.samples, batch);
      entry.native = nat;
      entry.checksum = nat.checksum;
      entry.batchChecksum = nat.batch_checksum;
      verifiedTargets.add("Native");
      console.log(
        `  native:  ${fmtMs(nat.median_ms)} (p95 ${fmtMs(nat.p95_ms)}, ${Math.round(nat.ops_per_sec)} ops/s) checksum=${nat.checksum}`,
      );
    }

    if (cfg.includeWasm && !w.isFfi && w.hasWasm !== false) {
      const builtWasm = buildWasm(w, cfg.verbose);
      const timing = runSubprocessJson(
        nodeEngine.bin,
        [harnesses.wasmHarness, builtWasm.wasmPath, String(cfg.warmup), String(cfg.samples), String(batch)],
        `wasm32:${w.name}`,
      );
      if (entry.checksum !== null && timing.checksum !== entry.checksum) {
        parityPassed = false;
        entry.parityOk = false;
        throw new Error(
          `CHECKSUM MISMATCH on wasm32:${w.name}: expected ${entry.checksum}, got ${timing.checksum}`,
        );
      }
      if (entry.batchChecksum !== null && timing.batch_checksum !== entry.batchChecksum) {
        parityPassed = false;
        entry.parityOk = false;
        throw new Error(
          `BATCH CHECKSUM MISMATCH on wasm32:${w.name}: expected ${entry.batchChecksum}, got ${timing.batch_checksum}`,
        );
      }
      entry.checksum ??= timing.checksum;
      entry.batchChecksum ??= timing.batch_checksum;
      verifiedTargets.add("LLVM wasm32");
      entry.wasm32 = {
        buildMs: builtWasm.buildMs,
        sizes: builtWasm.sizes,
        timing,
      };
      console.log(
        `  wasm32:  ${fmtMs(timing.median_ms)} (p95 ${fmtMs(timing.p95_ms)}, ${Math.round(timing.ops_per_sec)} ops/s) size=${fmtKB(builtWasm.sizes.raw)} / gz ${fmtKB(builtWasm.sizes.gzip9)} / br ${fmtKB(builtWasm.sizes.brotli11)}`,
      );
    }

    for (const profile of cfg.profiles) {
      const built = buildMires(
        cfg.cargoMires,
        w,
        profile,
        cfg.witness,
        cfg.assertZeroWitnessFailures,
        cfg.verbose,
      );
      const profRecord = {
        buildMs: built.buildMs,
        fatStr: built.fatStr,
        witnesses: built.witnesses,
        sizes: built.sizes,
        timings: {},
      };
      if (built.fatStr !== w.expectedFatStr) {
        console.warn(
          `  WARN: ${w.name} [${profile}] fat_str=${built.fatStr} (expected ${w.expectedFatStr})`,
        );
      }
      const witnessNote = built.witnesses
        ? ` witnesses=${built.witnesses.recorded}/${built.witnesses.failed}fail`
        : "";
      console.log(
        `  mires[${profile}]: fat_str=${built.fatStr}${witnessNote} size=${fmtKB(built.sizes.raw)} / gz ${fmtKB(built.sizes.gzip9)} / br ${fmtKB(built.sizes.brotli11)} (build ${built.buildMs}ms)`,
      );

      if (w.nodeModulesDir) {
        const linkPath = path.join(built.outDir, "node_modules");
        if (!fs.existsSync(linkPath)) {
          fs.symlinkSync(w.nodeModulesDir, linkPath, "dir");
        }
      }

      if (timedProfiles.includes(profile)) {
        const script = w.customHarness
          ? w.customHarness
          : w.isFfi
            ? harnesses.ffiCoreHarness
            : harnesses.miresCrateHarness;
        for (const eng of engines) {
          const timing = runSubprocessJson(
            eng.bin,
            eng.runArgs(script, [
              built.entryPath,
              String(cfg.warmup),
              String(cfg.samples),
              String(batch),
            ]),
            `mires:${w.name}:${profile}:${eng.name}`,
          );
          if (entry.checksum !== null && timing.checksum !== entry.checksum) {
            parityPassed = false;
            entry.parityOk = false;
            throw new Error(
              `CHECKSUM MISMATCH on mires:${w.name}:${profile}:${eng.name}: expected ${entry.checksum}, got ${timing.checksum}`,
            );
          }
          if (entry.batchChecksum !== null && timing.batch_checksum !== entry.batchChecksum) {
            parityPassed = false;
            entry.parityOk = false;
            throw new Error(
              `BATCH CHECKSUM MISMATCH on mires:${w.name}:${profile}:${eng.name}: expected ${entry.batchChecksum}, got ${timing.batch_checksum}`,
            );
          }
          entry.checksum ??= timing.checksum;
          entry.batchChecksum ??= timing.batch_checksum;
          verifiedTargets.add(`Mires[${profile}/${eng.name}]`);
          profRecord.timings[eng.name] = timing;
          console.log(
            `    ${eng.name.padEnd(4)}: ${fmtMs(timing.median_ms)} (p95 ${fmtMs(timing.p95_ms)}, ${Math.round(timing.ops_per_sec)} ops/s)`,
          );
        }
      }
      entry.mires[profile] = profRecord;
    }

    results.push(entry);
  }

  const receipt = {
    schema: 1,
    timestamp: new Date().toISOString(),
    gitSha: getCmdOut("git", ["rev-parse", "--short", "HEAD"]),
    rustc: getCmdOut("rustc", ["--version"]),
    host: {
      platform: process.platform,
      arch: process.arch,
      cpu: os.cpus()[0]?.model ?? "unknown",
      cpus: os.cpus().length,
    },
    engines: engines.map((e) => ({ name: e.name, version: e.version })),
    profiles: cfg.profiles,
    timedProfiles,
    sampling: {
      warmup: cfg.warmup,
      samples: cfg.samples,
      itersOverride: cfg.itersOverride,
    },
    parityPassed,
    verifiedTargets: Array.from(verifiedTargets),
    results,
  };

  fs.writeFileSync(cfg.jsonPath, `${JSON.stringify(receipt, null, 2)}\n`);
  const scorecard = renderScorecard(receipt);
  fs.writeFileSync(cfg.scorecardPath, scorecard);

  console.log(`\n==> Wrote receipt:   ${path.relative(REPO_ROOT, cfg.jsonPath)}`);
  console.log(`==> Wrote scorecard: ${path.relative(REPO_ROOT, cfg.scorecardPath)}`);
}

main();
