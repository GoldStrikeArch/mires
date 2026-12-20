#!/usr/bin/env node
// Bitboard Chess `perft` Conformance Suite (`#![forbid(unsafe_code)]`) Differential Runner for Mires.
//
// Compiles & runs `oracle/chess-perft` (zero-dependency, 100% `#![forbid(unsafe_code)]`)
// natively via `rustc` (`cargo test -- --show-output`) and under `cargo-mires` across
// `--profiles dev,release-size,release-speed` (with `MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`)
// and `--engines node,bun` (plus optional `deno`).
//
// Performs strict byte-for-byte / line-by-line stdout parity diffing between native `rustc`
// and each `(profile, engine)` run across all 6 Chess Programming Wiki canonical perft positions
// (+ Position 4 mirrored & Zobrist/state invariant checks), writes:
//   - build/oracle/chess-perft-receipt.json
//   - build/oracle/chess-perft-scorecard.md
// and exits non-zero on ANY divergence, compilation failure, witness failure, or runtime error.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const MIRES_ROOT = process.env.MIRES_ROOT
  ? path.resolve(process.env.MIRES_ROOT)
  : REPO_ROOT;
const SUITE_DIR = path.join(__dirname, "chess-perft");
const MANIFEST_PATH = path.join(SUITE_DIR, "Cargo.toml");
const WORK_DIR = path.join(REPO_ROOT, "target", "oracle-work", "chess-perft");

const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const PROFILE_ALIASES = {
  release: "release-speed",
};
const VALID_ENGINES = ["node", "bun", "deno"];

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}

function parseArgs(argv) {
  let profiles = ["dev", "release-size", "release-speed"];
  let enginesArg = "node,bun";
  let requireEngines = [];
  let only = null;
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let witnessStrict = process.env.MIRES_WITNESS_STRICT ?? "1";
  let outDir = path.join(REPO_ROOT, "build", "oracle");
  let miresRoot = MIRES_ROOT;
  let cargoMires = null;
  let verbose = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--profiles" && i + 1 < argv.length) {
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
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i].trim();
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length).trim();
    } else if (a === "--witness-strict" && i + 1 < argv.length) {
      witnessStrict = argv[++i].trim();
    } else if (a.startsWith("--witness-strict=")) {
      witnessStrict = a.slice("--witness-strict=".length).trim();
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--mires-root" && i + 1 < argv.length) {
      miresRoot = path.resolve(argv[++i]);
    } else if (a.startsWith("--mires-root=")) {
      miresRoot = path.resolve(a.slice("--mires-root=".length));
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node oracle/run-chess-perft.mjs [OPTIONS]

Options:
  --profiles <p1,p2,...>     Profiles: ${CANONICAL_PROFILES.join(", ")} (default: dev,release-size,release-speed)
  --engines <auto|e1,e2,...> JS engines: node,bun,deno or auto (default: node,bun)
  --require-engines <csv>    Fail if any listed engine is not installed
  --only <t1,t2,...>         Run only specific integration test target(s)
  --witness <0|1>            Set MIRES_WITNESS_CHECK (default: 1)
  --witness-strict <0|1>     Set MIRES_WITNESS_STRICT (default: 1)
  --out-dir <path>           Output directory (default: build/oracle)
  --mires-root <path>        Mires root directory (default: $MIRES_ROOT or repo root)
  --cargo-mires <path>       Path to cargo-mires binary
  -v, --verbose              Print verbose build and test output
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (witness !== "0" && witness !== "1") {
    throw new Error(`Invalid --witness '${witness}'; expected '0' or '1'`);
  }
  if (witnessStrict !== "0" && witnessStrict !== "1") {
    throw new Error(`Invalid --witness-strict '${witnessStrict}'; expected '0' or '1'`);
  }

  const selectedProfiles = [];
  for (const raw of profiles) {
    const p = normalizeProfile(raw);
    if (!CANONICAL_PROFILES.includes(p)) {
      throw new Error(
        `Unsupported profile '${raw}'; expected one of: ${CANONICAL_PROFILES.join(", ")}`,
      );
    }
    if (!selectedProfiles.includes(p)) {
      selectedProfiles.push(p);
    }
  }
  if (selectedProfiles.length === 0) {
    throw new Error("At least one profile must be selected via --profiles");
  }

  let requestedEngines = null;
  if (enginesArg !== "auto") {
    requestedEngines = enginesArg.split(",").map((s) => s.trim()).filter(Boolean);
    if (requestedEngines.length === 0) {
      throw new Error("--engines must specify 'auto' or at least one engine");
    }
    for (const e of requestedEngines) {
      if (!VALID_ENGINES.includes(e)) {
        throw new Error(`Unsupported engine '${e}'; expected one of: ${VALID_ENGINES.join(", ")}`);
      }
    }
  }
  for (const e of requireEngines) {
    if (!VALID_ENGINES.includes(e)) {
      throw new Error(
        `Unsupported --require-engines entry '${e}'; expected one of: ${VALID_ENGINES.join(", ")}`,
      );
    }
  }

  const resolvedCargoMires =
    cargoMires ??
    path.join(
      miresRoot,
      "target",
      "release",
      process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires",
    );

  return {
    profiles: selectedProfiles,
    requestedEngines,
    requireEngines,
    only,
    witness,
    witnessStrict,
    outDir,
    miresRoot,
    cargoMires: resolvedCargoMires,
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

function resolveEngines(requestedEngines, requireEngines) {
  const specs = {
    node: {
      bin: process.execPath || whichBinary("node"),
      versionArgs: ["--version"],
      runArgs: (harness, modPath) => [harness, modPath],
    },
    bun: {
      bin: whichBinary("bun", ["/opt/homebrew/bin/bun", "/usr/local/bin/bun"]),
      versionArgs: ["--version"],
      runArgs: (harness, modPath) => [harness, modPath],
    },
    deno: {
      bin: whichBinary("deno", ["/opt/homebrew/bin/deno", "/usr/local/bin/deno"]),
      versionArgs: ["--version"],
      runArgs: (harness, modPath) => [
        "run",
        "--no-lock",
        "--allow-read",
        "--allow-env",
        "--node-modules-dir=manual",
        harness,
        modPath,
      ],
    },
  };

  const detected = {};
  for (const name of VALID_ENGINES) {
    const bin = specs[name].bin;
    if (!bin) {
      detected[name] = { name, available: false, bin: null, version: null };
      continue;
    }
    const ver = spawnSync(bin, specs[name].versionArgs, { encoding: "utf8" });
    const firstLine = (ver.stdout || "").split("\n")[0]?.trim() || "unknown";
    detected[name] = {
      name,
      available: ver.status === 0,
      bin,
      version: firstLine,
      runArgs: specs[name].runArgs,
    };
  }

  for (const req of requireEngines) {
    if (!detected[req]?.available) {
      throw new Error(`Required JS engine '${req}' is not installed or not executable.`);
    }
  }

  const desiredNames = requestedEngines ?? VALID_ENGINES;
  const active = [];
  const skipped = [];
  for (const name of desiredNames) {
    if (detected[name].available) {
      active.push(detected[name]);
    } else {
      skipped.push(detected[name]);
    }
  }
  if (active.length === 0) {
    throw new Error(
      `None of the requested JS engines (${desiredNames.join(", ")}) are installed.`,
    );
  }
  return { active, skipped };
}

function getToolchainChannel() {
  const tcPath = path.join(REPO_ROOT, "rust-toolchain.toml");
  if (fs.existsSync(tcPath)) {
    const m = fs.readFileSync(tcPath, "utf8").match(/channel\s*=\s*"([^"]+)"/);
    if (m) return m[1];
  }
  return "nightly-2026-12-14";
}

function getRustcVersion(channel) {
  const res = spawnSync("rustc", [`+${channel}`, "--version"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function getGitSha() {
  const res = spawnSync("git", ["rev-parse", "--short", "HEAD"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function verifyForbidUnsafeCode() {
  const checked = [];
  const violations = [];
  const stack = [path.join(SUITE_DIR, "src"), path.join(SUITE_DIR, "tests")];
  while (stack.length > 0) {
    const dir = stack.pop();
    if (!fs.existsSync(dir)) continue;
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        stack.push(fullPath);
        continue;
      }
      if (!entry.isFile() || !entry.name.endsWith(".rs")) continue;
      const src = fs.readFileSync(fullPath, "utf8");
      const firstCodeLine = src
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find((l) => l.length > 0 && !l.startsWith("//"));
      checked.push(path.relative(REPO_ROOT, fullPath));
      if (firstCodeLine !== "#![forbid(unsafe_code)]") {
        violations.push(
          `${path.relative(REPO_ROOT, fullPath)}: first attribute is ${JSON.stringify(firstCodeLine)}`,
        );
      }
    }
  }
  checked.sort();
  if (checked.length === 0) {
    throw new Error(`No Rust source files found under ${SUITE_DIR}`);
  }
  if (violations.length > 0) {
    throw new Error(
      `#![forbid(unsafe_code)] policy violated:\n  ${violations.join("\n  ")}`,
    );
  }
  return checked;
}

function discoverTestTargets(only) {
  const testsDir = path.join(SUITE_DIR, "tests");
  let targets = fs
    .readdirSync(testsDir)
    .filter((f) => f.endsWith(".rs"))
    .map((f) => f.slice(0, -3))
    .sort();
  if (only && only.length > 0) {
    targets = targets.filter((t) => only.some((f) => t === f || t.includes(f)));
    if (targets.length === 0) {
      throw new Error(`--only (${only.join(",")}) matched zero test targets in ${testsDir}`);
    }
  }
  return targets;
}

function stripAnsi(s) {
  return s.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "");
}

function flushCapturedStdout(map, name, buf) {
  while (buf.length > 0 && buf[buf.length - 1] === "") {
    buf.pop();
  }
  if (buf.length > 0) {
    map.set(name, buf.join("\n"));
  } else {
    map.set(name, "");
  }
  buf.length = 0;
}

function parseSingleTestLine(trimmed) {
  if (!trimmed.startsWith("test ")) return null;
  const rest = trimmed.slice(5);
  const sep = rest.lastIndexOf(" ... ");
  if (sep === -1) return null;
  const lhs = rest.slice(0, sep);
  const rhs = rest.slice(sep + 5);
  const isShouldPanic = lhs.endsWith(" - should panic");
  const name = (isShouldPanic ? lhs.slice(0, -" - should panic".length) : lhs).trim();
  const validName = name.length > 0 && !/\s/.test(name);
  let outcome = null;
  if (rhs === "ok" || (validName && rhs.endsWith("ok"))) outcome = "ok";
  else if (rhs === "FAILED" || (validName && rhs.endsWith("FAILED"))) outcome = "FAILED";
  else if (rhs === "ignored" || rhs.startsWith("ignored,") || (validName && rhs.endsWith("ignored"))) {
    outcome = "ignored";
  }
  if (!outcome) return null;
  return { name, outcome };
}

function parseRefLibtestResults(stdout, targetName) {
  const outcomes = new Map();
  const testStdout = new Map();
  let state = "running";
  let activeName = null;
  const activeLines = [];

  for (const rawLine of stdout.split(/\r?\n/)) {
    const noCr = stripAnsi(rawLine).replace(/\r$/, "");
    const trimmed = noCr.trim();
    if (/^running \d+ tests?$/.test(trimmed)) {
      if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
      activeName = null;
      state = "running";
      continue;
    }
    if (trimmed.startsWith("test result: ")) {
      if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
      activeName = null;
      state = "summary";
      continue;
    }
    if (trimmed === "successes:" || trimmed === "failures:") {
      if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
      activeName = null;
      state = state === "running" ? "outputs" : "summary";
      continue;
    }
    if (state === "running") {
      const parsed = parseSingleTestLine(trimmed);
      if (parsed) {
        outcomes.set(parsed.name, parsed.outcome);
      }
    } else if (state === "outputs") {
      const hdr = trimmed.match(/^---- (.+) stdout ----$/);
      if (hdr) {
        if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
        activeName = hdr[1].trim();
        activeLines.length = 0;
      } else if (activeName) {
        activeLines.push(noCr);
      }
    }
  }
  if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
  return { targetName, outcomes, testStdout };
}

function parseMiresLibtestResults(stdout, targetName) {
  const outcomes = new Map();
  const testStdout = new Map();
  let inTestBody = false;
  const pending = [];
  for (const rawLine of stdout.split(/\r?\n/)) {
    const noCr = stripAnsi(rawLine).replace(/\r$/, "");
    const trimmed = noCr.trim();
    if (/^running \d+ tests?$/.test(trimmed)) {
      inTestBody = true;
      pending.length = 0;
      continue;
    }
    if (trimmed === "failures:" || trimmed === "successes:") {
      inTestBody = false;
      pending.length = 0;
      continue;
    }
    if (trimmed.startsWith("test result: ")) {
      inTestBody = false;
      pending.length = 0;
      continue;
    }
    const parsed = parseSingleTestLine(trimmed);
    if (parsed) {
      outcomes.set(parsed.name, parsed.outcome);
      if (inTestBody) {
        flushCapturedStdout(testStdout, parsed.name, pending);
      }
      continue;
    }
    if (inTestBody) {
      pending.push(noCr);
    }
  }
  return { targetName, outcomes, testStdout };
}

function parseSummaryMeta(stdoutText) {
  const lines = stdoutText ? stdoutText.split("\n") : [];
  let nodes = 0;
  let assertions = 0;
  let suite = null;
  let digest = null;
  for (const line of lines) {
    const m = line.match(
      /^SUMMARY\|([^|]+)\|nodes=(\d+)\|assertions=(\d+)\|digest=(0x[0-9a-f]+)$/,
    );
    if (m) {
      suite = m[1];
      nodes += Number(m[2]);
      assertions += Number(m[3]);
      digest = m[4];
    }
  }
  return { lineCount: lines.length, suite, nodes, assertions, digest };
}

function formatLineDiff(refOut, miresOut) {
  const refLines = refOut ? refOut.split("\n") : [];
  const miresLines = miresOut ? miresOut.split("\n") : [];
  const maxLen = Math.max(refLines.length, miresLines.length);
  const out = [];
  let mismatchCount = 0;
  for (let i = 0; i < maxLen; i++) {
    if (refLines[i] === miresLines[i]) continue;
    mismatchCount++;
    if (out.length < 30) {
      if (refLines[i] !== undefined) out.push(`  -native[${i + 1}]: ${refLines[i]}`);
      if (miresLines[i] !== undefined) out.push(`  +mires [${i + 1}]: ${miresLines[i]}`);
    }
  }
  if (mismatchCount > 15) {
    out.push(
      `  ... (${mismatchCount} total differing line(s); native=${refLines.length} lines, mires=${miresLines.length} lines)`,
    );
  }
  return out.join("\n");
}

function cleanCargoEnv(extra = {}) {
  const env = { ...process.env, CARGO_TERM_COLOR: "never", ...extra };
  delete env.CARGO_INCREMENTAL;
  delete env.RUSTUP_TOOLCHAIN;
  delete env.RUSTC_WRAPPER;
  return env;
}

function runNativeBaseline(channel, targets, release, verbose) {
  const started = Date.now();
  const mode = release ? "release" : "dev";
  const targetDir = path.join(WORK_DIR, "native-target");
  const outcomesByTarget = new Map();
  const stdoutByTarget = new Map();
  const testStats = [];
  let totalPassed = 0;
  let totalFailed = 0;
  let totalNodes = 0;
  let totalAssertions = 0;
  let totalStdoutLines = 0;

  const env = cleanCargoEnv();

  for (const target of targets) {
    const args = [
      `+${channel}`,
      "test",
      "--manifest-path",
      MANIFEST_PATH,
      "--target-dir",
      targetDir,
      "--color=never",
      "--test",
      target,
    ];
    if (release) args.push("--release");
    args.push("--", "--test-threads=1", "--show-output");

    const res = spawnSync("cargo", args, {
      cwd: REPO_ROOT,
      encoding: "utf8",
      env,
      maxBuffer: 64 * 1024 * 1024,
    });
    if (verbose) {
      if (res.stdout) process.stdout.write(res.stdout);
      if (res.stderr) process.stderr.write(res.stderr);
    }
    const parsed = parseRefLibtestResults(res.stdout || "", target);
    outcomesByTarget.set(target, parsed.outcomes);
    stdoutByTarget.set(target, parsed.testStdout);

    for (const [name, outcome] of parsed.outcomes.entries()) {
      if (outcome === "ok") totalPassed++;
      else if (outcome === "FAILED") totalFailed++;
      const out = parsed.testStdout.get(name) ?? "";
      const meta = parseSummaryMeta(out);
      totalNodes += meta.nodes;
      totalAssertions += meta.assertions;
      totalStdoutLines += meta.lineCount;
      testStats.push({
        target,
        test: name,
        suite: meta.suite,
        nodes: meta.nodes,
        assertions: meta.assertions,
        stdoutLines: meta.lineCount,
        digest: meta.digest,
      });
    }

    if (res.status !== 0 || totalFailed > 0 || parsed.outcomes.size === 0) {
      throw new Error(
        `Native rustc (${mode}) failed for target '${target}' (exit ${res.status}):\n${res.stdout}\n${res.stderr}`,
      );
    }
  }

  return {
    mode,
    durationMs: Date.now() - started,
    passed: totalPassed,
    failed: totalFailed,
    totalNodes,
    totalAssertions,
    totalStdoutLines,
    testStats,
    outcomesByTarget,
    stdoutByTarget,
  };
}

function parseWitnessLine(combinedOutput) {
  let recorded = 0;
  let failed = 0;
  let sawLine = false;
  for (const line of combinedOutput.split(/\r?\n/)) {
    const m = line.match(/\[witness\]\s+recorded=(\d+)\s+failed=(\d+)/);
    if (m) {
      sawLine = true;
      recorded += Number(m[1]);
      failed += Number(m[2]);
    }
  }
  return { sawLine, recorded, failed };
}

function compileMiresProfile(opts, profile, targets) {
  const started = Date.now();
  const targetDir = path.join(WORK_DIR, `mires-target-${profile}`);
  const args = [
    "test",
    "--no-run",
    "--manifest-path",
    MANIFEST_PATH,
    "--profile",
    profile,
    "--target-dir",
    targetDir,
    "--mires-root",
    opts.miresRoot,
  ];
  for (const t of targets) {
    args.push("--test", t);
  }
  if (opts.verbose) {
    args.push("--verbose");
  }

  const env = cleanCargoEnv({
    MIRES_ROOT: opts.miresRoot,
    MIRES_WITNESS_CHECK: opts.witness,
    MIRES_WITNESS_STRICT: opts.witnessStrict,
  });

  const res = spawnSync(opts.cargoMires, args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    env,
    maxBuffer: 64 * 1024 * 1024,
  });

  if (opts.verbose) {
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
  }

  const witnessStats = parseWitnessLine(`${res.stdout || ""}\n${res.stderr || ""}`);

  if (res.status !== 0) {
    throw new Error(
      `cargo-mires test --no-run (profile=${profile}) failed with exit ${res.status}:\n${res.stdout}\n${res.stderr}`,
    );
  }
  if (opts.witness === "1" && opts.witnessStrict === "1" && witnessStats.failed > 0) {
    throw new Error(
      `MIRES_WITNESS_STRICT violation on profile=${profile}: failed=${witnessStats.failed} witnesses`,
    );
  }

  const binaries = [];
  const lineRe = /^\s+([^\s]+)\s+\((.+)\)\s*$/;
  for (const line of (res.stdout || "").split(/\r?\n/)) {
    const m = line.match(lineRe);
    if (!m) continue;
    const targetName = m[1];
    const execPath = m[2];
    if (!targets.includes(targetName)) continue;
    if (!fs.existsSync(execPath)) {
      throw new Error(`Compiled test executable not found: ${execPath}`);
    }
    const rawBuf = fs.readFileSync(execPath);
    const gzipBuf = zlib.gzipSync(rawBuf, { level: 9 });
    const mjsPath = execPath.endsWith(".mjs") ? execPath : `${execPath}.mjs`;
    if (mjsPath !== execPath) {
      fs.copyFileSync(execPath, mjsPath);
    }
    binaries.push({
      targetName,
      execPath,
      mjsPath,
      rawBytes: rawBuf.length,
      gzipBytes: gzipBuf.length,
    });
  }

  if (binaries.length !== targets.length) {
    throw new Error(
      `Expected ${targets.length} compiled test binaries for profile=${profile}, found ${binaries.length} (${binaries.map((b) => b.targetName).join(", ")}).\nStdout:\n${res.stdout}`,
    );
  }

  return {
    profile,
    compileDurationMs: Date.now() - started,
    witnessStats,
    binaries,
  };
}

function writeEngineHarness() {
  fs.mkdirSync(WORK_DIR, { recursive: true });
  const harnessPath = path.join(WORK_DIR, "run-test-module.mjs");
  const harnessCode = `import process from "node:process";
import { pathToFileURL } from "node:url";

if (typeof globalThis.process === "undefined") {
  globalThis.process = process;
}

const modulePath = process.argv[2];
if (!modulePath) {
  console.error("run-test-module.mjs: missing compiled module path");
  process.exit(2);
}

globalThis.__mires_test_args = process.env.MIRES_TEST_ARGS ?? "";

const mod = await import(pathToFileURL(modulePath).href);
if (typeof mod.main !== "function") {
  console.error("run-test-module.mjs: compiled test module does not export main()");
  process.exit(2);
}

mod.main();

if (typeof process.exitCode === "number" && process.exitCode !== 0) {
  process.exit(process.exitCode);
}
`;
  fs.writeFileSync(harnessPath, harnessCode, "utf8");
  return harnessPath;
}

function executeEngine({ engine, harnessPath, compiled, nativeBaseline, verbose }) {
  const started = Date.now();
  const profile = compiled.profile;
  let passed = 0;
  let failed = 0;
  let parityMatchedLines = 0;
  let parityNodes = 0;
  let parityAssertions = 0;
  const failures = [];
  const perTarget = {};

  for (const bin of compiled.binaries) {
    const cmdArgs = engine.runArgs(harnessPath, bin.mjsPath);
    const res = spawnSync(engine.bin, cmdArgs, {
      cwd: REPO_ROOT,
      encoding: "utf8",
      env: { ...process.env, MIRES_TEST_ARGS: "" },
      timeout: 180_000,
      maxBuffer: 64 * 1024 * 1024,
    });

    const stdout = res.stdout || "";
    const stderr = res.stderr || "";
    if (verbose) {
      console.log(`--- [${profile}/${engine.name}] ${bin.targetName} ---`);
      if (stdout) process.stdout.write(stdout);
      if (stderr) process.stderr.write(stderr);
    }

    const parsed = parseMiresLibtestResults(stdout, bin.targetName);
    const nativeOutcomes = nativeBaseline.outcomesByTarget.get(bin.targetName) ?? new Map();
    const nativeStdout = nativeBaseline.stdoutByTarget.get(bin.targetName) ?? new Map();

    let tPassed = 0;
    let tFailed = 0;
    let tLines = 0;
    let tNodes = 0;
    let tAssertions = 0;

    for (const [testName, nativeOutcome] of nativeOutcomes.entries()) {
      const miresOutcome = parsed.outcomes.get(testName);
      if (!miresOutcome) {
        tFailed++;
        failed++;
        failures.push({
          target: bin.targetName,
          test: testName,
          kind: "missing",
          native: nativeOutcome,
          mires: null,
          exitCode: res.status,
          signal: res.signal,
          stderrSnippet: stderr.slice(0, 1200),
          stdoutSnippet: stdout.slice(-1200),
        });
        continue;
      }
      if (miresOutcome !== nativeOutcome) {
        tFailed++;
        failed++;
        failures.push({
          target: bin.targetName,
          test: testName,
          kind: "outcome-mismatch",
          native: nativeOutcome,
          mires: miresOutcome,
          exitCode: res.status,
          stderrSnippet: stderr.slice(0, 1200),
          stdoutSnippet: stdout.slice(-1200),
        });
        continue;
      }

      const refOut = nativeStdout.get(testName) ?? "";
      const miresOut = parsed.testStdout.get(testName) ?? "";
      if (refOut !== miresOut) {
        tFailed++;
        failed++;
        failures.push({
          target: bin.targetName,
          test: testName,
          kind: "stdout-parity-mismatch",
          native: nativeOutcome,
          mires: miresOutcome,
          exitCode: res.status,
          stdoutSnippet: formatLineDiff(refOut, miresOut),
        });
        continue;
      }

      const meta = parseSummaryMeta(miresOut);
      tPassed++;
      passed++;
      tLines += meta.lineCount;
      parityMatchedLines += meta.lineCount;
      tNodes += meta.nodes;
      parityNodes += meta.nodes;
      tAssertions += meta.assertions;
      parityAssertions += meta.assertions;
    }

    if (res.status !== 0 && tFailed === 0) {
      failed++;
      failures.push({
        target: bin.targetName,
        test: "<process>",
        kind: "nonzero-exit",
        exitCode: res.status,
        signal: res.signal,
        stderrSnippet: stderr.slice(0, 1200),
        stdoutSnippet: stdout.slice(-1200),
      });
    }

    perTarget[bin.targetName] = {
      passed: tPassed,
      failed: tFailed,
      parityMatchedLines: tLines,
      parityNodes: tNodes,
      parityAssertions: tAssertions,
      exitCode: res.status,
    };
  }

  return {
    profile,
    engine: engine.name,
    engineVersion: engine.version,
    durationMs: Date.now() - started,
    passed,
    failed,
    parityMatchedLines,
    parityNodes,
    parityAssertions,
    ok: failed === 0,
    perTarget,
    failures,
  };
}

function fmtKiB(bytes) {
  return `${(bytes / 1024).toFixed(1)} KiB`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires Chess `perft` Conformance Scorecard");
  lines.push("");
  lines.push(`- **Git SHA**: \`${receipt.gitSha}\``);
  lines.push(`- **Rustc**: \`${receipt.rustcVersion}\``);
  lines.push(
    `- **\`#![forbid(unsafe_code)]\` Verified**: ${receipt.forbidUnsafeFiles.length}/${receipt.forbidUnsafeFiles.length} files (zero external dependencies)`,
  );
  lines.push(
    `- **Witness Replay**: \`MIRES_WITNESS_CHECK=${receipt.witnessCheck}\`, \`MIRES_WITNESS_STRICT=${receipt.witnessStrict}\``,
  );
  lines.push(
    `- **Canonical \`perft\` Nodes Verified (per run)**: **${receipt.totalNodes.toLocaleString("en-US")}** nodes, **${receipt.totalAssertions}** CPW assertions across **${receipt.totalStdoutLines}** deterministic stdout lines`,
  );
  lines.push(`- **Overall Status**: **${receipt.ok ? "PASS (100% Byte-for-Byte Parity)" : "FAIL"}**`);
  lines.push("");

  lines.push("## Profile Build & Bundle Sizes");
  lines.push("");
  lines.push("| Profile | Compile Time | Witnesses (recorded / failed) | Raw JS Bundle | Gzip-9 Bundle |");
  lines.push("|---|---:|---:|---:|---:|");
  for (const profile of receipt.profiles) {
    const s = receipt.profileCompileStats[profile];
    if (!s) continue;
    lines.push(
      `| \`${profile}\` | ${(s.compileDurationMs / 1000).toFixed(2)}s | ${s.witnesses.recorded} / ${s.witnesses.failed} | ${fmtKiB(s.totalRawBytes)} (${s.totalRawBytes} B) | ${fmtKiB(s.totalGzipBytes)} (${s.totalGzipBytes} B) |`,
    );
  }
  lines.push("");

  lines.push("## Matrix Results (Byte-for-Byte Native vs. Mires Parity)");
  lines.push("");
  lines.push("| Profile | Engine | Version | Tests Passed | Failed | Verified Nodes | Exact Lines Matched | Duration | Status |");
  lines.push("|---|---|---|---:|---:|---:|---:|---:|---|");
  for (const run of receipt.runs) {
    lines.push(
      `| \`${run.profile}\` | \`${run.engine}\` | \`${run.engineVersion}\` | ${run.passed} | ${run.failed} | ${run.parityNodes.toLocaleString("en-US")} | ${run.parityMatchedLines} | ${(run.durationMs / 1000).toFixed(2)}s | ${run.ok ? "PASS" : "FAIL"} |`,
    );
  }
  lines.push("");

  if (receipt.skippedEngines.length > 0) {
    lines.push("## Unavailable Engines");
    lines.push("");
    for (const e of receipt.skippedEngines) {
      lines.push(`- \`${e.name}\`: not installed`);
    }
    lines.push("");
  }

  const refStats = receipt.native.release?.testStats ?? receipt.native.dev?.testStats ?? [];
  if (refStats.length > 0) {
    lines.push("## Conformance Breakdown by Position");
    lines.push("");
    lines.push("| Test | Suite Tag | Nodes Verified | Assertions | Stdout Lines | FNV-1a + Zobrist Digest |");
    lines.push("|---|---|---:|---:|---:|---|");
    for (const t of refStats) {
      lines.push(
        `| \`${t.test}\` | \`${t.suite ?? "-"}\` | ${t.nodes.toLocaleString("en-US")} | ${t.assertions} | ${t.stdoutLines} | \`${t.digest ?? "-"}\` |`,
      );
    }
    lines.push("");
  }

  const allFailures = receipt.runs.flatMap((r) =>
    r.failures.map((f) => ({ ...f, profile: r.profile, engine: r.engine })),
  );
  if (allFailures.length > 0) {
    lines.push("## Failures");
    lines.push("");
    for (const f of allFailures) {
      lines.push(
        `- \`[${f.profile}/${f.engine}] ${f.target}::${f.test}\` (${f.kind}: native=${f.native ?? "?"}, mires=${f.mires ?? "?"}, exit=${f.exitCode ?? "?"})`,
      );
      if (f.stdoutSnippet) {
        lines.push("  ```text");
        lines.push(f.stdoutSnippet.trim().split("\n").map((l) => `  ${l}`).join("\n"));
        lines.push("  ```");
      }
      if (f.stderrSnippet) {
        lines.push("  ```text");
        lines.push(f.stderrSnippet.trim().split("\n").map((l) => `  ${l}`).join("\n"));
        lines.push("  ```");
      }
    }
    lines.push("");
  }

  return `${lines.join("\n")}\n`;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));

  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Pass --cargo-mires <path> or run 'unset CARGO_INCREMENTAL && bash scripts/build.sh --locked' from the Mires repository root.`,
    );
  }

  const forbidUnsafeFiles = verifyForbidUnsafeCode();
  const channel = getToolchainChannel();
  const rustcVersion = getRustcVersion(channel);
  const gitSha = getGitSha();
  const { active: activeEngines, skipped: skippedEngines } = resolveEngines(
    opts.requestedEngines,
    opts.requireEngines,
  );
  const targets = discoverTestTargets(opts.only);
  const harnessPath = writeEngineHarness();

  console.log(
    `==> Mires Chess perft Conformance Suite (${forbidUnsafeFiles.length} #![forbid(unsafe_code)] files verified)`,
  );
  console.log(`    Targets:  ${targets.join(", ")}`);
  console.log(
    `    Profiles: ${opts.profiles.join(", ")} (MIRES_WITNESS_CHECK=${opts.witness}, MIRES_WITNESS_STRICT=${opts.witnessStrict})`,
  );
  console.log(
    `    Engines:  ${activeEngines.map((e) => `${e.name} (${e.version})`).join(", ")}${skippedEngines.length ? ` [skipped: ${skippedEngines.map((e) => e.name).join(", ")}]` : ""}`,
  );

  // 1) Native rustc baseline(s)
  const needNativeDev = opts.profiles.includes("dev");
  const needNativeRel = opts.profiles.some((p) => p !== "dev");
  const native = { dev: null, release: null };

  if (needNativeDev) {
    console.log("==> Running native rustc baseline (dev)...");
    native.dev = runNativeBaseline(channel, targets, false, opts.verbose);
    console.log(
      `    Native dev: ${native.dev.passed} tests, ${native.dev.totalNodes.toLocaleString("en-US")} nodes, ${native.dev.totalAssertions} assertions, ${native.dev.totalStdoutLines} stdout lines (${(native.dev.durationMs / 1000).toFixed(2)}s)`,
    );
  }
  if (needNativeRel) {
    console.log("==> Running native rustc baseline (release)...");
    native.release = runNativeBaseline(channel, targets, true, opts.verbose);
    console.log(
      `    Native release: ${native.release.passed} tests, ${native.release.totalNodes.toLocaleString("en-US")} nodes, ${native.release.totalAssertions} assertions, ${native.release.totalStdoutLines} stdout lines (${(native.release.durationMs / 1000).toFixed(2)}s)`,
    );
  }

  if (native.dev && native.release) {
    for (const target of targets) {
      const devMap = native.dev.stdoutByTarget.get(target) ?? new Map();
      const relMap = native.release.stdoutByTarget.get(target) ?? new Map();
      for (const [name, devOut] of devMap.entries()) {
        const relOut = relMap.get(name) ?? "";
        if (devOut !== relOut) {
          throw new Error(
            `Native dev vs release stdout diverged for ${target}::${name}:\n${formatLineDiff(devOut, relOut)}`,
          );
        }
      }
    }
  }

  const refMeta = native.release ?? native.dev;

  // 2) Compile each Mires profile and execute across every active engine
  const runs = [];
  const profileCompileStats = {};

  for (const profile of opts.profiles) {
    console.log(`==> Compiling chess-perft with cargo-mires (profile=${profile})...`);
    const compiled = compileMiresProfile(opts, profile, targets);
    const totalRawBytes = compiled.binaries.reduce((acc, b) => acc + b.rawBytes, 0);
    const totalGzipBytes = compiled.binaries.reduce((acc, b) => acc + b.gzipBytes, 0);
    profileCompileStats[profile] = {
      compileDurationMs: compiled.compileDurationMs,
      binaryCount: compiled.binaries.length,
      witnesses: compiled.witnessStats,
      totalRawBytes,
      totalGzipBytes,
      binaries: compiled.binaries.map((b) => ({
        targetName: b.targetName,
        rawBytes: b.rawBytes,
        gzipBytes: b.gzipBytes,
      })),
    };
    console.log(
      `    Compiled in ${(compiled.compileDurationMs / 1000).toFixed(2)}s | witnesses: ${compiled.witnessStats.recorded} recorded, ${compiled.witnessStats.failed} failed | bundle: ${fmtKiB(totalRawBytes)} raw / ${fmtKiB(totalGzipBytes)} gzip`,
    );

    const nativeBaseline = profile === "dev" ? native.dev : native.release;

    for (const engine of activeEngines) {
      const run = executeEngine({
        engine,
        harnessPath,
        compiled,
        nativeBaseline,
        verbose: opts.verbose,
      });
      runs.push(run);
      console.log(
        `    [${profile} / ${engine.name}] ${run.passed} passed, ${run.failed} failed, ${run.parityNodes.toLocaleString("en-US")} nodes, ${run.parityMatchedLines} exact lines (${(run.durationMs / 1000).toFixed(2)}s) -> ${run.ok ? "PASS" : "FAIL"}`,
      );
    }
  }

  const allOk = runs.every((r) => r.ok);

  const receipt = {
    schema: 1,
    suite: "chess-perft",
    timestamp: new Date().toISOString(),
    gitSha,
    rustcVersion,
    witnessCheck: opts.witness,
    witnessStrict: opts.witnessStrict,
    forbidUnsafeFiles,
    targets,
    profiles: opts.profiles,
    totalNodes: refMeta.totalNodes,
    totalAssertions: refMeta.totalAssertions,
    totalStdoutLines: refMeta.totalStdoutLines,
    activeEngines: activeEngines.map((e) => ({ name: e.name, version: e.version })),
    skippedEngines: skippedEngines.map((e) => ({ name: e.name })),
    profileCompileStats,
    native: {
      dev: native.dev
        ? {
            passed: native.dev.passed,
            failed: native.dev.failed,
            totalNodes: native.dev.totalNodes,
            totalAssertions: native.dev.totalAssertions,
            totalStdoutLines: native.dev.totalStdoutLines,
            durationMs: native.dev.durationMs,
            testStats: native.dev.testStats,
          }
        : null,
      release: native.release
        ? {
            passed: native.release.passed,
            failed: native.release.failed,
            totalNodes: native.release.totalNodes,
            totalAssertions: native.release.totalAssertions,
            totalStdoutLines: native.release.totalStdoutLines,
            durationMs: native.release.durationMs,
            testStats: native.release.testStats,
          }
        : null,
    },
    runs,
    ok: allOk,
  };

  fs.mkdirSync(opts.outDir, { recursive: true });
  const receiptPath = path.join(opts.outDir, "chess-perft-receipt.json");
  const scorecardPath = path.join(opts.outDir, "chess-perft-scorecard.md");
  fs.writeFileSync(receiptPath, `${JSON.stringify(receipt, null, 2)}\n`, "utf8");
  fs.writeFileSync(scorecardPath, renderScorecard(receipt), "utf8");

  console.log(`==> Wrote ${path.relative(REPO_ROOT, receiptPath)}`);
  console.log(`==> Wrote ${path.relative(REPO_ROOT, scorecardPath)}`);

  if (!allOk) {
    console.error("==> CHESS PERFT CONFORMANCE SUITE FAILED! See divergences below:");
    for (const run of runs) {
      for (const f of run.failures) {
        console.error(
          `  FAIL [${run.profile}/${run.engine}] ${f.target}::${f.test} (${f.kind})`,
        );
        if (f.stdoutSnippet) console.error(f.stdoutSnippet.trim());
        if (f.stderrSnippet) console.error(f.stderrSnippet.trim());
      }
    }
    process.exit(1);
  }

  console.log(
    `==> CHESS PERFT CONFORMANCE SUITE PASSED 100%! (${refMeta.totalNodes.toLocaleString("en-US")} nodes x ${runs.length} runs = ${(refMeta.totalNodes * runs.length).toLocaleString("en-US")} verified nodes across ${refMeta.totalStdoutLines} exact stdout lines)`,
  );
}

try {
  main();
} catch (err) {
  console.error(`ERROR: ${err.message}`);
  process.exit(1);
}
