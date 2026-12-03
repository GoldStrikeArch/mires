#!/usr/bin/env node
// Adversarial Safe-Rust Stress Suite & Multi-Engine Differential Runner for Mires.
//
// Compiles `oracle/adversarial-safe` (100% `#![forbid(unsafe_code)]`) across
// Mires profiles (`dev`, `release-size`, `release-speed`, with `RCGJS_WITNESS_CHECK=1`),
// compares every individual test outcome against native `rustc`, and executes
// the compiled ESM test binaries across:
//   - JavaScript engines: Node (V8), Bun (JSC), Deno (V8)
//   - Clean realm AND polluted `Object.prototype` realm (`Object.prototype.__mires_poison = 12345`)
//
// Writes:
//   - build/oracle/adversarial-safe-receipt.json
//   - build/oracle/adversarial-safe-scorecard.md
//
// Exits non-zero on ANY `#![forbid(unsafe_code)]` violation, compilation error,
// witness mismatch, runtime failure, polluted-proto failure, or native-vs-Mires
// differential outcome mismatch.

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
const SUITE_DIR = path.join(__dirname, "adversarial-safe");
const MANIFEST_PATH = path.join(SUITE_DIR, "Cargo.toml");
const DEFAULT_SKIPLIST_PATH = path.join(SUITE_DIR, "skiplist.json");
const WORK_DIR = path.join(REPO_ROOT, "target", "oracle-work", "adversarial-safe");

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
  let profiles = ["dev", "release-speed"];
  let enginesArg = "node";
  let requireEngines = [];
  let pollutedProto = true;
  let extraSkips = [];
  let skiplistPath = DEFAULT_SKIPLIST_PATH;
  let useSkiplist = true;
  let only = null;
  let witness = process.env.RCGJS_WITNESS_CHECK ?? "1";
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
    } else if (a === "--polluted-proto") {
      pollutedProto = true;
    } else if (a === "--no-polluted-proto") {
      pollutedProto = false;
    } else if (a === "--skip" && i + 1 < argv.length) {
      extraSkips.push(...argv[++i].split(",").map((s) => s.trim()).filter(Boolean));
    } else if (a.startsWith("--skip=")) {
      extraSkips.push(...a.slice("--skip=".length).split(",").map((s) => s.trim()).filter(Boolean));
    } else if (a === "--skiplist" && i + 1 < argv.length) {
      skiplistPath = path.resolve(argv[++i]);
    } else if (a.startsWith("--skiplist=")) {
      skiplistPath = path.resolve(a.slice("--skiplist=".length));
    } else if (a === "--no-skiplist") {
      useSkiplist = false;
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i].trim();
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length).trim();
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
      console.log(`Usage: node oracle/run-adversarial-safe.mjs [OPTIONS]

Options:
  --profiles <p1,p2,...>     Profiles: ${CANONICAL_PROFILES.join(", ")} (default: dev,release-speed)
  --engines <auto|e1,e2,...> JS engines: node,bun,deno or auto (default: node)
  --require-engines <csv>    Fail if any listed engine is not installed
  --polluted-proto           Run polluted Object.prototype realm check (default: enabled)
  --no-polluted-proto        Skip polluted Object.prototype realm check
  --skip <name[,name...]>    Additional test name(s) to skip (repeatable)
  --skiplist <path>          Path to skiplist JSON (default: oracle/adversarial-safe/skiplist.json)
  --no-skiplist              Ignore skiplist.json (run every test)
  --only <t1,t2,...>         Run only specific integration test target(s)
  --witness <0|1>            Set RCGJS_WITNESS_CHECK (default: 1)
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
    pollutedProto,
    extraSkips,
    skiplistPath,
    useSkiplist,
    only,
    witness,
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
      runArgs: (harness, modPath, extraArgs) => [harness, modPath, ...extraArgs],
    },
    bun: {
      bin: whichBinary("bun", ["/opt/homebrew/bin/bun", "/usr/local/bin/bun"]),
      versionArgs: ["--version"],
      runArgs: (harness, modPath, extraArgs) => [harness, modPath, ...extraArgs],
    },
    deno: {
      bin: whichBinary("deno", ["/opt/homebrew/bin/deno", "/usr/local/bin/deno"]),
      versionArgs: ["--version"],
      runArgs: (harness, modPath, extraArgs) => [
        "run",
        "--no-lock",
        "--allow-read",
        "--allow-env",
        "--node-modules-dir=manual",
        harness,
        modPath,
        ...extraArgs,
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
  return "nightly-2026-07-27";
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
  const dirs = [path.join(SUITE_DIR, "src"), path.join(SUITE_DIR, "tests")];
  const checked = [];
  const violations = [];
  for (const dir of dirs) {
    if (!fs.existsSync(dir)) continue;
    for (const entry of fs.readdirSync(dir).sort()) {
      if (!entry.endsWith(".rs")) continue;
      const fullPath = path.join(dir, entry);
      const src = fs.readFileSync(fullPath, "utf8");
      const firstCodeLine = src
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find((l) => l.length > 0 && !l.startsWith("//"));
      checked.push(path.relative(REPO_ROOT, fullPath));
      if (firstCodeLine !== "#![forbid(unsafe_code)]") {
        violations.push(`${path.relative(REPO_ROOT, fullPath)}: first attribute is ${JSON.stringify(firstCodeLine)}`);
      }
    }
  }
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

function loadSkiplist(skiplistPath, useSkiplist, extraSkips) {
  let entries = [];
  if (useSkiplist && fs.existsSync(skiplistPath)) {
    const raw = JSON.parse(fs.readFileSync(skiplistPath, "utf8"));
    if (Array.isArray(raw.skips)) {
      entries = raw.skips.map((e) => ({
        target: e.target ?? "*",
        test: e.test,
        profiles: Array.isArray(e.profiles) ? e.profiles.map(normalizeProfile) : null,
        status: e.status ?? "SKIPPED",
        reason: e.reason ?? "",
      }));
    }
  }
  for (const name of extraSkips) {
    entries.push({
      target: "*",
      test: name,
      profiles: null,
      status: "CLI_SKIP",
      reason: "Skipped via --skip CLI flag",
    });
  }
  return entries;
}

function skipsForTargetProfile(skipEntries, targetName, profile) {
  const matched = [];
  for (const entry of skipEntries) {
    const targetOk = entry.target === "*" || entry.target === targetName;
    const profileOk = !entry.profiles || entry.profiles.includes(profile);
    if (targetOk && profileOk) {
      matched.push(entry);
    }
  }
  return matched;
}

function parseLibtestResults(stdout, targetName) {
  const outcomes = new Map(); // testName -> "ok" | "FAILED" | "ignored"
  const re = /^test\s+([^\s]+)\s+\.\.\.\s+(ok|FAILED|ignored)(?:\s|$)/;
  for (const line of stdout.split(/\r?\n/)) {
    const m = line.match(re);
    if (m) {
      outcomes.set(m[1], m[2]);
    }
  }
  return { targetName, outcomes };
}

function parseNativeCargoTestOutput(stdout, stderr) {
  const byTarget = new Map(); // targetName -> Map<testName, outcome>
  const combined = `${stdout}\n${stderr}`;
  let currentTarget = null;
  const runHeaderRe = /^\s*Running\s+(?:unittests|tests\/([^\s]+)\.rs|[^\s]+)\s+\(([^)]+)\)/;
  const runTestsPathRe = /^\s*Running\s+tests\/([^\s]+)\.rs\b/;
  const runUnittestsRe = /^\s*Running\s+unittests\s+/;
  const testLineRe = /^test\s+([^\s]+)\s+\.\.\.\s+(ok|FAILED|ignored)(?:\s|$)/;

  // Note: Cargo prints `Running tests/foo.rs (...)` on stderr and `test bar ... ok` on stdout!
  // So parsing per-target cleanly is most reliable if we run each target or parse stdout/stderr per target.
  // Keeping this helper for single-target native runs!
  for (const line of combined.split(/\r?\n/)) {
    const tm = line.match(runTestsPathRe);
    if (tm) {
      currentTarget = tm[1];
      if (!byTarget.has(currentTarget)) byTarget.set(currentTarget, new Map());
      continue;
    }
    if (runUnittestsRe.test(line)) {
      currentTarget = "__lib__";
      continue;
    }
    const hm = line.match(runHeaderRe);
    if (hm && hm[1]) {
      currentTarget = hm[1];
      if (!byTarget.has(currentTarget)) byTarget.set(currentTarget, new Map());
      continue;
    }
    const lm = line.match(testLineRe);
    if (lm && currentTarget && currentTarget !== "__lib__") {
      if (!byTarget.has(currentTarget)) byTarget.set(currentTarget, new Map());
      byTarget.get(currentTarget).set(lm[1], lm[2]);
    }
  }
  return byTarget;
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

function runNativeBaseline(channel, targets, release, verbose) {
  const started = Date.now();
  const mode = release ? "release" : "dev";
  const targetDir = path.join(WORK_DIR, "native-target");
  const outcomesByTarget = new Map();
  let totalPassed = 0;
  let totalFailed = 0;
  let totalIgnored = 0;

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
    args.push("--", "--test-threads=1");

    const env = { ...process.env, CARGO_TERM_COLOR: "never" };
    delete env.RUSTUP_TOOLCHAIN;
    delete env.RUSTC_WRAPPER;

    const res = spawnSync("cargo", args, { cwd: REPO_ROOT, encoding: "utf8", env });
    if (verbose) {
      if (res.stdout) process.stdout.write(res.stdout);
      if (res.stderr) process.stderr.write(res.stderr);
    }
    const parsed = parseLibtestResults(res.stdout || "", target);
    outcomesByTarget.set(target, parsed.outcomes);
    for (const outcome of parsed.outcomes.values()) {
      if (outcome === "ok") totalPassed++;
      else if (outcome === "FAILED") totalFailed++;
      else if (outcome === "ignored") totalIgnored++;
    }
    if (res.status !== 0 || totalFailed > 0) {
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
    ignored: totalIgnored,
    outcomesByTarget,
  };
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

  const env = {
    ...process.env,
    MIRES_ROOT: opts.miresRoot,
    RCGJS_WITNESS_CHECK: opts.witness,
  };

  const res = spawnSync(opts.cargoMires, args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    env,
  });

  if (opts.verbose) {
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
  }

  if (res.status !== 0) {
    throw new Error(
      `cargo-mires test --no-run (profile=${profile}) failed with exit ${res.status}:\n${res.stdout}\n${res.stderr}`,
    );
  }

  // Parse `  <target_name> (<executable_path>)` lines emitted by `cargo mires test --no-run`.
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
    const mjsPath = `${execPath}.mjs`;
    fs.copyFileSync(execPath, mjsPath);
    binaries.push({ targetName, execPath, mjsPath });
  }

  if (binaries.length !== targets.length) {
    throw new Error(
      `Expected ${targets.length} compiled test binaries for profile=${profile}, found ${binaries.length} (${binaries.map((b) => b.targetName).join(", ")}).\nStdout:\n${res.stdout}`,
    );
  }

  return {
    profile,
    compileDurationMs: Date.now() - started,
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

const args = process.argv.slice(2);
const modulePath = args[0];
const polluteProto = args.includes("--pollute-proto");

if (!modulePath) {
  console.error("run-test-module.mjs: missing compiled module path");
  process.exit(2);
}

if (polluteProto) {
  // Pollute Object.prototype BEFORE importing/evaluating the compiled ESM module!
  Object.prototype.__mires_poison = 12345;
  Object.prototype.__mires_proto_sentinel = "polluted_object_prototype";
}

globalThis.__mires_test_args = process.env.MIRES_TEST_ARGS ?? "";

const mod = await import(pathToFileURL(modulePath).href);
if (typeof mod.main !== "function") {
  console.error("run-test-module.mjs: compiled test module does not export main()");
  process.exit(2);
}

mod.main();

if (polluteProto) {
  if (Object.prototype.__mires_poison !== 12345) {
    console.error(
      "POLLUTED_PROTO_INTEGRITY_ERROR: Object.prototype.__mires_poison was mutated to",
      Object.prototype.__mires_poison,
    );
    process.exit(3);
  }
  if (Object.prototype.__mires_proto_sentinel !== "polluted_object_prototype") {
    console.error(
      "POLLUTED_PROTO_INTEGRITY_ERROR: Object.prototype.__mires_proto_sentinel was mutated",
    );
    process.exit(3);
  }
}

if (typeof process.exitCode === "number" && process.exitCode !== 0) {
  process.exit(process.exitCode);
}
`;
  fs.writeFileSync(harnessPath, harnessCode, "utf8");
  return harnessPath;
}

function executeEngineRealm({
  engine,
  harnessPath,
  compiled,
  nativeBaseline,
  skipEntries,
  polluted,
  verbose,
}) {
  const started = Date.now();
  const realmLabel = polluted ? "polluted-proto" : "clean";
  const profile = compiled.profile;

  let passed = 0;
  let failed = 0;
  let ignored = 0;
  let skipped = 0;
  const failures = [];
  const skippedTests = [];
  const perTarget = {};

  for (const bin of compiled.binaries) {
    const targetSkips = skipsForTargetProfile(skipEntries, bin.targetName, profile);
    const skipNames = [...new Set(targetSkips.map((s) => s.test))];
    const harnessArgs = [];
    for (const name of skipNames) {
      harnessArgs.push("--skip", name);
    }
    const encodedArgs = harnessArgs.join("\u001f");
    const extraFlags = polluted ? ["--pollute-proto"] : [];
    const cmdArgs = engine.runArgs(harnessPath, bin.mjsPath, extraFlags);

    const res = spawnSync(engine.bin, cmdArgs, {
      cwd: REPO_ROOT,
      encoding: "utf8",
      env: { ...process.env, MIRES_TEST_ARGS: encodedArgs },
      timeout: 120_000,
    });

    const stdout = res.stdout || "";
    const stderr = res.stderr || "";
    if (verbose) {
      console.log(`--- [${profile}/${engine.name}/${realmLabel}] ${bin.targetName} ---`);
      if (stdout) process.stdout.write(stdout);
      if (stderr) process.stderr.write(stderr);
    }

    const parsed = parseLibtestResults(stdout, bin.targetName);
    const nativeMap = nativeBaseline.outcomesByTarget.get(bin.targetName) ?? new Map();

    let tPassed = 0;
    let tFailed = 0;
    let tIgnored = 0;
    let tSkipped = 0;

    for (const [testName, nativeOutcome] of nativeMap.entries()) {
      const matchedSkip = targetSkips.find(
        (s) => s.test === testName || testName.includes(s.test),
      );
      if (matchedSkip) {
        tSkipped++;
        skipped++;
        skippedTests.push({
          target: bin.targetName,
          test: testName,
          status: matchedSkip.status,
          reason: matchedSkip.reason,
        });
        continue;
      }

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
          stderrSnippet: stderr.slice(0, 800),
          stdoutSnippet: stdout.slice(-800),
        });
      } else if (miresOutcome !== nativeOutcome) {
        tFailed++;
        failed++;
        failures.push({
          target: bin.targetName,
          test: testName,
          kind: "mismatch",
          native: nativeOutcome,
          mires: miresOutcome,
          exitCode: res.status,
          stderrSnippet: stderr.slice(0, 800),
          stdoutSnippet: extractFailureDetails(stdout, testName),
        });
      } else if (miresOutcome === "ok") {
        tPassed++;
        passed++;
      } else if (miresOutcome === "ignored") {
        tIgnored++;
        ignored++;
      } else {
        tFailed++;
        failed++;
        failures.push({
          target: bin.targetName,
          test: testName,
          kind: "failed",
          native: nativeOutcome,
          mires: miresOutcome,
          exitCode: res.status,
        });
      }
    }

    if (res.status !== 0 && tFailed === 0) {
      failed++;
      failures.push({
        target: bin.targetName,
        test: "<process>",
        kind: "nonzero-exit",
        exitCode: res.status,
        signal: res.signal,
        stderrSnippet: stderr.slice(0, 800),
        stdoutSnippet: stdout.slice(-800),
      });
    }

    perTarget[bin.targetName] = {
      passed: tPassed,
      failed: tFailed,
      ignored: tIgnored,
      skipped: tSkipped,
      exitCode: res.status,
    };
  }

  return {
    profile,
    engine: engine.name,
    engineVersion: engine.version,
    realm: realmLabel,
    durationMs: Date.now() - started,
    passed,
    failed,
    ignored,
    skipped,
    ok: failed === 0,
    perTarget,
    skippedTests,
    failures,
  };
}

function extractFailureDetails(stdout, testName) {
  const marker = `---- ${testName} stdout ----`;
  const idx = stdout.indexOf(marker);
  if (idx === -1) return stdout.slice(-800);
  return stdout.slice(idx, idx + 1200);
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires Adversarial Safe-Rust Stress Suite Scorecard");
  lines.push("");
  lines.push(`- **Git SHA**: \`${receipt.gitSha}\``);
  lines.push(`- **Rustc**: \`${receipt.rustcVersion}\``);
  lines.push(`- **\`#![forbid(unsafe_code)]\` Verified**: ${receipt.forbidUnsafeFiles.length}/${receipt.forbidUnsafeFiles.length} files`);
  lines.push(`- **Witness Replay (\`RCGJS_WITNESS_CHECK\`)**: \`${receipt.witnessCheck}\``);
  lines.push(`- **Native Baseline**: ${receipt.native.dev ? `dev=${receipt.native.dev.passed} passed` : ""}${receipt.native.dev && receipt.native.release ? ", " : ""}${receipt.native.release ? `release=${receipt.native.release.passed} passed` : ""}`);
  lines.push(`- **Overall Status**: **${receipt.ok ? "PASS" : "FAIL"}**`);
  lines.push("");
  lines.push("## Matrix Results");
  lines.push("");
  lines.push("| Profile | Engine | Version | Realm | Passed | Skipped | Failed | Duration | Status |");
  lines.push("|---|---|---|---|---:|---:|---:|---:|---|");
  for (const run of receipt.runs) {
    lines.push(
      `| \`${run.profile}\` | \`${run.engine}\` | \`${run.engineVersion}\` | \`${run.realm}\` | ${run.passed} | ${run.skipped} | ${run.failed} | ${(run.durationMs / 1000).toFixed(2)}s | ${run.ok ? "PASS" : "FAIL"} |`,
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

  if (receipt.skiplist.length > 0) {
    lines.push("## Active Skiplist Entries");
    lines.push("");
    lines.push("| Target | Test | Profiles | Status | Reason |");
    lines.push("|---|---|---|---|---|");
    for (const s of receipt.skiplist) {
      const profs = s.profiles ? s.profiles.join(", ") : "all";
      lines.push(`| \`${s.target}\` | \`${s.test}\` | \`${profs}\` | \`${s.status}\` | ${s.reason} |`);
    }
    lines.push("");
  }

  const allFailures = receipt.runs.flatMap((r) =>
    r.failures.map((f) => ({ ...f, profile: r.profile, engine: r.engine, realm: r.realm })),
  );
  if (allFailures.length > 0) {
    lines.push("## Failures");
    lines.push("");
    for (const f of allFailures) {
      lines.push(
        `- \`[${f.profile}/${f.engine}/${f.realm}] ${f.target}::${f.test}\` (${f.kind}: native=${f.native ?? "?"}, mires=${f.mires ?? "?"}, exit=${f.exitCode ?? "?"})`,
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
      `cargo-mires binary not found at ${opts.cargoMires}. Build it with: unset CARGO_INCREMENTAL && bash scripts/build.sh --locked && cargo build --release --locked -p cargo-mires`,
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
  const skipEntries = loadSkiplist(opts.skiplistPath, opts.useSkiplist, opts.extraSkips);
  const harnessPath = writeEngineHarness();

  console.log(`==> Mires Adversarial Safe-Rust Stress Suite (${forbidUnsafeFiles.length} #![forbid(unsafe_code)] files verified)`);
  console.log(`    Targets:  ${targets.join(", ")}`);
  console.log(`    Profiles: ${opts.profiles.join(", ")} (RCGJS_WITNESS_CHECK=${opts.witness})`);
  console.log(
    `    Engines:  ${activeEngines.map((e) => `${e.name} (${e.version})`).join(", ")}${skippedEngines.length ? ` [skipped: ${skippedEngines.map((e) => e.name).join(", ")}]` : ""}`,
  );
  console.log(`    Polluted Object.prototype realm check: ${opts.pollutedProto ? "ON" : "OFF"}`);

  // 1) Native Rust oracle baseline(s)
  const needNativeDev = opts.profiles.includes("dev");
  const needNativeRel = opts.profiles.some((p) => p !== "dev");
  const native = { dev: null, release: null };

  if (needNativeDev) {
    console.log("==> Running native rustc baseline (dev)...");
    native.dev = runNativeBaseline(channel, targets, false, opts.verbose);
    console.log(
      `    Native dev: ${native.dev.passed} passed, ${native.dev.failed} failed (${(native.dev.durationMs / 1000).toFixed(2)}s)`,
    );
  }
  if (needNativeRel) {
    console.log("==> Running native rustc baseline (release)...");
    native.release = runNativeBaseline(channel, targets, true, opts.verbose);
    console.log(
      `    Native release: ${native.release.passed} passed, ${native.release.failed} failed (${(native.release.durationMs / 1000).toFixed(2)}s)`,
    );
  }

  // 2) Compile each Mires profile once, execute across every active engine (clean + polluted-proto)
  const runs = [];
  const profileCompileStats = {};

  for (const profile of opts.profiles) {
    console.log(`==> Compiling adversarial-safe with cargo-mires (profile=${profile})...`);
    const compiled = compileMiresProfile(opts, profile, targets);
    profileCompileStats[profile] = {
      compileDurationMs: compiled.compileDurationMs,
      binaryCount: compiled.binaries.length,
    };
    console.log(
      `    Compiled ${compiled.binaries.length} test target(s) in ${(compiled.compileDurationMs / 1000).toFixed(2)}s`,
    );

    const nativeBaseline = profile === "dev" ? native.dev : native.release;

    for (const engine of activeEngines) {
      const cleanRun = executeEngineRealm({
        engine,
        harnessPath,
        compiled,
        nativeBaseline,
        skipEntries,
        polluted: false,
        verbose: opts.verbose,
      });
      runs.push(cleanRun);
      console.log(
        `    [${profile} / ${engine.name} / clean] ${cleanRun.passed} passed, ${cleanRun.skipped} skipped, ${cleanRun.failed} failed (${(cleanRun.durationMs / 1000).toFixed(2)}s) -> ${cleanRun.ok ? "PASS" : "FAIL"}`,
      );

      if (opts.pollutedProto) {
        const pollutedRun = executeEngineRealm({
          engine,
          harnessPath,
          compiled,
          nativeBaseline,
          skipEntries,
          polluted: true,
          verbose: opts.verbose,
        });
        runs.push(pollutedRun);
        console.log(
          `    [${profile} / ${engine.name} / polluted-proto] ${pollutedRun.passed} passed, ${pollutedRun.skipped} skipped, ${pollutedRun.failed} failed (${(pollutedRun.durationMs / 1000).toFixed(2)}s) -> ${pollutedRun.ok ? "PASS" : "FAIL"}`,
        );
      }
    }
  }

  const allOk = runs.every((r) => r.ok);

  const receipt = {
    schema: 1,
    suite: "adversarial-safe",
    timestamp: new Date().toISOString(),
    gitSha,
    rustcVersion,
    witnessCheck: opts.witness,
    forbidUnsafeFiles,
    targets,
    profiles: opts.profiles,
    pollutedProto: opts.pollutedProto,
    activeEngines: activeEngines.map((e) => ({ name: e.name, version: e.version })),
    skippedEngines: skippedEngines.map((e) => ({ name: e.name })),
    skiplist: skipEntries,
    profileCompileStats,
    native: {
      dev: native.dev
        ? {
            passed: native.dev.passed,
            failed: native.dev.failed,
            ignored: native.dev.ignored,
            durationMs: native.dev.durationMs,
          }
        : null,
      release: native.release
        ? {
            passed: native.release.passed,
            failed: native.release.failed,
            ignored: native.release.ignored,
            durationMs: native.release.durationMs,
          }
        : null,
    },
    runs,
    ok: allOk,
  };

  fs.mkdirSync(opts.outDir, { recursive: true });
  const receiptPath = path.join(opts.outDir, "adversarial-safe-receipt.json");
  const scorecardPath = path.join(opts.outDir, "adversarial-safe-scorecard.md");
  fs.writeFileSync(receiptPath, `${JSON.stringify(receipt, null, 2)}\n`, "utf8");
  fs.writeFileSync(scorecardPath, renderScorecard(receipt), "utf8");

  console.log(`==> Wrote ${path.relative(REPO_ROOT, receiptPath)}`);
  console.log(`==> Wrote ${path.relative(REPO_ROOT, scorecardPath)}`);

  if (!allOk) {
    console.error("==> ADVERSARIAL SAFE-RUST SUITE FAILED! See failures below:");
    for (const run of runs) {
      for (const f of run.failures) {
        console.error(
          `  FAIL [${run.profile}/${run.engine}/${run.realm}] ${f.target}::${f.test} (${f.kind})`,
        );
        if (f.stdoutSnippet) {
          console.error(f.stdoutSnippet.trim());
        }
        if (f.stderrSnippet) {
          console.error(f.stderrSnippet.trim());
        }
      }
    }
    process.exit(1);
  }

  console.log("==> ADVERSARIAL SAFE-RUST SUITE PASSED 100%!");
}

try {
  main();
} catch (err) {
  console.error(`ERROR: ${err.message}`);
  process.exit(1);
}
