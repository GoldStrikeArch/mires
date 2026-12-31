#!/usr/bin/env node
// Adversarial Safe-Rust Stress Suite & Multi-Engine Differential Runner for Mires.
//
// Compiles `oracle/adversarial-safe` (100% `#![forbid(unsafe_code)]`) across
// Mires profiles (`dev`, `release-size`, `release-speed`, with `MIRES_WITNESS_CHECK=1`),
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
  release: "release-speed",
};
const VALID_ENGINES = ["node", "bun", "deno"];
const VALID_REF_TARGETS = ["native", "wasm32-wasip1", "i686"];
const WASI_RUNNER = path.join(REPO_ROOT, "scripts", "wasi-runner.mjs");

function refTargetTriple(refTarget) {
  if (refTarget === "wasm32-wasip1") return "wasm32-wasip1";
  if (refTarget === "i686") return "i686-unknown-linux-gnu";
  return null;
}

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}

function parseArgs(argv) {
  let profiles = ["dev", "release-speed"];
  let enginesArg = "node";
  let requireEngines = [];
  let pollutedProto = true;
  let compareStdout = false;
  let refTarget = "native";
  let extraSkips = [];
  let skiplistPath = DEFAULT_SKIPLIST_PATH;
  let useSkiplist = true;
  let only = null;
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let dynamicWitness = process.env.MIRES_DYNAMIC_WITNESS === "1";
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
    } else if (a === "--compare-stdout") {
      compareStdout = true;
    } else if (a === "--no-compare-stdout") {
      compareStdout = false;
    } else if (a === "--ref-target" && i + 1 < argv.length) {
      refTarget = argv[++i].trim();
    } else if (a.startsWith("--ref-target=")) {
      refTarget = a.slice("--ref-target=".length).trim();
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
    } else if (a === "--dynamic-witness") {
      dynamicWitness = true;
    } else if (a === "--no-dynamic-witness") {
      dynamicWitness = false;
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
  --compare-stdout           Capture and diff per-test stdout between reference and JS runs
  --no-compare-stdout        Disable per-test stdout comparison
  --ref-target <target>      Reference oracle target: ${VALID_REF_TARGETS.join("|")} (default: native)
  --skip <name[,name...]>    Additional test name(s) to skip (repeatable)
  --skiplist <path>          Path to skiplist JSON (default: oracle/adversarial-safe/skiplist.json)
  --no-skiplist              Ignore skiplist.json (run every test)
  --only <t1,t2,...>         Run only specific integration test target(s)
  --witness <0|1>            Set MIRES_WITNESS_CHECK (default: 1)
  --dynamic-witness          Enable MIRES_DYNAMIC_WITNESS=1 shadow checks (uses -dw target dir)
  --no-dynamic-witness       Disable MIRES_DYNAMIC_WITNESS even if set in env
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
  if (!VALID_REF_TARGETS.includes(refTarget)) {
    throw new Error(
      `Invalid --ref-target '${refTarget}'; expected one of: ${VALID_REF_TARGETS.join(", ")}`,
    );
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
    compareStdout,
    refTarget,
    extraSkips,
    skiplistPath,
    useSkiplist,
    only,
    witness,
    dynamicWitness,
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

function stripAnsi(s) {
  return s.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "");
}

function flushCapturedStdout(map, name, buf) {
  while (buf.length > 0 && buf[buf.length - 1] === "") {
    buf.pop();
  }
  if (buf.length > 0) {
    map.set(name, buf.join("\n"));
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
  return { name, outcome, isShouldPanic };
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

function parseRefLibtestResults(stdout, targetName) {
  const outcomes = new Map();
  const shouldPanicIgnored = new Set();
  const testStdout = new Map();
  let state = "running"; // "running" | "outputs" | "summary"
  let activeName = null;
  const activeLines = [];
  let pendingTrappedTest = null;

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
        if (parsed.isShouldPanic && parsed.outcome === "ignored") {
          shouldPanicIgnored.add(parsed.name);
        }
      } else {
        const trapped = trimmed.match(/^test\s+([^\s]+)(?:\s+-\s+should panic)?\s+\.\.\.\s*/);
        if (trapped) {
          pendingTrappedTest = trapped[1];
        }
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
  return { targetName, outcomes, shouldPanicIgnored, testStdout, pendingTrappedTest };
}

function stripNativePanicHook(text) {
  if (!text || !text.includes("panicked at ")) return text;
  const lines = text.split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    if (/^thread '[^']+'(?:\s+\(\d+\))? panicked at .+:$/.test(lines[i])) {
      if (out.length > 0 && out[out.length - 1] === "") {
        out.pop();
      }
      i++;
      if (i < lines.length) {
        const isAssertion = /^assertion\b.*failed/.test(lines[i]);
        i++;
        if (isAssertion) {
          while (i < lines.length && /^(?:\s+(?:left|right):|  )/.test(lines[i])) {
            i++;
          }
        }
      }
      if (
        i < lines.length &&
        /^note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace$/.test(
          lines[i],
        )
      ) {
        i++;
      }
      if (i < lines.length && lines[i] === "stack backtrace:") {
        i++;
        while (
          i < lines.length &&
          (/^   *\d+:/.test(lines[i]) ||
            /^\s+at /.test(lines[i]) ||
            /^note: Some details are omitted, run with `RUST_BACKTRACE=full`/.test(lines[i]))
        ) {
          i++;
        }
      }
      continue;
    }
    out.push(lines[i]);
    i++;
  }
  while (out.length > 0 && out[0] === "") out.shift();
  while (out.length > 0 && out[out.length - 1] === "") out.pop();
  return out.join("\n");
}

function formatStdoutDiff(refOut, miresOut) {
  const refLines = refOut ? refOut.split("\n") : [];
  const miresLines = miresOut ? miresOut.split("\n") : [];
  const maxLen = Math.max(refLines.length, miresLines.length);
  const out = [];
  for (let i = 0; i < maxLen && out.length < 30; i++) {
    if (refLines[i] === miresLines[i]) continue;
    if (refLines[i] !== undefined) out.push(`  -ref  [${i + 1}]: ${refLines[i]}`);
    if (miresLines[i] !== undefined) out.push(`  +mires[${i + 1}]: ${miresLines[i]}`);
  }
  return out.join("\n");
}

function extractRustFnBody(src, fnName) {
  const re = new RegExp(`\\bfn\\s+${fnName}\\b[^{]*\\{`);
  const m = re.exec(src);
  if (!m) return null;
  let depth = 0;
  let started = false;
  for (let i = m.index + m[0].length - 1; i < src.length; i++) {
    if (src[i] === "{") {
      depth++;
      started = true;
    } else if (src[i] === "}") {
      depth--;
      if (started && depth === 0) {
        return src.slice(m.index, i + 1);
      }
    }
  }
  return src.slice(m.index);
}

function extractRustMacroBody(src, macroName) {
  const re = new RegExp(`\\bmacro_rules!\\s+${macroName}\\b[^{]*\\{`);
  const m = re.exec(src);
  if (!m) return null;
  let depth = 0;
  let started = false;
  for (let i = m.index + m[0].length - 1; i < src.length; i++) {
    if (src[i] === "{") {
      depth++;
      started = true;
    } else if (src[i] === "}") {
      depth--;
      if (started && depth === 0) {
        return src.slice(m.index, i + 1);
      }
    }
  }
  return src.slice(m.index);
}

function testUsesUnwind(srcPath, testName) {
  if (!srcPath || !fs.existsSync(srcPath)) return false;
  const src = fs.readFileSync(srcPath, "utf8");
  const leaf = testName.includes("::") ? testName.slice(testName.lastIndexOf("::") + 2) : testName;
  const body = extractRustFnBody(src, leaf);
  if (!body) return false;
  if (/\b(?:catch_unwind|resume_unwind)\b/.test(body)) return true;
  // Also check 1-hop helper functions and local `macro_rules!` macros defined in the same file.
  for (const callMatch of body.matchAll(/\b([a-z_][a-z0-9_]*)\s*\(/g)) {
    const callee = callMatch[1];
    if (callee === leaf) continue;
    const calleeBody = extractRustFnBody(src, callee);
    if (calleeBody && /\b(?:catch_unwind|resume_unwind)\b/.test(calleeBody)) {
      return true;
    }
  }
  for (const macroMatch of body.matchAll(/\b([a-z_][a-z0-9_]*)\s*!/g)) {
    const macroBody = extractRustMacroBody(src, macroMatch[1]);
    if (macroBody && /\b(?:catch_unwind|resume_unwind)\b/.test(macroBody)) {
      return true;
    }
  }
  return false;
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

function runRefBaseline(channel, targets, release, refTarget, compareStdout, verbose) {
  const started = Date.now();
  const mode = release ? "release" : "dev";
  const triple = refTargetTriple(refTarget);
  const targetDir = path.join(WORK_DIR, refTarget === "native" ? "native-target" : `ref-${refTarget}-target`);
  const outcomesByTarget = new Map();
  const stdoutByTarget = new Map();
  const shouldPanicIgnoredByTarget = new Map();
  const wasiAbortedByTarget = new Map();
  let totalPassed = 0;
  let totalFailed = 0;
  let totalIgnored = 0;
  let totalWasiAbortSkipped = 0;

  const env = { ...process.env, CARGO_TERM_COLOR: "never" };
  delete env.RUSTUP_TOOLCHAIN;
  delete env.RUSTC_WRAPPER;

  for (const target of targets) {
    if (refTarget === "native") {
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
      if (compareStdout) args.push("--show-output");

      const res = spawnSync("cargo", args, { cwd: REPO_ROOT, encoding: "utf8", env });
      if (verbose) {
        if (res.stdout) process.stdout.write(res.stdout);
        if (res.stderr) process.stderr.write(res.stderr);
      }
      const parsed = parseRefLibtestResults(res.stdout || "", target);
      outcomesByTarget.set(target, parsed.outcomes);
      stdoutByTarget.set(target, parsed.testStdout);
      shouldPanicIgnoredByTarget.set(target, new Set());
      wasiAbortedByTarget.set(target, new Set());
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
      continue;
    }

    // 32-bit reference target (`wasm32-wasip1` or `i686-unknown-linux-gnu`)
    const buildArgs = [
      `+${channel}`,
      "test",
      "--no-run",
      "--target",
      triple,
      "--manifest-path",
      MANIFEST_PATH,
      "--target-dir",
      targetDir,
      "--color=never",
      "--message-format=json-render-diagnostics",
      "--test",
      target,
    ];
    if (release) buildArgs.push("--release");

    const buildRes = spawnSync("cargo", buildArgs, { cwd: REPO_ROOT, encoding: "utf8", env });
    if (buildRes.status !== 0) {
      throw new Error(
        `Reference rustc (${refTarget}/${mode}) build failed for target '${target}' (exit ${buildRes.status}):\n${buildRes.stderr}`,
      );
    }

    let exePath = null;
    let srcPath = path.join(SUITE_DIR, "tests", `${target}.rs`);
    for (const line of (buildRes.stdout || "").split(/\r?\n/)) {
      if (!line.trim().startsWith("{")) continue;
      try {
        const msg = JSON.parse(line);
        if (msg.reason === "compiler-artifact" && msg.profile?.test && msg.executable) {
          exePath = msg.executable;
          if (msg.target?.src_path) srcPath = msg.target.src_path;
        }
      } catch {
        // ignore
      }
    }
    if (!exePath) {
      throw new Error(`No compiled ${triple} test executable found for target '${target}'`);
    }

    const outcomes = new Map();
    const testStdout = new Map();
    const shouldPanicIgnored = new Set();
    const wasiAborted = new Set();
    const skippedSoFar = [];
    let finalRes = null;

    for (let attempt = 0; attempt < 256; attempt++) {
      const harnessArgs = ["--test-threads=1"];
      if (compareStdout) harnessArgs.push("--show-output");
      for (const s of skippedSoFar) {
        harnessArgs.push("--skip", s);
      }
      const runCmd = refTarget === "wasm32-wasip1" ? process.execPath : exePath;
      const runArgs =
        refTarget === "wasm32-wasip1" ? [WASI_RUNNER, exePath, ...harnessArgs] : harnessArgs;
      const res = spawnSync(runCmd, runArgs, {
        cwd: REPO_ROOT,
        encoding: "utf8",
        env,
        timeout: 120_000,
      });
      finalRes = res;
      if (verbose) {
        if (res.stdout) process.stdout.write(res.stdout);
        if (res.stderr) process.stderr.write(res.stderr);
      }
      const parsed = parseRefLibtestResults(res.stdout || "", target);
      for (const [k, v] of parsed.outcomes) outcomes.set(k, v);
      for (const [k, v] of parsed.testStdout) testStdout.set(k, v);
      for (const k of parsed.shouldPanicIgnored) shouldPanicIgnored.add(k);

      if (res.status === 0) break;
      const isWasiTrap =
        refTarget === "wasm32-wasip1" &&
        parsed.pendingTrappedTest &&
        /WebAssembly trap: unreachable/.test(res.stderr || "");
      if (isWasiTrap && !skippedSoFar.includes(parsed.pendingTrappedTest)) {
        const trapped = parsed.pendingTrappedTest;
        if (testUsesUnwind(srcPath, trapped)) {
          wasiAborted.add(trapped);
          outcomes.set(trapped, "wasi-abort");
          skippedSoFar.push(trapped);
          continue;
        }
      }
      throw new Error(
        `Reference ${refTarget} (${mode}) failed for target '${target}' (exit ${res.status}):\n${res.stdout}\n${res.stderr}`,
      );
    }

    if (!finalRes || finalRes.status !== 0) {
      throw new Error(
        `Reference ${refTarget} (${mode}) did not complete cleanly for target '${target}'`,
      );
    }

    outcomesByTarget.set(target, outcomes);
    stdoutByTarget.set(target, testStdout);
    shouldPanicIgnoredByTarget.set(target, shouldPanicIgnored);
    wasiAbortedByTarget.set(target, wasiAborted);
    for (const [name, outcome] of outcomes.entries()) {
      if (outcome === "ok") totalPassed++;
      else if (outcome === "FAILED") totalFailed++;
      else if (outcome === "wasi-abort" || shouldPanicIgnored.has(name)) totalWasiAbortSkipped++;
      else if (outcome === "ignored") totalIgnored++;
    }
  }

  return {
    mode,
    refTarget,
    durationMs: Date.now() - started,
    passed: totalPassed,
    failed: totalFailed,
    ignored: totalIgnored,
    wasiAbortSkipped: totalWasiAbortSkipped,
    outcomesByTarget,
    stdoutByTarget,
    shouldPanicIgnoredByTarget,
    wasiAbortedByTarget,
  };
}

function compileMiresProfile(opts, profile, targets) {
  const started = Date.now();
  const targetDir = path.join(
    WORK_DIR,
    opts.dynamicWitness ? `mires-target-${profile}-dw` : `mires-target-${profile}`,
  );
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
    MIRES_WITNESS_CHECK: opts.witness,
  };
  if (opts.dynamicWitness) {
    env.MIRES_DYNAMIC_WITNESS = "1";
    if (opts.witness === "1") {
      env.MIRES_WITNESS_STRICT = "1";
    }
  } else {
    delete env.MIRES_DYNAMIC_WITNESS;
  }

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
  compareStdout,
  refTarget,
  verbose,
}) {
  const started = Date.now();
  const realmLabel = polluted ? "polluted-proto" : "clean";
  const profile = compiled.profile;

  let passed = 0;
  let failed = 0;
  let ignored = 0;
  let skipped = 0;
  let wasiAbortSkipped = 0;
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

    const parsed = parseMiresLibtestResults(stdout, bin.targetName);
    const nativeMap = nativeBaseline.outcomesByTarget.get(bin.targetName) ?? new Map();
    const refStdoutMap = nativeBaseline.stdoutByTarget.get(bin.targetName) ?? new Map();
    const shouldPanicIgnored =
      nativeBaseline.shouldPanicIgnoredByTarget.get(bin.targetName) ?? new Set();
    const wasiAborted = nativeBaseline.wasiAbortedByTarget.get(bin.targetName) ?? new Set();

    let tPassed = 0;
    let tFailed = 0;
    let tIgnored = 0;
    let tSkipped = 0;
    let tWasiAbortSkipped = 0;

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
      const isWasiAbortRef =
        refTarget === "wasm32-wasip1" &&
        (shouldPanicIgnored.has(testName) || wasiAborted.has(testName));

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
      } else if (isWasiAbortRef) {
        if (miresOutcome === "ok") {
          tPassed++;
          passed++;
          tWasiAbortSkipped++;
          wasiAbortSkipped++;
        } else {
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
        }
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
        if (compareStdout) {
          const rawRefOut = refStdoutMap.get(testName) ?? "";
          const miresOut = parsed.testStdout.get(testName) ?? "";
          const refOut = rawRefOut === miresOut ? rawRefOut : stripNativePanicHook(rawRefOut);
          if (refOut !== miresOut) {
            tFailed++;
            failed++;
            failures.push({
              target: bin.targetName,
              test: testName,
              kind: "stdout-mismatch",
              native: nativeOutcome,
              mires: miresOutcome,
              exitCode: res.status,
              stdoutSnippet: formatStdoutDiff(refOut, miresOut),
            });
            continue;
          }
        }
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
      wasiAbortSkipped: tWasiAbortSkipped,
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
    wasiAbortSkipped,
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
  lines.push(`- **Witness Replay (\`MIRES_WITNESS_CHECK\`)**: \`${receipt.witnessCheck}\``);
  lines.push(`- **Reference Target**: \`${receipt.refTarget}\` | **Stdout Parity**: \`${receipt.compareStdout ? "on" : "off"}\``);
  lines.push(`- **Reference Baseline**: ${receipt.native.dev ? `dev=${receipt.native.dev.passed} passed` : ""}${receipt.native.dev && receipt.native.release ? ", " : ""}${receipt.native.release ? `release=${receipt.native.release.passed} passed` : ""}`);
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
  const skipEntries = loadSkiplist(opts.skiplistPath, opts.useSkiplist, opts.extraSkips);
  const harnessPath = writeEngineHarness();

  console.log(`==> Mires Adversarial Safe-Rust Stress Suite (${forbidUnsafeFiles.length} #![forbid(unsafe_code)] files verified)`);
  console.log(`    Targets:  ${targets.join(", ")}`);
  console.log(
    `    Profiles: ${opts.profiles.join(", ")} (MIRES_WITNESS_CHECK=${opts.witness}${opts.dynamicWitness ? ", MIRES_DYNAMIC_WITNESS=1" : ""})`,
  );
  console.log(
    `    Engines:  ${activeEngines.map((e) => `${e.name} (${e.version})`).join(", ")}${skippedEngines.length ? ` [skipped: ${skippedEngines.map((e) => e.name).join(", ")}]` : ""}`,
  );
  console.log(`    Polluted Object.prototype realm check: ${opts.pollutedProto ? "ON" : "OFF"}`);
  console.log(`    Reference Target: ${opts.refTarget} | Compare Stdout: ${opts.compareStdout ? "ON" : "OFF"}`);

  // 1) Reference Rust oracle baseline(s)
  const needNativeDev = opts.profiles.includes("dev");
  const needNativeRel = opts.profiles.some((p) => p !== "dev");
  const native = { dev: null, release: null };

  if (needNativeDev) {
    console.log(`==> Running ${opts.refTarget} reference baseline (dev)...`);
    native.dev = runRefBaseline(channel, targets, false, opts.refTarget, opts.compareStdout, opts.verbose);
    const wasiNote = native.dev.wasiAbortSkipped ? `, ${native.dev.wasiAbortSkipped} wasi-abort skipped` : "";
    console.log(
      `    Ref ${opts.refTarget} dev: ${native.dev.passed} passed, ${native.dev.failed} failed${wasiNote} (${(native.dev.durationMs / 1000).toFixed(2)}s)`,
    );
  }
  if (needNativeRel) {
    console.log(`==> Running ${opts.refTarget} reference baseline (release)...`);
    native.release = runRefBaseline(channel, targets, true, opts.refTarget, opts.compareStdout, opts.verbose);
    const wasiNote = native.release.wasiAbortSkipped ? `, ${native.release.wasiAbortSkipped} wasi-abort skipped` : "";
    console.log(
      `    Ref ${opts.refTarget} release: ${native.release.passed} passed, ${native.release.failed} failed${wasiNote} (${(native.release.durationMs / 1000).toFixed(2)}s)`,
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
        compareStdout: opts.compareStdout,
        refTarget: opts.refTarget,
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
          compareStdout: opts.compareStdout,
          refTarget: opts.refTarget,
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
    dynamicWitness: opts.dynamicWitness,
    refTarget: opts.refTarget,
    compareStdout: opts.compareStdout,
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
