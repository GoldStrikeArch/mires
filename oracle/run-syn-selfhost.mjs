#!/usr/bin/env node
// `syn` + `prettyplease` Self-Hosting Differential Runner for Mires.
//
// Compiles and executes `oracle/syn-selfhost` (100% `#![forbid(unsafe_code)]`)
// natively via `rustc` and via `cargo-mires` across profiles
// (`dev`, `release-size`, `release-speed`, with `MIRES_WITNESS_CHECK=1` and
// `MIRES_WITNESS_STRICT=1`) and JS engines (`node`, `bun`, `deno`).
//
// Performs EXACT line-by-line stdout parity comparison between native `rustc`
// and every Mires `(profile, engine)` run across all per-file metadata, AST
// visitor metrics, chunk/line digests, error diagnostics, and EVERY pretty-
// printed Rust source line (`PP|<file>|<line>|<text>`).
//
// Writes:
//   - build/oracle/syn-selfhost-receipt.json
//   - build/oracle/syn-selfhost-scorecard.md
//
// Exits non-zero on ANY `#![forbid(unsafe_code)]` violation, compilation error,
// witness mismatch, runtime failure, or line-by-line stdout divergence.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const MIRES_ROOT = process.env.MIRES_ROOT
  ? path.resolve(process.env.MIRES_ROOT)
  : REPO_ROOT;
const SUITE_DIR = path.join(__dirname, "syn-selfhost");
const MANIFEST_PATH = path.join(SUITE_DIR, "Cargo.toml");
const WORK_DIR = path.join(REPO_ROOT, "target", "oracle-work", "syn-selfhost");
const TEST_TARGET = "selfhost_suite";
const MAX_BUFFER_BYTES = 64 * 1024 * 1024;

const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const PROFILE_ALIASES = {
  release: "release-speed",
};
const VALID_ENGINES = ["node", "bun", "deno"];

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}

function parseArgs(argv) {
  let profiles = [...CANONICAL_PROFILES];
  let enginesArg = "node,bun";
  let requireEngines = [];
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let witnessStrict = process.env.MIRES_WITNESS_STRICT ?? "1";
  let timeoutMs = 300_000;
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
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i].trim();
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length).trim();
    } else if (a === "--witness-strict" && i + 1 < argv.length) {
      witnessStrict = argv[++i].trim();
    } else if (a.startsWith("--witness-strict=")) {
      witnessStrict = a.slice("--witness-strict=".length).trim();
    } else if (a === "--timeout-ms" && i + 1 < argv.length) {
      timeoutMs = Number(argv[++i]);
    } else if (a.startsWith("--timeout-ms=")) {
      timeoutMs = Number(a.slice("--timeout-ms=".length));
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
      console.log(`Usage: node oracle/run-syn-selfhost.mjs [OPTIONS]

Options:
  --profiles <p1,p2,...>     Profiles: ${CANONICAL_PROFILES.join(", ")} (default: all 3)
  --engines <auto|e1,e2,...> JS engines: node,bun,deno or auto (default: node,bun)
  --require-engines <csv>    Fail if any listed engine is not installed
  --witness <0|1>            Set MIRES_WITNESS_CHECK (default: 1)
  --witness-strict <0|1>     Set MIRES_WITNESS_STRICT (default: 1)
  --timeout-ms <N>           Per-engine execution timeout in ms (default: 300000)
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
  if (!Number.isFinite(timeoutMs) || timeoutMs < 1000) {
    throw new Error(`Invalid --timeout-ms '${timeoutMs}'; expected >= 1000`);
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
    witness,
    witnessStrict,
    timeoutMs,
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
        violations.push(
          `${path.relative(REPO_ROOT, fullPath)}: first attribute is ${JSON.stringify(firstCodeLine)}`,
        );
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

function stripAnsi(s) {
  return s.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "");
}

function flushCapturedLines(map, name, buf) {
  while (buf.length > 0 && buf[buf.length - 1] === "") {
    buf.pop();
  }
  map.set(name, [...buf]);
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

function parseNativeLibtestOutput(stdout) {
  const outcomes = new Map();
  const testLines = new Map();
  let state = "running";
  let activeName = null;
  const activeLines = [];

  for (const rawLine of stdout.split(/\r?\n/)) {
    const noCr = stripAnsi(rawLine).replace(/\r$/, "");
    const trimmed = noCr.trim();
    if (/^running \d+ tests?$/.test(trimmed)) {
      if (activeName) flushCapturedLines(testLines, activeName, activeLines);
      activeName = null;
      state = "running";
      continue;
    }
    if (trimmed.startsWith("test result: ")) {
      if (activeName) flushCapturedLines(testLines, activeName, activeLines);
      activeName = null;
      state = "summary";
      continue;
    }
    if (trimmed === "successes:" || trimmed === "failures:") {
      if (activeName) flushCapturedLines(testLines, activeName, activeLines);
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
        if (activeName) flushCapturedLines(testLines, activeName, activeLines);
        activeName = hdr[1].trim();
        activeLines.length = 0;
      } else if (activeName) {
        activeLines.push(noCr);
      }
    }
  }
  if (activeName) flushCapturedLines(testLines, activeName, activeLines);
  return { outcomes, testLines };
}

function parseMiresLibtestOutput(stdout) {
  const outcomes = new Map();
  const testLines = new Map();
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
        flushCapturedLines(testLines, parsed.name, pending);
      }
      continue;
    }
    if (inTestBody) {
      pending.push(noCr);
    }
  }
  return { outcomes, testLines };
}

function parseKvFields(parts) {
  const kv = {};
  for (const part of parts) {
    const eq = part.indexOf("=");
    if (eq === -1) continue;
    kv[part.slice(0, eq)] = part.slice(eq + 1);
  }
  return kv;
}

function extractCorpusTelemetry(testLines) {
  const files = new Map();
  let summary = null;
  let summaryAst = null;
  let errorCaseCount = 0;

  for (const lines of testLines.values()) {
    for (const line of lines) {
      if (line.startsWith("META|")) {
        const parts = line.split("|");
        const filePath = parts[1];
        const kv = parseKvFields(parts.slice(2));
        files.set(filePath, {
          path: filePath,
          subsystem: kv.subsystem ?? "unknown",
          srcBytes: Number(kv.src_bytes ?? 0),
          srcLines: Number(kv.src_lines ?? 0),
          fmtBytes: Number(kv.fmt_bytes ?? 0),
          fmtLines: Number(kv.fmt_lines ?? 0),
          srcSha256: kv.src_sha256 ?? "",
          fmtSha256: kv.fmt_sha256 ?? "",
          fmtFnv64: kv.fmt_fnv64 ?? "",
          directAstEq: kv.direct_ast_eq === "true",
          idempotentAstEq: kv.idempotent_ast_eq === "true",
          ast: null,
          chunkCount: 0,
        });
      } else if (line.startsWith("AST|")) {
        const parts = line.split("|");
        const filePath = parts[1];
        const kv = parseKvFields(parts.slice(2));
        const rec = files.get(filePath);
        if (rec) {
          rec.ast = {
            items: Number(kv.items ?? 0),
            fns: Number(kv.fns ?? 0),
            structs: Number(kv.structs ?? 0),
            enums: Number(kv.enums ?? 0),
            impls: Number(kv.impls ?? 0),
            traits: Number(kv.traits ?? 0),
            exprs: Number(kv.exprs ?? 0),
            pats: Number(kv.pats ?? 0),
            types: Number(kv.types ?? 0),
            stmts: Number(kv.stmts ?? 0),
            attrs: Number(kv.attrs ?? 0),
            macros: Number(kv.macros ?? 0),
            total: Number(kv.total ?? 0),
          };
        }
      } else if (line.startsWith("CHUNK|")) {
        const filePath = line.split("|")[1];
        const rec = files.get(filePath);
        if (rec) rec.chunkCount++;
      } else if (line.startsWith("ERR|")) {
        errorCaseCount++;
      } else if (line.startsWith("SUMMARY|")) {
        const kv = parseKvFields(line.split("|").slice(1));
        summary = {
          files: Number(kv.files ?? 0),
          srcBytes: Number(kv.src_bytes ?? 0),
          srcLines: Number(kv.src_lines ?? 0),
          fmtBytes: Number(kv.fmt_bytes ?? 0),
          fmtLines: Number(kv.fmt_lines ?? 0),
          directAstEq: kv.direct_ast_eq ?? "",
          corpusSha256: kv.corpus_sha256 ?? "",
          corpusFnv64: kv.corpus_fnv64 ?? "",
        };
      } else if (line.startsWith("SUMMARY_AST|")) {
        const kv = parseKvFields(line.split("|").slice(1));
        summaryAst = {
          items: Number(kv.items ?? 0),
          fns: Number(kv.fns ?? 0),
          structs: Number(kv.structs ?? 0),
          enums: Number(kv.enums ?? 0),
          impls: Number(kv.impls ?? 0),
          traits: Number(kv.traits ?? 0),
          exprs: Number(kv.exprs ?? 0),
          pats: Number(kv.pats ?? 0),
          types: Number(kv.types ?? 0),
          stmts: Number(kv.stmts ?? 0),
          attrs: Number(kv.attrs ?? 0),
          macros: Number(kv.macros ?? 0),
          total: Number(kv.total ?? 0),
        };
      }
    }
  }

  const fileList = [...files.values()].sort((a, b) => a.path.localeCompare(b.path));
  const computedTotals = fileList.reduce(
    (acc, f) => {
      acc.files += 1;
      acc.srcBytes += f.srcBytes;
      acc.srcLines += f.srcLines;
      acc.fmtBytes += f.fmtBytes;
      acc.fmtLines += f.fmtLines;
      acc.chunks += f.chunkCount;
      if (f.directAstEq) acc.directAstEq += 1;
      if (f.idempotentAstEq) acc.idempotentAstEq += 1;
      if (f.ast) {
        for (const k of Object.keys(acc.ast)) {
          acc.ast[k] += f.ast[k] ?? 0;
        }
      }
      return acc;
    },
    {
      files: 0,
      srcBytes: 0,
      srcLines: 0,
      fmtBytes: 0,
      fmtLines: 0,
      chunks: 0,
      directAstEq: 0,
      idempotentAstEq: 0,
      errorCases: errorCaseCount,
      ast: {
        items: 0,
        fns: 0,
        structs: 0,
        enums: 0,
        impls: 0,
        traits: 0,
        exprs: 0,
        pats: 0,
        types: 0,
        stmts: 0,
        attrs: 0,
        macros: 0,
        total: 0,
      },
    },
  );

  return { files: fileList, summary, summaryAst, computedTotals };
}

function classifyStructuredLine(line) {
  if (typeof line !== "string") return { recordKind: "EOF", file: null, ppLine: null };
  const sep1 = line.indexOf("|");
  if (sep1 === -1) return { recordKind: "RAW", file: null, ppLine: null };
  const kind = line.slice(0, sep1);
  const rest = line.slice(sep1 + 1);
  if (kind === "PP") {
    const sep2 = rest.indexOf("|");
    if (sep2 !== -1) {
      const file = rest.slice(0, sep2);
      const rest2 = rest.slice(sep2 + 1);
      const sep3 = rest2.indexOf("|");
      const ppLine = sep3 !== -1 ? Number(rest2.slice(0, sep3)) : null;
      return { recordKind: "PP", file, ppLine };
    }
  }
  if (kind === "META" || kind === "AST" || kind === "AST_REPARSED" || kind === "CHUNK" || kind === "END") {
    const sep2 = rest.indexOf("|");
    const file = sep2 === -1 ? rest : rest.slice(0, sep2);
    return { recordKind: kind, file, ppLine: null };
  }
  return { recordKind: kind, file: null, ppLine: null };
}

function firstDiffColumn(a, b) {
  const lhs = a ?? "";
  const rhs = b ?? "";
  const n = Math.min(lhs.length, rhs.length);
  for (let i = 0; i < n; i++) {
    if (lhs.charCodeAt(i) !== rhs.charCodeAt(i)) return i + 1;
  }
  return n + 1;
}

function compareLineByLine(testName, refLines, miresLines) {
  const maxLen = Math.max(refLines.length, miresLines.length);
  let ppLinesCompared = 0;
  let chunkLinesCompared = 0;
  let bytesCompared = 0;
  let mismatchCount = 0;
  let firstDiff = null;
  const sampleDiffs = [];

  for (let i = 0; i < maxLen; i++) {
    const refLine = refLines[i];
    const miresLine = miresLines[i];
    if (refLine !== undefined) {
      bytesCompared += Buffer.byteLength(refLine, "utf8") + 1;
      if (refLine.startsWith("PP|")) ppLinesCompared++;
      else if (refLine.startsWith("CHUNK|")) chunkLinesCompared++;
    }
    if (refLine === miresLine) continue;

    mismatchCount++;
    const meta = classifyStructuredLine(refLine ?? miresLine);
    const diffEntry = {
      test: testName,
      stdoutLine: i + 1,
      recordKind: meta.recordKind,
      file: meta.file,
      prettyPrintLine: meta.ppLine,
      diffColumn: firstDiffColumn(refLine, miresLine),
      nativeLine: refLine === undefined ? "<EOF>" : refLine,
      miresLine: miresLine === undefined ? "<EOF>" : miresLine,
    };
    if (!firstDiff) firstDiff = diffEntry;
    if (sampleDiffs.length < 10) sampleDiffs.push(diffEntry);
  }

  return {
    ok: mismatchCount === 0 && refLines.length === miresLines.length,
    refLineCount: refLines.length,
    miresLineCount: miresLines.length,
    linesCompared: maxLen,
    ppLinesCompared,
    chunkLinesCompared,
    bytesCompared,
    mismatchCount,
    firstDiff,
    sampleDiffs,
  };
}

function runNativeBaseline(channel, release, verbose) {
  const started = Date.now();
  const mode = release ? "release" : "dev";
  const targetDir = path.join(WORK_DIR, "native-target");
  const env = { ...process.env, CARGO_TERM_COLOR: "never", CARGO_NET_OFFLINE: "true" };
  delete env.RUSTUP_TOOLCHAIN;
  delete env.RUSTC_WRAPPER;
  delete env.CARGO_INCREMENTAL;

  const args = [
    `+${channel}`,
    "test",
    "--offline",
    "--manifest-path",
    MANIFEST_PATH,
    "--target-dir",
    targetDir,
    "--color=never",
    "--test",
    TEST_TARGET,
  ];
  if (release) args.push("--release");
  args.push("--", "--test-threads=1", "--show-output");

  const res = spawnSync("cargo", args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    env,
    maxBuffer: MAX_BUFFER_BYTES,
  });

  if (verbose) {
    if (res.stderr) process.stderr.write(res.stderr);
  }

  if (res.status !== 0) {
    throw new Error(
      `Native rustc (${mode}) failed (exit ${res.status}):\n${res.stdout?.slice(-2000) ?? ""}\n${res.stderr?.slice(-2000) ?? ""}`,
    );
  }

  const parsed = parseNativeLibtestOutput(res.stdout || "");
  let passed = 0;
  let failed = 0;
  for (const outcome of parsed.outcomes.values()) {
    if (outcome === "ok") passed++;
    else if (outcome === "FAILED") failed++;
  }
  if (passed === 0 || failed > 0) {
    throw new Error(
      `Native rustc (${mode}) unexpected test counts: passed=${passed}, failed=${failed}`,
    );
  }

  let totalLines = 0;
  let totalPpLines = 0;
  let totalBytes = 0;
  for (const lines of parsed.testLines.values()) {
    totalLines += lines.length;
    for (const l of lines) {
      totalBytes += Buffer.byteLength(l, "utf8") + 1;
      if (l.startsWith("PP|")) totalPpLines++;
    }
  }

  return {
    mode,
    durationMs: Date.now() - started,
    passed,
    failed,
    totalLines,
    totalPpLines,
    totalBytes,
    outcomes: parsed.outcomes,
    testLines: parsed.testLines,
    telemetry: extractCorpusTelemetry(parsed.testLines),
  };
}

function parseWitnessStats(combinedOutput) {
  let recorded = 0;
  let failed = 0;
  let matched = false;
  const re = /\[witness\]\s+recorded=(\d+)\s+failed=(\d+)/g;
  for (const m of combinedOutput.matchAll(re)) {
    matched = true;
    recorded += Number(m[1]);
    failed += Number(m[2]);
  }
  return { matched, recorded, failed };
}

function compileMiresProfile(opts, profile) {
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
    "--test",
    TEST_TARGET,
  ];
  if (opts.verbose) {
    args.push("--verbose");
  }

  const env = {
    ...process.env,
    CARGO_NET_OFFLINE: "true",
    MIRES_ROOT: opts.miresRoot,
    MIRES_WITNESS_CHECK: opts.witness,
    MIRES_WITNESS_STRICT: opts.witnessStrict,
  };
  delete env.CARGO_INCREMENTAL;

  const res = spawnSync(opts.cargoMires, args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    env,
    maxBuffer: MAX_BUFFER_BYTES,
  });

  const combined = `${res.stdout || ""}\n${res.stderr || ""}`;
  if (opts.verbose) {
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
  }

  if (res.status !== 0) {
    throw new Error(
      `cargo-mires test --no-run (profile=${profile}) failed with exit ${res.status}:\n${combined.slice(-4000)}`,
    );
  }

  const witnessStats = parseWitnessStats(combined);
  if (opts.witnessStrict === "1" && witnessStats.failed > 0) {
    throw new Error(
      `Witness verification failed for profile=${profile}: recorded=${witnessStats.recorded}, failed=${witnessStats.failed}`,
    );
  }

  let execPath = null;
  const lineRe = /^\s+([^\s]+)\s+\((.+)\)\s*$/;
  for (const line of (res.stdout || "").split(/\r?\n/)) {
    const m = line.match(lineRe);
    if (m && m[1] === TEST_TARGET) {
      execPath = m[2];
    }
  }
  if (!execPath || !fs.existsSync(execPath)) {
    throw new Error(
      `Compiled test binary for '${TEST_TARGET}' not found in cargo-mires output (profile=${profile}).\nStdout:\n${res.stdout}`,
    );
  }

  const mjsPath = `${execPath}.mjs`;
  fs.copyFileSync(execPath, mjsPath);
  const rawBytesBuf = fs.readFileSync(mjsPath);
  const bundleBytes = rawBytesBuf.length;
  const bundleGzipBytes = gzipSync(rawBytesBuf, { level: 9 }).length;

  return {
    profile,
    compileDurationMs: Date.now() - started,
    execPath,
    mjsPath,
    bundleBytes,
    bundleGzipBytes,
    witnessStats,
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

function executeAndDiff({ engine, harnessPath, compiled, nativeBaseline, timeoutMs, verbose }) {
  const started = Date.now();
  const cmdArgs = engine.runArgs(harnessPath, compiled.mjsPath);
  const res = spawnSync(engine.bin, cmdArgs, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    env: { ...process.env, MIRES_TEST_ARGS: "" },
    timeout: timeoutMs,
    maxBuffer: MAX_BUFFER_BYTES,
  });

  const durationMs = Date.now() - started;
  const stdout = res.stdout || "";
  const stderr = res.stderr || "";

  if (verbose) {
    console.log(`--- [${compiled.profile}/${engine.name}] exit=${res.status} (${(durationMs / 1000).toFixed(2)}s) ---`);
    if (stderr) process.stderr.write(stderr);
  }

  const parsed = parseMiresLibtestOutput(stdout);

  let passed = 0;
  let failed = 0;
  let linesCompared = 0;
  let ppLinesCompared = 0;
  let chunkLinesCompared = 0;
  let bytesCompared = 0;
  let lineMismatches = 0;
  const failures = [];

  for (const [testName, nativeOutcome] of nativeBaseline.outcomes.entries()) {
    const miresOutcome = parsed.outcomes.get(testName);
    if (!miresOutcome) {
      failed++;
      failures.push({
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
      failed++;
      failures.push({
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

    const refLines = nativeBaseline.testLines.get(testName) ?? [];
    const miresLines = parsed.testLines.get(testName) ?? [];
    const diff = compareLineByLine(testName, refLines, miresLines);
    linesCompared += diff.linesCompared;
    ppLinesCompared += diff.ppLinesCompared;
    chunkLinesCompared += diff.chunkLinesCompared;
    bytesCompared += diff.bytesCompared;
    lineMismatches += diff.mismatchCount;

    if (!diff.ok) {
      failed++;
      failures.push({
        test: testName,
        kind: "stdout-line-mismatch",
        native: nativeOutcome,
        mires: miresOutcome,
        refLineCount: diff.refLineCount,
        miresLineCount: diff.miresLineCount,
        mismatchCount: diff.mismatchCount,
        firstDiff: diff.firstDiff,
        sampleDiffs: diff.sampleDiffs,
      });
      continue;
    }

    passed++;
  }

  // Also check for unexpected extra tests reported by Mires.
  for (const testName of parsed.outcomes.keys()) {
    if (!nativeBaseline.outcomes.has(testName)) {
      failed++;
      failures.push({
        test: testName,
        kind: "unexpected-test",
        native: null,
        mires: parsed.outcomes.get(testName),
      });
    }
  }

  if (res.status !== 0 && failures.length === 0) {
    failed++;
    failures.push({
      test: "<process>",
      kind: "nonzero-exit",
      exitCode: res.status,
      signal: res.signal,
      stderrSnippet: stderr.slice(0, 1200),
      stdoutSnippet: stdout.slice(-1200),
    });
  }

  return {
    profile: compiled.profile,
    engine: engine.name,
    engineVersion: engine.version,
    durationMs,
    exitCode: res.status,
    signal: res.signal ?? null,
    passed,
    failed,
    linesCompared,
    ppLinesCompared,
    chunkLinesCompared,
    bytesCompared,
    lineMismatches,
    exactLineParity: failed === 0 && lineMismatches === 0 && res.status === 0,
    ok: failed === 0 && lineMismatches === 0 && res.status === 0,
    failures,
  };
}

function fmtBytes(n) {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

function renderScorecard(receipt) {
  const lines = [];
  const totals = receipt.corpus.computedTotals;
  const ast = totals.ast;

  lines.push("# Mires `syn` + `prettyplease` Self-Hosting Scorecard");
  lines.push("");
  lines.push(`- **Git SHA**: \`${receipt.gitSha}\``);
  lines.push(`- **Rustc**: \`${receipt.rustcVersion}\``);
  lines.push(
    `- **\`#![forbid(unsafe_code)]\` Verified**: ${receipt.forbidUnsafeFiles.length}/${receipt.forbidUnsafeFiles.length} Rust source files`,
  );
  lines.push(
    `- **Optimizer Witness**: \`MIRES_WITNESS_CHECK=${receipt.witnessCheck}\`, \`MIRES_WITNESS_STRICT=${receipt.witnessStrict}\``,
  );
  lines.push(
    `- **Corpus Size**: **${totals.files} files**, **${totals.srcBytes.toLocaleString("en-US")} source bytes** (${totals.srcLines.toLocaleString("en-US")} lines) -> **${totals.fmtBytes.toLocaleString("en-US")} pretty-printed bytes** (${totals.fmtLines.toLocaleString("en-US")} lines)`,
  );
  lines.push(
    `- **AST Nodes Visited**: **${ast.total.toLocaleString("en-US")}** (items=${ast.items}, fns=${ast.fns}, structs=${ast.structs}, enums=${ast.enums}, impls=${ast.impls}, traits=${ast.traits}, exprs=${ast.exprs}, pats=${ast.pats}, types=${ast.types}, stmts=${ast.stmts}, attrs=${ast.attrs}, macros=${ast.macros})`,
  );
  lines.push(
    `- **Idempotence & Roundtrip**: ${totals.idempotentAstEq}/${totals.files} files idempotent + structurally equal (\`direct_ast_eq=${totals.directAstEq}/${totals.files}\`), ${totals.errorCases} negative syntax diagnostic cases`,
  );
  if (receipt.corpus.summary?.corpusSha256) {
    lines.push(`- **Corpus SHA-256**: \`${receipt.corpus.summary.corpusSha256}\``);
  }
  lines.push(`- **Overall Status**: **${receipt.ok ? "PASS" : "FAIL"}**`);
  lines.push("");

  lines.push("## Build, Witness & Bundle Sizes");
  lines.push("");
  lines.push("| Profile | Compile Time | Bundle Size (Raw) | Bundle Size (Gzip) | Witnesses Recorded | Witnesses Failed |");
  lines.push("|---|---:|---:|---:|---:|---:|");
  for (const profile of receipt.profiles) {
    const p = receipt.profileCompileStats[profile];
    lines.push(
      `| \`${profile}\` | ${(p.compileDurationMs / 1000).toFixed(2)}s | ${p.bundleBytes.toLocaleString("en-US")} B (${fmtBytes(p.bundleBytes)}) | ${p.bundleGzipBytes.toLocaleString("en-US")} B (${fmtBytes(p.bundleGzipBytes)}) | ${p.witnessStats.recorded} | ${p.witnessStats.failed} |`,
    );
  }
  lines.push("");

  lines.push("## Line-by-Line Differential Parity Matrix");
  lines.push("");
  lines.push(
    "| Profile | Engine | Version | Tests Passed | Failed | Total Lines Diffed | Pretty-Printed Lines | Bytes Diffed | Line Mismatches | Runtime | Status |",
  );
  lines.push("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|");
  for (const run of receipt.runs) {
    lines.push(
      `| \`${run.profile}\` | \`${run.engine}\` | \`${run.engineVersion}\` | ${run.passed} | ${run.failed} | ${run.linesCompared.toLocaleString("en-US")} | ${run.ppLinesCompared.toLocaleString("en-US")} | ${run.bytesCompared.toLocaleString("en-US")} | ${run.lineMismatches} | ${(run.durationMs / 1000).toFixed(2)}s | ${run.ok ? "PASS (100%)" : "FAIL"} |`,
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

  lines.push("## Embedded Corpus Breakdown");
  lines.push("");
  lines.push("| File | Subsystem | Src Bytes | Src Lines | Fmt Bytes | Fmt Lines | AST Nodes | Idempotent | Direct AST Eq | Fmt SHA-256 (prefix) |");
  lines.push("|---|---|---:|---:|---:|---:|---:|:---:|:---:|---|");
  for (const f of receipt.corpus.files) {
    lines.push(
      `| \`${f.path}\` | \`${f.subsystem}\` | ${f.srcBytes.toLocaleString("en-US")} | ${f.srcLines} | ${f.fmtBytes.toLocaleString("en-US")} | ${f.fmtLines} | ${(f.ast?.total ?? 0).toLocaleString("en-US")} | ${f.idempotentAstEq ? "yes" : "NO"} | ${f.directAstEq ? "yes" : "norm"} | \`${f.fmtSha256.slice(0, 16)}\` |`,
    );
  }
  lines.push("");

  const allFailures = receipt.runs.flatMap((r) =>
    r.failures.map((f) => ({ ...f, profile: r.profile, engine: r.engine })),
  );
  if (allFailures.length > 0) {
    lines.push("## Divergences & Failures");
    lines.push("");
    for (const f of allFailures) {
      lines.push(`### \`[${f.profile}/${f.engine}] ${f.test}\` (\`${f.kind}\`)`);
      lines.push("");
      if (f.firstDiff) {
        const d = f.firstDiff;
        const loc = d.file
          ? `${d.file}${d.prettyPrintLine ? `:${d.prettyPrintLine}` : ""} (${d.recordKind}, stdout line ${d.stdoutLine}, col ${d.diffColumn})`
          : `stdout line ${d.stdoutLine}, col ${d.diffColumn} (${d.recordKind})`;
        lines.push(`- **First divergence**: \`${loc}\` (${f.mismatchCount} differing line(s))`);
        lines.push("```text");
        for (const sd of f.sampleDiffs ?? [d]) {
          const tag = sd.file
            ? `${sd.file}${sd.prettyPrintLine ? `:${sd.prettyPrintLine}` : ""} [stdout:${sd.stdoutLine}]`
            : `[stdout:${sd.stdoutLine}]`;
          lines.push(`@ ${tag}`);
          lines.push(`- native: ${sd.nativeLine}`);
          lines.push(`+ mires : ${sd.miresLine}`);
        }
        lines.push("```");
      }
      if (f.stderrSnippet) {
        lines.push("```text");
        lines.push(f.stderrSnippet.trim());
        lines.push("```");
      }
      lines.push("");
    }
  }

  return `${lines.join("\n")}\n`;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));

  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Build it with: unset CARGO_INCREMENTAL && bash scripts/build.sh --locked`,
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
  const harnessPath = writeEngineHarness();

  console.log(
    `==> Mires syn + prettyplease Self-Hosting Suite (${forbidUnsafeFiles.length} #![forbid(unsafe_code)] files verified)`,
  );
  console.log(
    `    Profiles: ${opts.profiles.join(", ")} (MIRES_WITNESS_CHECK=${opts.witness}, MIRES_WITNESS_STRICT=${opts.witnessStrict})`,
  );
  console.log(
    `    Engines:  ${activeEngines.map((e) => `${e.name} (${e.version})`).join(", ")}${skippedEngines.length ? ` [skipped: ${skippedEngines.map((e) => e.name).join(", ")}]` : ""}`,
  );

  // 1) Native rustc reference baseline(s)
  const needNativeDev = opts.profiles.includes("dev");
  const needNativeRel = opts.profiles.some((p) => p !== "dev");
  const native = { dev: null, release: null };

  if (needNativeDev) {
    console.log("==> Running native rustc baseline (dev)...");
    native.dev = runNativeBaseline(channel, false, opts.verbose);
    console.log(
      `    Native dev: ${native.dev.passed} tests ok, ${native.dev.totalLines.toLocaleString("en-US")} stdout lines (${native.dev.totalPpLines.toLocaleString("en-US")} PP lines, ${native.dev.totalBytes.toLocaleString("en-US")} B) in ${(native.dev.durationMs / 1000).toFixed(2)}s`,
    );
  }
  if (needNativeRel) {
    console.log("==> Running native rustc baseline (release)...");
    native.release = runNativeBaseline(channel, true, opts.verbose);
    console.log(
      `    Native release: ${native.release.passed} tests ok, ${native.release.totalLines.toLocaleString("en-US")} stdout lines (${native.release.totalPpLines.toLocaleString("en-US")} PP lines, ${native.release.totalBytes.toLocaleString("en-US")} B) in ${(native.release.durationMs / 1000).toFixed(2)}s`,
    );
  }

  // Sanity-check that native dev and native release agree 100% line-by-line when both ran.
  if (native.dev && native.release) {
    for (const testName of native.dev.outcomes.keys()) {
      const d = compareLineByLine(
        testName,
        native.dev.testLines.get(testName) ?? [],
        native.release.testLines.get(testName) ?? [],
      );
      if (!d.ok) {
        throw new Error(
          `Native dev vs native release nondeterminism in ${testName} at stdout line ${d.firstDiff?.stdoutLine}`,
        );
      }
    }
  }

  const canonicalNative = native.release ?? native.dev;

  // 2) Compile each Mires profile and execute across every active JS engine
  const profileCompileStats = {};
  const runs = [];

  for (const profile of opts.profiles) {
    console.log(`==> Compiling syn-selfhost with cargo-mires (profile=${profile})...`);
    const compiled = compileMiresProfile(opts, profile);
    profileCompileStats[profile] = {
      compileDurationMs: compiled.compileDurationMs,
      bundleBytes: compiled.bundleBytes,
      bundleGzipBytes: compiled.bundleGzipBytes,
      witnessStats: compiled.witnessStats,
    };
    console.log(
      `    Compiled ${TEST_TARGET} in ${(compiled.compileDurationMs / 1000).toFixed(2)}s | bundle=${fmtBytes(compiled.bundleBytes)} (gzip ${fmtBytes(compiled.bundleGzipBytes)}) | witness recorded=${compiled.witnessStats.recorded} failed=${compiled.witnessStats.failed}`,
    );

    const baseline = profile === "dev" ? native.dev : native.release;
    for (const engine of activeEngines) {
      const run = executeAndDiff({
        engine,
        harnessPath,
        compiled,
        nativeBaseline: baseline,
        timeoutMs: opts.timeoutMs,
        verbose: opts.verbose,
      });
      runs.push(run);
      console.log(
        `    [${profile} / ${engine.name}] ${run.passed}/${baseline.passed} tests ok | ${run.linesCompared.toLocaleString("en-US")} lines (${run.ppLinesCompared.toLocaleString("en-US")} PP) | mismatches=${run.lineMismatches} | ${(run.durationMs / 1000).toFixed(2)}s -> ${run.ok ? "PASS" : "FAIL"}`,
      );
    }
  }

  const allOk = runs.every((r) => r.ok);

  const receipt = {
    schema: 1,
    suite: "syn-selfhost",
    timestamp: new Date().toISOString(),
    gitSha,
    rustcVersion,
    witnessCheck: opts.witness,
    witnessStrict: opts.witnessStrict,
    forbidUnsafeFiles,
    profiles: opts.profiles,
    activeEngines: activeEngines.map((e) => ({ name: e.name, version: e.version })),
    skippedEngines: skippedEngines.map((e) => ({ name: e.name })),
    corpus: canonicalNative.telemetry,
    native: {
      dev: native.dev
        ? {
            passed: native.dev.passed,
            failed: native.dev.failed,
            totalLines: native.dev.totalLines,
            totalPpLines: native.dev.totalPpLines,
            totalBytes: native.dev.totalBytes,
            durationMs: native.dev.durationMs,
          }
        : null,
      release: native.release
        ? {
            passed: native.release.passed,
            failed: native.release.failed,
            totalLines: native.release.totalLines,
            totalPpLines: native.release.totalPpLines,
            totalBytes: native.release.totalBytes,
            durationMs: native.release.durationMs,
          }
        : null,
    },
    profileCompileStats,
    runs,
    ok: allOk,
  };

  fs.mkdirSync(opts.outDir, { recursive: true });
  const receiptPath = path.join(opts.outDir, "syn-selfhost-receipt.json");
  const scorecardPath = path.join(opts.outDir, "syn-selfhost-scorecard.md");
  fs.writeFileSync(receiptPath, `${JSON.stringify(receipt, null, 2)}\n`, "utf8");
  fs.writeFileSync(scorecardPath, renderScorecard(receipt), "utf8");

  console.log(`==> Wrote ${path.relative(REPO_ROOT, receiptPath)}`);
  console.log(`==> Wrote ${path.relative(REPO_ROOT, scorecardPath)}`);

  if (!allOk) {
    console.error("==> SYN SELF-HOST SUITE FAILED! Divergences:");
    for (const run of runs) {
      for (const f of run.failures) {
        console.error(`  FAIL [${run.profile}/${run.engine}] ${f.test} (${f.kind})`);
        if (f.firstDiff) {
          const d = f.firstDiff;
          const loc = d.file
            ? `${d.file}${d.prettyPrintLine ? `:${d.prettyPrintLine}` : ""} (${d.recordKind}, stdout line ${d.stdoutLine}, col ${d.diffColumn})`
            : `stdout line ${d.stdoutLine}, col ${d.diffColumn} (${d.recordKind})`;
          console.error(`    First divergence at ${loc} (${f.mismatchCount} differing lines):`);
          console.error(`    - native: ${d.nativeLine}`);
          console.error(`    + mires : ${d.miresLine}`);
        }
        if (f.stderrSnippet) {
          console.error(f.stderrSnippet.trim());
        }
      }
    }
    process.exit(1);
  }

  console.log("==> SYN SELF-HOST SUITE PASSED 100% LINE-BY-LINE PARITY!");
}

try {
  main();
} catch (err) {
  console.error(`ERROR: ${err.message}`);
  process.exit(1);
}
