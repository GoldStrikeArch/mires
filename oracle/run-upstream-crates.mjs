#!/usr/bin/env node
// Upstream crates.io Differential Oracle Runner for Mires (Rust -> JS).
//
// Compiles and executes real, 100% unmodified upstream crates.io unit and
// integration test suites via `cargo mires test --diff` (with optimizer proof
// witness replay `MIRES_WITNESS_CHECK=1` enabled by default).
//
// Zero vendoring: resolves exact pinned crate versions from `oracle/crates/Cargo.lock`
// in `${CARGO_HOME:-$HOME/.cargo}/registry/src/` (automatically running `cargo fetch`
// if sources are not yet unpacked), symlinks upstream `.rs` sources unmodified into
// `target/oracle-work/upstream-crates/<crate>/`, and runs Cargo offline against the
// pinned lockfile.
//
// Outputs:
//   - build/oracle/upstream-crates-receipt.json
//   - build/oracle/upstream-crates-scorecard.md
//
// Exits non-zero on ANY compilation failure, runtime failure, witness mismatch,
// or native-vs-Mires differential test mismatch.

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const MIRES_ROOT = process.env.MIRES_ROOT
  ? path.resolve(process.env.MIRES_ROOT)
  : REPO_ROOT;
const MANIFEST_PATH = path.join(__dirname, "upstream-crates", "manifest.json");
const LOCK_PATH = path.join(__dirname, "crates", "Cargo.lock");
const CRATES_MANIFEST_PATH = path.join(__dirname, "crates", "Cargo.toml");

const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const PROFILE_ALIASES = {
  release: "release-speed",
};

const DEFAULT_PROPTEST_CASES = "32";
const DEFAULT_PROPTEST_RNG_ALGORITHM = "cc";
const DEFAULT_QUICKCHECK_TESTS = "32";
const DEFAULT_PROPTEST_SEED =
  "73656564323032366d6972657370726f70746573743030303030303030303031";

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}

// Dev-dependencies that are never usable on mires32-unwind or unavailable offline.
const DEFAULT_DROPPED_DEV_DEPS = [
  "wasm-bindgen",
  "wasm-bindgen-test",
  "criterion",
  "quickcheck",
  "proptest",
  "trybuild",
  "tempfile",
  "tokio",
  "rayon",
];

function parseArgs(argv) {
  let tier = "fast";
  let only = null;
  let profiles = null;
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let compareStdout = false;
  let fixtureFs = false;
  let proptestCases = process.env.PROPTEST_CASES ?? DEFAULT_PROPTEST_CASES;
  let quickcheckTests = process.env.QUICKCHECK_TESTS ?? DEFAULT_QUICKCHECK_TESTS;
  let proptestSeed = process.env.MIRES_PROPTEST_SEED ?? DEFAULT_PROPTEST_SEED;
  let jobs = Math.max(1, Math.min(4, os.cpus().length));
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
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i];
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length);
    } else if (a === "--compare-stdout") {
      compareStdout = true;
    } else if (a === "--no-compare-stdout") {
      compareStdout = false;
    } else if (a === "--fixture-fs") {
      fixtureFs = true;
    } else if (a === "--proptest-cases" && i + 1 < argv.length) {
      proptestCases = argv[++i];
    } else if (a.startsWith("--proptest-cases=")) {
      proptestCases = a.slice("--proptest-cases=".length);
    } else if (a === "--quickcheck-tests" && i + 1 < argv.length) {
      quickcheckTests = argv[++i];
    } else if (a.startsWith("--quickcheck-tests=")) {
      quickcheckTests = a.slice("--quickcheck-tests=".length);
    } else if (a === "--proptest-seed" && i + 1 < argv.length) {
      proptestSeed = argv[++i];
    } else if (a.startsWith("--proptest-seed=")) {
      proptestSeed = a.slice("--proptest-seed=".length);
    } else if (a === "--jobs" && i + 1 < argv.length) {
      jobs = Number(argv[++i]);
    } else if (a.startsWith("--jobs=")) {
      jobs = Number(a.slice("--jobs=".length));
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
      console.log(`Usage: node oracle/run-upstream-crates.mjs [OPTIONS]

Options:
  --tier <fast|full>         Suite tier (default: fast)
  --only <c1,c2,...>         Run only specific crate names from manifest.json
  --profiles <p1,p2,...>     Profiles: ${CANONICAL_PROFILES.join(", ")}
                             (default: dev for fast, dev,release-size,release-speed for full)
  --witness <0|1>            Set MIRES_WITNESS_CHECK (default: 1)
  --compare-stdout           Capture and diff per-test stdout against native cargo test
  --no-compare-stdout        Disable per-test stdout comparison (default)
  --fixture-fs               Mount read-only fixture FS for every crate (otherwise per-crate manifest.json)
  --proptest-cases <N>       Pinned PROPTEST_CASES count (default: ${DEFAULT_PROPTEST_CASES})
  --quickcheck-tests <N>     Pinned QUICKCHECK_TESTS count (default: ${DEFAULT_QUICKCHECK_TESTS})
  --proptest-seed <hex>      Deterministic MIRES_PROPTEST_SEED value
  --jobs <N>                 Max concurrent crate workers per profile (default: ${jobs})
  --out-dir <path>           Output directory (default: build/oracle)
  --cargo-mires <path>       Path to cargo-mires binary
  -v, --verbose              Print full cargo-mires output for every crate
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
  if (!Number.isInteger(jobs) || jobs < 1) {
    throw new Error(`Invalid --jobs '${jobs}'; expected a positive integer`);
  }

  const rawProfiles =
    profiles ?? (tier === "full" ? [...CANONICAL_PROFILES] : ["dev"]);
  const selectedProfiles = [];
  for (const raw of rawProfiles) {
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

  if (!/^\d+$/.test(proptestCases) || Number(proptestCases) < 1) {
    throw new Error(`Invalid --proptest-cases '${proptestCases}'; expected a positive integer`);
  }
  if (!/^\d+$/.test(quickcheckTests) || Number(quickcheckTests) < 1) {
    throw new Error(`Invalid --quickcheck-tests '${quickcheckTests}'; expected a positive integer`);
  }
  if (!proptestSeed || !/^[0-9a-fA-F]+$/.test(proptestSeed)) {
    throw new Error(`Invalid --proptest-seed '${proptestSeed}'; expected a hex string`);
  }

  return {
    tier,
    only,
    profiles: selectedProfiles,
    witness,
    compareStdout,
    fixtureFs,
    proptestCases,
    quickcheckTests,
    proptestSeed,
    jobs,
    outDir,
    cargoMires,
    verbose,
  };
}

function getRustcVersion() {
  const res = spawnSync("rustc", ["--version"], { cwd: REPO_ROOT, encoding: "utf8" });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function getGitSha() {
  const res = spawnSync("git", ["rev-parse", "--short", "HEAD"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function parseCargoLock(lockText) {
  const pkgs = new Map(); // name -> version[]
  for (const block of lockText.split("[[package]]\n").slice(1)) {
    const name = block.match(/^name = "([^"]+)"/m)?.[1];
    const version = block.match(/^version = "([^"]+)"/m)?.[1];
    const source = block.match(/^source = "([^"]+)"/m)?.[1];
    if (name && version && source) {
      if (!pkgs.has(name)) pkgs.set(name, []);
      pkgs.get(name).push(version);
    }
  }
  return pkgs;
}

function semverCompat(reqStr, versions) {
  if (!versions || versions.length === 0) return false;
  if (!reqStr || reqStr === "*") return true;
  const clauses = reqStr.split(",").map((s) => s.trim()).filter(Boolean);
  return versions.some((v) => {
    const vp = v.split("-")[0].split("+")[0].split(".").map(Number);
    const cmp = (a, b) => {
      for (let i = 0; i < 3; i++) {
        const d = (a[i] || 0) - (b[i] || 0);
        if (d !== 0) return d;
      }
      return 0;
    };
    return clauses.every((clause) => {
      const m = clause.match(/^(>=|<=|>|<|=|\^|~)?\s*([0-9][0-9.]*)$/);
      if (!m) return true;
      const op = m[1] || "^";
      const parts = m[2].split(".").map(Number);
      const maj = parts[0] || 0;
      const min = parts[1];
      const pat = parts[2];
      if (op === ">=") return cmp(vp, [maj, min ?? 0, pat ?? 0]) >= 0;
      if (op === ">") return cmp(vp, [maj, min ?? 0, pat ?? 0]) > 0;
      if (op === "<=") return cmp(vp, [maj, min ?? 999999, pat ?? 999999]) <= 0;
      if (op === "<") return cmp(vp, [maj, min ?? 0, pat ?? 0]) < 0;
      if (op === "=") return vp[0] === maj && (min === undefined || vp[1] === min) && (pat === undefined || vp[2] === pat);
      if (op === "~") return vp[0] === maj && (min === undefined || vp[1] === min) && (pat === undefined || vp[2] >= pat);
      // Caret (^) semver
      if (maj > 0) return vp[0] === maj && cmp(vp, [maj, min ?? 0, pat ?? 0]) >= 0;
      if (min !== undefined && min > 0) return vp[0] === 0 && vp[1] === min && (pat === undefined || vp[2] >= pat);
      return vp[0] === 0 && vp[1] === 0 && (pat === undefined || vp[2] === pat);
    });
  });
}

function getRegistryIndexDirs() {
  const cargoHome = process.env.CARGO_HOME || path.join(os.homedir(), ".cargo");
  const regSrc = path.join(cargoHome, "registry", "src");
  if (!fs.existsSync(regSrc)) return [];
  return fs
    .readdirSync(regSrc)
    .map((d) => path.join(regSrc, d))
    .filter((d) => fs.statSync(d).isDirectory());
}

function findCrateSrcDir(name, version, indexDirs) {
  const dirName = `${name}-${version}`;
  for (const idx of indexDirs) {
    const candidate = path.join(idx, dirName);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function ensureUpstreamSourcesFetched(selectedCrates) {
  let indexDirs = getRegistryIndexDirs();
  const missing = selectedCrates.filter(
    (c) => !findCrateSrcDir(c.name, c.version, indexDirs),
  );
  if (missing.length === 0) return indexDirs;

  console.log(
    `==> Fetching ${missing.length} missing crate source(s) via 'cargo fetch --locked --manifest-path oracle/crates/Cargo.toml'...`,
  );
  const res = spawnSync(
    "cargo",
    ["fetch", "--locked", "--manifest-path", CRATES_MANIFEST_PATH],
    { cwd: REPO_ROOT, encoding: "utf8", stdio: "inherit" },
  );
  if (res.status !== 0) {
    throw new Error(
      `cargo fetch failed with exit code ${res.status ?? 1} while fetching missing crates: ${missing.map((c) => `${c.name}@${c.version}`).join(", ")}`,
    );
  }
  indexDirs = getRegistryIndexDirs();
  const stillMissing = selectedCrates.filter(
    (c) => !findCrateSrcDir(c.name, c.version, indexDirs),
  );
  if (stillMissing.length > 0) {
    throw new Error(
      `Upstream crate source(s) still missing after cargo fetch: ${stillMissing.map((c) => `${c.name}@${c.version}`).join(", ")}`,
    );
  }
  return indexDirs;
}

function escapeRegExp(s) {
  return s.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&");
}

// Rewrites a crates.io normalized Cargo.toml into a standalone offline-resolvable
// workspace manifest without touching any upstream `.rs` files.
function rewriteCargoToml(rawToml, lockPkgs, crateCfg) {
  const keepTests = crateCfg.tests ?? [];
  const keepDevSet = new Set(crateCfg.keepDevDeps ?? []);
  const dropDevSet = new Set([
    ...DEFAULT_DROPPED_DEV_DEPS.filter((d) => !keepDevSet.has(d)),
    ...(crateCfg.dropDevDeps ?? []),
  ]);
  const dropOptSet = new Set(crateCfg.dropOptDeps ?? []);
  const clearFeatures = crateCfg.clearFeatures ?? [];

  const sections = [];
  let current = { header: null, lines: [] };
  for (const line of rawToml.split("\n")) {
    const trimmed = line.trim();
    if (
      (trimmed.startsWith("[") && !trimmed.startsWith("[[") && trimmed.endsWith("]")) ||
      (trimmed.startsWith("[[") && trimmed.endsWith("]]"))
    ) {
      sections.push(current);
      current = { header: trimmed, lines: [line] };
    } else {
      current.lines.push(line);
    }
  }
  sections.push(current);

  const removedOptDeps = new Set();
  const keptSections = [];

  for (const sec of sections) {
    const h = sec.header;
    if (!h) {
      keptSections.push(sec);
      continue;
    }
    if (
      h === "[[bench]]" ||
      h === "[[example]]" ||
      h === "[[bin]]" ||
      h.startsWith("[package.metadata") ||
      h.startsWith("[badges") ||
      h.startsWith("[profile.") ||
      h.startsWith("[lints")
    ) {
      continue;
    }
    if (h === "[[test]]") {
      const tname = sec.lines.join("\n").match(/^\s*name\s*=\s*"([^"]+)"/m)?.[1];
      if (!tname || !keepTests.includes(tname)) continue;
      keptSections.push(sec);
      continue;
    }

    const depMatch = h.match(
      /^\[(?:target\.[^\]]+\.)?(dependencies|dev-dependencies|build-dependencies)\.([^\]]+)\]$/,
    );
    if (depMatch) {
      const kind = depMatch[1];
      const depKey = depMatch[2].replace(/^"|"$/g, "");
      const body = sec.lines.join("\n");
      const pkgMatch = body.match(/^\s*package\s*=\s*"([^"]+)"/m);
      const verMatch = body.match(/^\s*version\s*=\s*"([^"]+)"/m);
      const isOpt = /^\s*optional\s*=\s*true\b/m.test(body);
      const realPkg = pkgMatch ? pkgMatch[1] : depKey;
      const compat = semverCompat(verMatch?.[1], lockPkgs.get(realPkg));

      if (
        kind === "dev-dependencies" &&
        (dropDevSet.has(realPkg) || dropDevSet.has(depKey) || !compat)
      ) {
        continue;
      }
      if (
        kind === "dependencies" &&
        isOpt &&
        (dropOptSet.has(realPkg) || dropOptSet.has(depKey) || !compat)
      ) {
        removedOptDeps.add(depKey);
        continue;
      }
      if (kind === "dependencies" && !isOpt && !compat && h.startsWith("[target.")) {
        continue;
      }
      if (kind === "build-dependencies" && !compat) {
        continue;
      }
      keptSections.push(sec);
      continue;
    }

    if (h === "[package]") {
      const filtered = sec.lines.filter(
        (l) => !/^\s*(autobins|autoexamples|autobenches|autotests|default-run)\s*=/.test(l),
      );
      filtered.push(
        "autobins = false",
        "autoexamples = false",
        "autobenches = false",
        "autotests = false",
      );
      keptSections.push({ header: h, lines: filtered });
      continue;
    }

    keptSections.push(sec);
  }

  let hasFeaturesSec = false;
  for (const sec of keptSections) {
    if (sec.header === "[features]") {
      hasFeaturesSec = true;
      let cleaned = sec.lines.slice(1).join("\n");
      for (const dep of removedOptDeps) {
        const esc = escapeRegExp(dep);
        cleaned = cleaned.replace(
          new RegExp(`"(?:dep:)?${esc}(?:\\??/[^"]+)?"\\s*,?`, "g"),
          "",
        );
      }
      for (const cf of clearFeatures) {
        const esc = escapeRegExp(cf);
        cleaned = cleaned.replace(
          new RegExp(`^\\s*"?${esc}"?\\s*=\\s*\\[[\\s\\S]*?\\]`, "gm"),
          `"${cf}" = []`,
        );
      }
      const existingFeats = new Set(
        [...cleaned.matchAll(/^\s*"?([A-Za-z0-9_-]+)"?\s*=/gm)].map((m) => m[1]),
      );
      const extra = [];
      for (const dep of removedOptDeps) {
        if (!existingFeats.has(dep)) extra.push(`"${dep}" = []`);
      }
      sec.lines = ["[features]", cleaned, ...extra];
    }
  }
  if (!hasFeaturesSec && removedOptDeps.size > 0) {
    keptSections.push({
      header: "[features]",
      lines: ["[features]", ...[...removedOptDeps].map((d) => `"${d}" = []`)],
    });
  }

  let out = "[workspace]\n\n" + keptSections.map((s) => s.lines.join("\n")).join("\n") + "\n";
  if (crateCfg.enableGetrandom02Custom) {
    out += `\n[dev-dependencies.mires_getrandom_02_custom]\npackage = "getrandom"\nversion = "0.2"\nfeatures = ["custom"]\n`;
  }
  if (crateCfg.enableGetrandom03) {
    out += `\n[dev-dependencies.getrandom]\nversion = "0.3"\n`;
  }
  for (const t of keepTests) {
    const esc = escapeRegExp(t);
    if (!new RegExp(`\\[\\[test\\]\\][\\s\\S]*?name\\s*=\\s*"${esc}"`).test(out)) {
      out += `\n[[test]]\nname = "${t}"\n`;
    }
  }
  return out;
}

function materializeCrateHarness(workRoot, srcDir, lockPkgs, crateCfg) {
  const pkgDir = path.join(workRoot, `${crateCfg.name}-${crateCfg.version}`);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(pkgDir, { recursive: true });

  for (const entry of fs.readdirSync(srcDir)) {
    if (["Cargo.toml", "Cargo.lock", "target", "benches", "examples"].includes(entry)) {
      continue;
    }
    fs.symlinkSync(path.join(srcDir, entry), path.join(pkgDir, entry));
  }

  const rawToml = fs.readFileSync(path.join(srcDir, "Cargo.toml"), "utf8");
  const rewritten = rewriteCargoToml(rawToml, lockPkgs, crateCfg);
  const manifestPath = path.join(pkgDir, "Cargo.toml");
  fs.writeFileSync(manifestPath, rewritten);
  fs.copyFileSync(LOCK_PATH, path.join(pkgDir, "Cargo.lock"));
  return { manifestPath, pkgDir, srcDir };
}

function parseCargoMiresOutput(output) {
  const binaries = [];
  let currentBin = null;
  for (const line of output.split("\n")) {
    const runMatch = line.match(/^\s*Running (?:unittests|tests|bin) ([^\s(]+)/);
    if (runMatch) {
      currentBin = runMatch[1];
      continue;
    }
    const resMatch = line.match(
      /^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out/,
    );
    if (resMatch && currentBin) {
      binaries.push({
        name: currentBin,
        status: resMatch[1],
        passed: Number(resMatch[2]),
        failed: Number(resMatch[3]),
        ignored: Number(resMatch[4]),
        filteredOut: Number(resMatch[5]),
      });
      currentBin = null;
    }
  }

  const diffMatch = output.match(
    /Differential check (PASSED|FAILED)(?: \(\+ stdout parity\))?: (\d+)\/(\d+) tests matched native rustc \((\d+) passed, (\d+) failed, (\d+) ignored\)/,
  );
  const diffFailedMatch = output.match(/error: differential check FAILED \((\d+) mismatch/);

  let passed = binaries.reduce((acc, b) => acc + b.passed, 0);
  let failed = binaries.reduce((acc, b) => acc + b.failed, 0);
  let ignored = binaries.reduce((acc, b) => acc + b.ignored, 0);
  let diffMatched = false;
  let diffTotal = passed + failed + ignored;

  if (diffMatch) {
    diffMatched = diffMatch[1] === "PASSED";
    diffTotal = Number(diffMatch[3]);
    passed = Number(diffMatch[4]);
    failed = Number(diffMatch[5]);
    ignored = Number(diffMatch[6]);
  } else if (diffFailedMatch) {
    diffMatched = false;
  }

  return {
    binaries,
    passed,
    failed,
    ignored,
    diffMatched,
    diffTotal,
  };
}

function runCrateProfile({
  cargoMires,
  manifestPath,
  pkgDir,
  srcDir,
  targetDir,
  profile,
  witness,
  compareStdout,
  globalFixtureFs,
  proptestCases,
  quickcheckTests,
  proptestSeed,
  crateCfg,
  verbose,
}) {
  return new Promise((resolve) => {
    const useFixtureFs = Boolean(crateCfg.fixtureFs || globalFixtureFs);
    const args = [
      "mires",
      "test",
      "--diff",
      ...(compareStdout ? ["--compare-stdout"] : []),
      ...(useFixtureFs ? ["--fixture-fs", pkgDir, "--fixture-fs", srcDir] : []),
      "--manifest-path",
      manifestPath,
      "--target-dir",
      targetDir,
      "--mires-root",
      MIRES_ROOT,
    ];
    if (profile === "release-size" || profile === "release-speed") {
      args.push("--profile", profile);
    }
    if (crateCfg.noDefaultFeatures) {
      args.push("--no-default-features");
    }
    if (crateCfg.features && crateCfg.features.length > 0) {
      args.push("--features", crateCfg.features.join(","));
    }
    if (crateCfg.lib) {
      args.push("--lib");
    }
    for (const t of crateCfg.tests ?? []) {
      args.push("--test", t);
    }

    const skipKeys = [
      ...Object.keys(crateCfg.skippedTests ?? {}),
      ...(profile === "dev" ? Object.keys(crateCfg.devSkippedTests ?? {}) : []),
      ...(profile !== "dev" ? Object.keys(crateCfg.releaseSkippedTests ?? {}) : []),
    ];
    if (skipKeys.length > 0) {
      args.push("--");
      for (const s of skipKeys) {
        args.push("--skip", s);
      }
    }

    const env = { ...process.env };
    delete env.CARGO_INCREMENTAL;
    env.MIRES_WITNESS_CHECK = witness;
    env.CARGO_NET_OFFLINE = "true";
    // Pinned-seed deterministic property-test controls (honored by proptest,
    // quickcheck, and forwarded to Node by `cargo-mires test`).
    env.PROPTEST_CASES = proptestCases;
    env.PROPTEST_RNG_ALGORITHM =
      process.env.PROPTEST_RNG_ALGORITHM || DEFAULT_PROPTEST_RNG_ALGORITHM;
    env.PROPTEST_DISABLE_FAILURE_PERSISTENCE = "1";
    env.PROPTEST_FORK = "0";
    env.QUICKCHECK_TESTS = quickcheckTests;
    env.MIRES_PROPTEST_SEED = proptestSeed;

    const started = Date.now();
    const child = spawn(cargoMires, args, { cwd: REPO_ROOT, env });
    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (d) => {
      const s = d.toString();
      stdout += s;
      if (verbose) process.stdout.write(s);
    });
    child.stderr.on("data", (d) => {
      const s = d.toString();
      stderr += s;
      if (verbose) process.stderr.write(s);
    });

    child.on("close", (code) => {
      const durationMs = Date.now() - started;
      const combined = `${stdout}\n${stderr}`;
      const parsed = parseCargoMiresOutput(combined);
      const ok =
        code === 0 &&
        parsed.failed === 0 &&
        parsed.diffMatched &&
        parsed.passed > 0;

      if (!ok && !verbose) {
        process.stderr.write(
          `\n--- FAILURE LOG: ${crateCfg.name}@${crateCfg.version} [${profile}] ---\n`,
        );
        if (stdout) process.stderr.write(stdout);
        if (stderr) process.stderr.write(stderr);
        process.stderr.write(`--- END FAILURE LOG ---\n`);
      }

      resolve({
        crate: crateCfg.name,
        version: crateCfg.version,
        category: crateCfg.category ?? "general",
        profile,
        ok,
        exitCode: code ?? 1,
        durationMs,
        fixtureFs: useFixtureFs,
        skippedTestsCount: skipKeys.length,
        targets: {
          lib: Boolean(crateCfg.lib),
          tests: crateCfg.tests ?? [],
        },
        ...parsed,
      });
    });
  });
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires Upstream `crates.io` Differential Test Scorecard");
  lines.push("");
  lines.push(
    `- **Tier**: \`${receipt.tier}\` | **Profiles**: ${receipt.profiles.map((p) => `\`${p}\``).join(", ")} | **Stdout Parity**: \`${receipt.compareStdout ? "on" : "off"}\` | **Witness**: \`${receipt.witnessCheck}\` | **Proptest Cases**: \`${receipt.proptestCases}\` | **Quickcheck Tests**: \`${receipt.quickcheckTests}\` | **Toolchain**: \`${receipt.rustcVersion}\` | **Node**: \`${receipt.nodeVersion}\` | **Commit**: \`${receipt.gitSha}\``,
  );
  lines.push(
    `- **Overall**: ${receipt.allPassed ? "**PASS (100% differential parity)**" : "**FAIL**"} — **${receipt.totals.passed} passed**, ${receipt.totals.failed} failed, ${receipt.totals.ignored} ignored across **${receipt.totals.crates} unmodified upstream crates** (${receipt.runs.length} crate×profile runs, ${receipt.totals.skippedTests} explicit skips, wall time ${formatDuration(receipt.totals.durationMs)})`,
  );
  lines.push("");
  lines.push("## Profile Totals");
  lines.push("");
  lines.push("| Profile | Crates | Status | Passed | Failed | Ignored | Explicit Skips | Cumulative Time |");
  lines.push("|---|---:|---|---:|---:|---:|---:|---:|");
  for (const prof of receipt.profiles) {
    const pruns = receipt.runs.filter((r) => r.profile === prof);
    const profOk = pruns.every((r) => r.ok);
    const passed = pruns.reduce((s, r) => s + r.passed, 0);
    const failed = pruns.reduce((s, r) => s + r.failed, 0);
    const ignored = pruns.reduce((s, r) => s + r.ignored, 0);
    const skips = pruns.reduce((s, r) => s + r.skippedTestsCount, 0);
    const cumMs = pruns.reduce((s, r) => s + r.durationMs, 0);
    lines.push(
      `| \`${prof}\` | ${pruns.length} | ${profOk ? "PASS" : "FAIL"} | ${passed} | ${failed} | ${ignored} | ${skips} | ${formatDuration(cumMs)} |`,
    );
  }

  lines.push("");
  lines.push("## Per-Crate Differential Matrix");
  lines.push("");
  const crateMeta = new Map();
  for (const r of receipt.runs) {
    if (!crateMeta.has(r.crate)) {
      crateMeta.set(r.crate, { version: r.version, category: r.category });
    }
  }
  const crateNames = [...crateMeta.keys()].sort();
  lines.push(
    `| Crate | Version | Category | ${receipt.profiles.map((p) => `\`${p}\``).join(" | ")} | Skips |`,
  );
  lines.push(
    `|---|---|---|${receipt.profiles.map(() => "---:").join("|")}|---:|`,
  );
  for (const cname of crateNames) {
    const meta = crateMeta.get(cname);
    const cells = receipt.profiles.map((prof) => {
      const r = receipt.runs.find((x) => x.crate === cname && x.profile === prof);
      if (!r) {
        const sp = (receipt.skippedProfiles ?? []).find(
          (x) => x.crate === cname && x.profile === prof,
        );
        return sp ? "SKIP" : "-";
      }
      const tag = r.ok ? "PASS" : "FAIL";
      const parity = r.diffMatched ? "" : " MISMATCH";
      return `${tag}${parity} (${r.passed}, ${formatDuration(r.durationMs)})`;
    });
    const maxSkips = Math.max(
      0,
      ...receipt.runs
        .filter((x) => x.crate === cname)
        .map((x) => x.skippedTestsCount),
    );
    lines.push(
      `| \`${cname}\` | \`${meta.version}\` | ${meta.category} | ${cells.join(" | ")} | ${maxSkips} |`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Pass --cargo-mires <path> or run 'unset CARGO_INCREMENTAL && bash scripts/build.sh --locked' from the Mires repository root.`,
    );
  }

  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
  const lockPkgs = parseCargoLock(fs.readFileSync(LOCK_PATH, "utf8"));

  let selectedCrates;
  if (opts.only) {
    const byName = new Map(manifest.crates.map((c) => [c.name, c]));
    selectedCrates = [];
    for (const name of opts.only) {
      const entry = byName.get(name);
      if (!entry) {
        throw new Error(
          `Unknown crate '${name}' in --only. Available crates: ${[...byName.keys()].sort().join(", ")}`,
        );
      }
      selectedCrates.push(entry);
    }
  } else if (opts.tier === "fast") {
    selectedCrates = manifest.crates.filter((c) => c.tier === "fast");
  } else {
    selectedCrates = [...manifest.crates];
  }

  if (selectedCrates.length === 0) {
    throw new Error("No crates selected to run.");
  }

  // Verify every selected crate version matches oracle/crates/Cargo.lock.
  for (const c of selectedCrates) {
    const locked = lockPkgs.get(c.name) ?? [];
    if (!locked.includes(c.version)) {
      throw new Error(
        `Manifest crate ${c.name}@${c.version} is not pinned in oracle/crates/Cargo.lock (found: ${locked.join(", ") || "none"})`,
      );
    }
  }

  const indexDirs = ensureUpstreamSourcesFetched(selectedCrates);

  fs.mkdirSync(opts.outDir, { recursive: true });
  const workRoot = path.join(REPO_ROOT, "target", "oracle-work", "upstream-crates");
  fs.mkdirSync(workRoot, { recursive: true });

  // Materialize ephemeral packages pointing at 100% unmodified upstream sources.
  const prepared = selectedCrates.map((c) => {
    const srcDir = findCrateSrcDir(c.name, c.version, indexDirs);
    if (!srcDir) {
      throw new Error(`Could not locate unpacked source for ${c.name}@${c.version}`);
    }
    const { manifestPath, pkgDir } = materializeCrateHarness(workRoot, srcDir, lockPkgs, c);
    return { cfg: c, manifestPath, pkgDir, srcDir };
  });

  console.log(
    `==> Mires Upstream Crates Differential Oracle (tier=${opts.tier}, crates=${prepared.length}, profiles=${opts.profiles.join(",")}, compare-stdout=${opts.compareStdout ? "on" : "off"}, witness=${opts.witness}, proptest-cases=${opts.proptestCases}, quickcheck-tests=${opts.quickcheckTests}, jobs=${opts.jobs})`,
  );

  const overallStart = Date.now();
  const runs = [];
  const skippedProfiles = [];

  for (const profile of opts.profiles) {
    const eligible = [];
    for (const p of prepared) {
      if ((p.cfg.skipProfiles ?? []).map(normalizeProfile).includes(profile)) {
        skippedProfiles.push({
          crate: p.cfg.name,
          version: p.cfg.version,
          profile,
          reason: p.cfg.skipProfilesReason ?? "Explicitly skipped in manifest.json",
        });
      } else {
        eligible.push(p);
      }
    }
    if (eligible.length === 0) continue;

    console.log(`\n==> Profile [${profile}] (${eligible.length} crate(s))`);

    // Run the lightest crate synchronously on worker 0 so cargo-mires ensures the
    // sysroot for this profile is built once before parallel workers fan out.
    const itemWeight = (p) =>
      (p.cfg.weight ?? 10) + (p.cfg.tests?.length ?? 0) * 2;
    const warmupIdx = eligible.reduce(
      (best, cur, idx) =>
        itemWeight(cur) < itemWeight(eligible[best]) ? idx : best,
      0,
    );
    const warmupItem = eligible[warmupIdx];
    // Longest-Processing-Time-First dispatch eliminates straggler tail latency.
    const remaining = eligible
      .filter((_, i) => i !== warmupIdx)
      .sort((a, b) => itemWeight(b) - itemWeight(a));

    const logResult = (r) => {
      const tag = r.ok ? "PASS" : "FAIL";
      console.log(
        `  [${profile}] ${tag.padEnd(4)} ${(r.crate + "@" + r.version).padEnd(28)} ${String(r.passed).padStart(4)} passed, ${r.failed} failed, ${r.ignored} ignored (diff=${r.diffMatched ? "OK" : "MISMATCH"}, skips=${r.skippedTestsCount}, ${formatDuration(r.durationMs)})`,
      );
    };

    const firstRes = await runCrateProfile({
      cargoMires: opts.cargoMires,
      manifestPath: warmupItem.manifestPath,
      pkgDir: warmupItem.pkgDir,
      srcDir: warmupItem.srcDir,
      targetDir: path.join(workRoot, `target-${profile}-w0`),
      profile,
      witness: opts.witness,
      compareStdout: opts.compareStdout,
      globalFixtureFs: opts.fixtureFs,
      proptestCases: opts.proptestCases,
      quickcheckTests: opts.quickcheckTests,
      proptestSeed: opts.proptestSeed,
      crateCfg: warmupItem.cfg,
      verbose: opts.verbose,
    });
    logResult(firstRes);
    runs.push(firstRes);

    // Fan out remaining crates concurrently across isolated per-worker target dirs.
    const workerCount = Math.min(opts.jobs, Math.max(1, remaining.length));
    let nextIdx = 0;
    const workerFn = async (workerId) => {
      const targetDir = path.join(workRoot, `target-${profile}-w${workerId}`);
      while (nextIdx < remaining.length) {
        const item = remaining[nextIdx++];
        const r = await runCrateProfile({
          cargoMires: opts.cargoMires,
          manifestPath: item.manifestPath,
          pkgDir: item.pkgDir,
          srcDir: item.srcDir,
          targetDir,
          profile,
          witness: opts.witness,
          compareStdout: opts.compareStdout,
          globalFixtureFs: opts.fixtureFs,
          proptestCases: opts.proptestCases,
          quickcheckTests: opts.quickcheckTests,
          proptestSeed: opts.proptestSeed,
          crateCfg: item.cfg,
          verbose: opts.verbose,
        });
        logResult(r);
        runs.push(r);
      }
    };
    if (remaining.length > 0) {
      await Promise.all(
        Array.from({ length: workerCount }, (_, i) => workerFn(i)),
      );
    }
  }

  // Deterministic ordering in receipts & scorecards.
  runs.sort((a, b) => {
    const pCmp = opts.profiles.indexOf(a.profile) - opts.profiles.indexOf(b.profile);
    if (pCmp !== 0) return pCmp;
    return a.crate.localeCompare(b.crate);
  });

  const allPassed = runs.every((r) => r.ok);
  const receipt = {
    schemaVersion: 1,
    timestamp: new Date().toISOString(),
    tier: opts.tier,
    profiles: opts.profiles,
    compareStdout: opts.compareStdout,
    witnessCheck: opts.witness,
    proptestCases: Number(opts.proptestCases),
    quickcheckTests: Number(opts.quickcheckTests),
    proptestSeed: opts.proptestSeed,
    gitSha: getGitSha(),
    rustcVersion: getRustcVersion(),
    nodeVersion: process.version,
    allPassed,
    totals: {
      crates: new Set(runs.map((r) => r.crate)).size,
      runs: runs.length,
      passed: runs.reduce((s, r) => s + r.passed, 0),
      failed: runs.reduce((s, r) => s + r.failed, 0),
      ignored: runs.reduce((s, r) => s + r.ignored, 0),
      skippedTests: runs.reduce((s, r) => s + r.skippedTestsCount, 0),
      skippedProfiles: skippedProfiles.length,
      durationMs: Date.now() - overallStart,
    },
    skippedProfiles,
    runs,
  };

  const receiptPath = path.join(opts.outDir, "upstream-crates-receipt.json");
  const scorecardPath = path.join(opts.outDir, "upstream-crates-scorecard.md");
  const scorecard = renderScorecard(receipt);

  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
  fs.writeFileSync(scorecardPath, scorecard);

  console.log("");
  console.log(scorecard);
  console.log(
    `Wrote ${path.relative(REPO_ROOT, receiptPath)} and ${path.relative(REPO_ROOT, scorecardPath)}`,
  );

  if (!allPassed) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(
    `upstream-crates runner error: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
