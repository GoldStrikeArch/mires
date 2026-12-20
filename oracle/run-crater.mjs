#!/usr/bin/env node
// Crater-style Top-N crates.io Compatibility & Refusal-Bucketing Runner for Mires.
//
// Measures "compile any safe Rust" as a concrete, repeatable metric across a
// curated crates.io corpus (or `--from-lockfile` / `--crates <csv>`). For every
// `(crate, profile)` pair, compiles & differentially tests via
// `cargo mires test --diff` (falling back to `cargo mires build --lib` for
// 0-test libraries or dev-dep-blocked suites), and auto-buckets every outcome:
//
//   - pass                              100% differential parity with native rustc
//   - compile_refusal:<site_id_or_code> Fail-closed lowering/encode/link refusal
//   - stdlib_gap:<symbol>               Missing std::* item (E0432/E0433/E0599/E0277)
//   - runtime_refusal:<msg>             Fail-closed `mires:` runtime guard abort
//   - diff_mismatch                     Silent divergence from native rustc (CRITICAL)
//   - ice:<kind>                        Compiler/linker panic or witness failure (CRITICAL)
//   - timeout                           Per-crate timeout exceeded
//   - env_blocked:<reason>              Host-only / OS / fs / wasm-bindgen / uncached offline
//   - compile_error:<detail>            Other rustc compilation failure
//
// Outputs:
//   - <out-dir>/receipt.json
//   - <out-dir>/histogram.md
//   - <out-dir>/logs/<crate>-<profile>.log (on non-pass outcomes)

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

const DEFAULT_CORPUS_PATH = path.join(__dirname, "crater", "corpus.json");
const UPSTREAM_MANIFEST_PATH = path.join(__dirname, "upstream-crates", "manifest.json");
const LOCK_PATH = path.join(__dirname, "crates", "Cargo.lock");
const CRATES_MANIFEST_PATH = path.join(__dirname, "crates", "Cargo.toml");
const WASI_RUNNER = path.join(REPO_ROOT, "scripts", "wasi-runner.mjs");

const VALID_TIERS = ["smoke", "fast", "full", "extended", "all"];
const VALID_REF_TARGETS = ["native", "wasm32-wasip1", "auto"];

const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const PROFILE_ALIASES = {
  release: "release-speed",
};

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
  "bencher",
  "divan",
  "iai",
  "iai-callgrind",
  "arbitrary",
  "bolero",
  "insta",
  "snapbox",
];

// Package prefixes/suffixes skipped when synthesizing from Cargo.lock (`--from-lockfile`).
const LOCKFILE_SKIP_PATTERNS = [
  /-sys$/,
  /^windows(-|_)/,
  /^winapi/,
  /^wasi$/,
  /^wasm-bindgen/,
  /^js-sys$/,
  /^web-sys$/,
  /^libc$/,
  /^cc$/,
  /^pkg-config$/,
  /^autocfg$/,
  /^proc-macro/,
  /^quote$/,
  /^syn$/,
  /-derive$/,
  /-macros?$/,
  /-impl$/,
  /^version_check$/,
  /^rustversion$/,
  /^cfg-if$/,
];

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}

function stripAnsi(str) {
  return str.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "");
}

function escapeRegExp(s) {
  return s.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&");
}

function parseArgs(argv) {
  let tier = "smoke";
  let crates = null;
  let fromLockfile = false;
  let profiles = ["dev", "release-speed"];
  let refTarget = "auto";
  let jobs = 2;
  let timeoutSecs = 120;
  let offline = false;
  let outDir = path.join(REPO_ROOT, "build", "oracle", "crater");
  let corpusPath = DEFAULT_CORPUS_PATH;
  let maxRefusalRate = null;
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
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
    } else if (a === "--crates" && i + 1 < argv.length) {
      crates = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--crates=")) {
      crates = a.slice("--crates=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--from-lockfile") {
      fromLockfile = true;
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--ref-target" && i + 1 < argv.length) {
      refTarget = argv[++i].trim();
    } else if (a.startsWith("--ref-target=")) {
      refTarget = a.slice("--ref-target=".length).trim();
    } else if (a === "--jobs" && i + 1 < argv.length) {
      jobs = Number(argv[++i]);
    } else if (a.startsWith("--jobs=")) {
      jobs = Number(a.slice("--jobs=".length));
    } else if (a === "--timeout" && i + 1 < argv.length) {
      timeoutSecs = Number(argv[++i]);
    } else if (a.startsWith("--timeout=")) {
      timeoutSecs = Number(a.slice("--timeout=".length));
    } else if (a === "--offline") {
      offline = true;
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--corpus" && i + 1 < argv.length) {
      corpusPath = path.resolve(argv[++i]);
    } else if (a.startsWith("--corpus=")) {
      corpusPath = path.resolve(a.slice("--corpus=".length));
    } else if (a === "--max-refusal-rate" && i + 1 < argv.length) {
      maxRefusalRate = Number(argv[++i]);
    } else if (a.startsWith("--max-refusal-rate=")) {
      maxRefusalRate = Number(a.slice("--max-refusal-rate=".length));
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i];
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length);
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node oracle/run-crater.mjs [OPTIONS]

Crater-style Top-N crates.io compatibility & refusal-bucketing runner for Mires.

Options:
  --tier <smoke|fast|full|extended|all>
                             Corpus tier (default: smoke; smoke=10, fast=25, full=95, extended/all=200+)
  --crates <c1,c2,...>       Run specific crate names (e.g. --crates semver,hex,bumpalo)
  --from-lockfile            Pull crates from oracle/crates/Cargo.lock + upstream manifest
  --profiles <p1,p2,...>     Profiles: ${CANONICAL_PROFILES.join(", ")} (default: dev,release-speed)
  --ref-target <target>      Differential reference target: ${VALID_REF_TARGETS.join("|")} (default: auto)
                             auto tries wasm32-wasip1 when installed and falls back to native if
                             the wasm32-wasip1 reference build fails for host-only test deps
  --jobs <N>                 Parallel workers per profile (default: 2)
  --timeout <secs>           Per-crate timeout in seconds (default: 120)
  --offline                  Only test crates cached in ~/.cargo/registry / Cargo.lock
  --out-dir <dir>            Output directory (default: build/oracle/crater)
  --corpus <path>            Custom corpus JSON (default: oracle/crater/corpus.json)
  --max-refusal-rate <float> Optional CI gate (0.0..=1.0); exit non-zero if exceeded
  --witness <0|1>            Set MIRES_WITNESS_CHECK (default: 1)
  --cargo-mires <path>       Path to cargo-mires binary
  -v, --verbose              Stream full cargo-mires output
  -h, --help                 Show this help
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (!VALID_TIERS.includes(tier)) {
    throw new Error(`Invalid --tier '${tier}'; expected one of: ${VALID_TIERS.join(", ")}`);
  }
  if (!VALID_REF_TARGETS.includes(refTarget)) {
    throw new Error(
      `Invalid --ref-target '${refTarget}'; expected one of: ${VALID_REF_TARGETS.join(", ")}`,
    );
  }
  if (!Number.isInteger(jobs) || jobs < 1) {
    throw new Error(`Invalid --jobs '${jobs}'; expected a positive integer`);
  }
  if (!Number.isFinite(timeoutSecs) || timeoutSecs <= 0) {
    throw new Error(`Invalid --timeout '${timeoutSecs}'; expected positive seconds`);
  }
  if (witness !== "0" && witness !== "1") {
    throw new Error(`Invalid --witness '${witness}'; expected '0' or '1'`);
  }
  if (
    maxRefusalRate !== null &&
    (!Number.isFinite(maxRefusalRate) || maxRefusalRate < 0 || maxRefusalRate > 1)
  ) {
    throw new Error(
      `Invalid --max-refusal-rate '${maxRefusalRate}'; expected a float in [0.0, 1.0]`,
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
    if (!selectedProfiles.includes(p)) selectedProfiles.push(p);
  }
  if (selectedProfiles.length === 0) {
    throw new Error("At least one profile must be selected");
  }

  return {
    tier,
    crates,
    fromLockfile,
    profiles: selectedProfiles,
    refTarget,
    jobs,
    timeoutSecs,
    offline,
    outDir,
    corpusPath,
    maxRefusalRate,
    witness,
    cargoMires,
    verbose,
  };
}

function isWasiTargetInstalled() {
  if (!fs.existsSync(WASI_RUNNER)) return false;
  const sysrootRes = spawnSync("rustc", ["--print", "sysroot"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  if (sysrootRes.status === 0) {
    const sysroot = sysrootRes.stdout.trim();
    if (sysroot && fs.existsSync(path.join(sysroot, "lib", "rustlib", "wasm32-wasip1", "lib"))) {
      return true;
    }
  }
  const rustupRes = spawnSync("rustup", ["target", "list", "--installed"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  if (rustupRes.status === 0) {
    return rustupRes.stdout
      .split(/\r?\n/)
      .some((line) => line.trim() === "wasm32-wasip1");
  }
  return false;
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

function parseSemverParts(v) {
  const core = v.split("-")[0].split("+")[0];
  const parts = core.split(".").map((n) => Number(n) || 0);
  return [parts[0] || 0, parts[1] || 0, parts[2] || 0];
}

function compareSemver(a, b) {
  const pa = parseSemverParts(a);
  const pb = parseSemverParts(b);
  for (let i = 0; i < 3; i++) {
    if (pa[i] !== pb[i]) return pa[i] - pb[i];
  }
  return a.localeCompare(b);
}

function semverCompat(reqStr, versions) {
  if (!versions || versions.length === 0) return false;
  if (!reqStr || reqStr === "*") return true;
  const clauses = reqStr.split(",").map((s) => s.trim()).filter(Boolean);
  return versions.some((v) => {
    const vp = parseSemverParts(v);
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
      if (op === "=")
        return (
          vp[0] === maj &&
          (min === undefined || vp[1] === min) &&
          (pat === undefined || vp[2] === pat)
        );
      if (op === "~")
        return (
          vp[0] === maj &&
          (min === undefined || vp[1] === min) &&
          (pat === undefined || vp[2] >= pat)
        );
      // Caret (^) semver
      if (maj > 0) return vp[0] === maj && cmp(vp, [maj, min ?? 0, pat ?? 0]) >= 0;
      if (min !== undefined && min > 0)
        return vp[0] === 0 && vp[1] === min && (pat === undefined || vp[2] >= pat);
      return vp[0] === 0 && vp[1] === 0 && (pat === undefined || vp[2] === pat);
    });
  });
}

function parseCargoLock(lockText) {
  const pkgs = new Map(); // name -> version[]
  for (const block of lockText.split("[[package]]\n").slice(1)) {
    const name = block.match(/^name = "([^"]+)"/m)?.[1];
    const version = block.match(/^version = "([^"]+)"/m)?.[1];
    const source = block.match(/^source = "([^"]+)"/m)?.[1];
    if (name && version && source) {
      if (!pkgs.has(name)) pkgs.set(name, []);
      if (!pkgs.get(name).includes(version)) pkgs.get(name).push(version);
    }
  }
  for (const vers of pkgs.values()) vers.sort(compareSemver);
  return pkgs;
}

function getCargoHome() {
  return process.env.CARGO_HOME || path.join(os.homedir(), ".cargo");
}

function scanRegistryDirs() {
  const cargoHome = getCargoHome();
  const srcRoot = path.join(cargoHome, "registry", "src");
  const cacheRoot = path.join(cargoHome, "registry", "cache");

  const srcDirs = fs.existsSync(srcRoot)
    ? fs
        .readdirSync(srcRoot)
        .map((d) => path.join(srcRoot, d))
        .filter((d) => fs.statSync(d).isDirectory())
    : [];

  const cacheDirs = fs.existsSync(cacheRoot)
    ? fs
        .readdirSync(cacheRoot)
        .map((d) => path.join(cacheRoot, d))
        .filter((d) => fs.statSync(d).isDirectory())
    : [];

  const cachedVersions = new Map(); // name -> Set<version>
  const srcIndex = new Map(); // `${name}@${version}` -> path
  const tarballIndex = new Map(); // `${name}@${version}` -> path

  const recordVer = (name, ver) => {
    if (!cachedVersions.has(name)) cachedVersions.set(name, new Set());
    cachedVersions.get(name).add(ver);
  };

  for (const dir of srcDirs) {
    for (const entry of fs.readdirSync(dir)) {
      const m = entry.match(/^(.+)-(\d+\.\d+\.\d+.*)$/);
      if (!m) continue;
      const full = path.join(dir, entry);
      if (!fs.statSync(full).isDirectory()) continue;
      recordVer(m[1], m[2]);
      srcIndex.set(`${m[1]}@${m[2]}`, full);
    }
  }

  for (const dir of cacheDirs) {
    for (const entry of fs.readdirSync(dir)) {
      const m = entry.match(/^(.+)-(\d+\.\d+\.\d+.*)\.crate$/);
      if (!m) continue;
      recordVer(m[1], m[2]);
      tarballIndex.set(`${m[1]}@${m[2]}`, path.join(dir, entry));
    }
  }

  const cachedMap = new Map();
  for (const [name, set] of cachedVersions.entries()) {
    cachedMap.set(name, [...set].sort(compareSemver));
  }

  return { srcDirs, cacheDirs, cachedMap, srcIndex, tarballIndex };
}

function resolveCrateSourceDir(name, version, registry, workRoot, offline, lockPkgs) {
  const exactKey = version ? `${name}@${version}` : null;
  if (exactKey && registry.srcIndex.has(exactKey)) {
    return { srcDir: registry.srcIndex.get(exactKey), version };
  }

  // Try unpacking cached `.crate` tarball offline.
  const unpackTarball = (ver) => {
    const tpath = registry.tarballIndex.get(`${name}@${ver}`);
    if (!tpath) return null;
    const unpackRoot = path.join(workRoot, "unpacked");
    const targetDir = path.join(unpackRoot, `${name}-${ver}`);
    if (fs.existsSync(path.join(targetDir, "Cargo.toml"))) {
      return { srcDir: targetDir, version: ver };
    }
    fs.mkdirSync(unpackRoot, { recursive: true });
    const res = spawnSync("tar", ["-xzf", tpath, "-C", unpackRoot], { encoding: "utf8" });
    if (res.status === 0 && fs.existsSync(path.join(targetDir, "Cargo.toml"))) {
      return { srcDir: targetDir, version: ver };
    }
    return null;
  };

  if (version) {
    const unpacked = unpackTarball(version);
    if (unpacked) return unpacked;
  }

  // Fall back to highest cached version of this crate when offline or unversioned.
  const cachedVers = registry.cachedMap.get(name) ?? [];
  if (cachedVers.length > 0 && (!version || offline)) {
    const best = cachedVers[cachedVers.length - 1];
    if (registry.srcIndex.has(`${name}@${best}`)) {
      return { srcDir: registry.srcIndex.get(`${name}@${best}`), version: best };
    }
    const unpacked = unpackTarball(best);
    if (unpacked) return unpacked;
  }

  if (offline) {
    return null;
  }

  // Online mode: fetch via oracle/crates/Cargo.toml if pinned, else ephemeral fetch crate.
  const lockVers = lockPkgs.get(name) ?? [];
  if (version && lockVers.includes(version)) {
    spawnSync("cargo", ["fetch", "--locked", "--manifest-path", CRATES_MANIFEST_PATH], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      stdio: "inherit",
    });
  } else {
    const fetchDir = path.join(workRoot, "fetch", `${name}-${version ?? "latest"}`);
    fs.rmSync(fetchDir, { recursive: true, force: true });
    fs.mkdirSync(path.join(fetchDir, "src"), { recursive: true });
    const req = version ? `=${version}` : "*";
    fs.writeFileSync(
      path.join(fetchDir, "Cargo.toml"),
      `[workspace]\n[package]\nname = "crater-fetch-tmp"\nversion = "0.0.0"\nedition = "2021"\n[dependencies]\n"${name}" = "${req}"\n`,
    );
    fs.writeFileSync(path.join(fetchDir, "src", "lib.rs"), "");
    spawnSync("cargo", ["fetch", "--manifest-path", path.join(fetchDir, "Cargo.toml")], {
      cwd: REPO_ROOT,
      encoding: "utf8",
    });
  }

  // Re-scan registry after fetch.
  const refreshed = scanRegistryDirs();
  const ver = version ?? (refreshed.cachedMap.get(name) ?? []).slice(-1)[0];
  if (ver && refreshed.srcIndex.has(`${name}@${ver}`)) {
    return { srcDir: refreshed.srcIndex.get(`${name}@${ver}`), version: ver };
  }
  if (ver && refreshed.tarballIndex.has(`${name}@${ver}`)) {
    const tpath = refreshed.tarballIndex.get(`${name}@${ver}`);
    const unpackRoot = path.join(workRoot, "unpacked");
    const targetDir = path.join(unpackRoot, `${name}-${ver}`);
    fs.mkdirSync(unpackRoot, { recursive: true });
    const res = spawnSync("tar", ["-xzf", tpath, "-C", unpackRoot], { encoding: "utf8" });
    if (res.status === 0 && fs.existsSync(path.join(targetDir, "Cargo.toml"))) {
      return { srcDir: targetDir, version: ver };
    }
  }
  return null;
}

function parseCargoSections(rawToml) {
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
  return sections;
}

function allRequiredDepsInLock(rawToml, lockPkgs) {
  const sections = parseCargoSections(rawToml);
  for (const sec of sections) {
    if (!sec.header) continue;
    const m = sec.header.match(
      /^\[(?:target\.[^\]]+\.)?(dependencies|build-dependencies)\.([^\]]+)\]$/,
    );
    if (!m) continue;
    const body = sec.lines.join("\n");
    const isOpt = /^\s*optional\s*=\s*true\b/m.test(body);
    if (isOpt) continue;
    // Skip host/platform-only target deps that do not apply to wasm32/mires32.
    if (
      sec.header.startsWith("[target.") &&
      /(windows|unix|macos|linux|ios|android|freebsd|x86_64|aarch64|target_env|target_os\s*=\s*"(?!unknown))/.test(
        sec.header,
      )
    ) {
      continue;
    }
    const depKey = m[2].replace(/^"|"$/g, "");
    const pkgMatch = body.match(/^\s*package\s*=\s*"([^"]+)"/m);
    const verMatch = body.match(/^\s*version\s*=\s*"([^"]+)"/m);
    const realPkg = pkgMatch ? pkgMatch[1] : depKey;
    if (!semverCompat(verMatch?.[1], lockPkgs.get(realPkg))) {
      return false;
    }
  }
  return true;
}

function rewriteCargoToml(rawToml, availPkgs, crateCfg, offline) {
  const keepTests = crateCfg.tests ?? [];
  const dropDevSet = new Set([
    ...DEFAULT_DROPPED_DEV_DEPS,
    ...(crateCfg.dropDevDeps ?? []),
  ]);
  const dropOptSet = new Set(crateCfg.dropOptDeps ?? []);
  const clearFeatures = crateCfg.clearFeatures ?? [];
  const droppedDevDeps = new Set();

  const sections = parseCargoSections(rawToml);
  const removedOptDeps = new Set();
  const keptNormalDeps = new Set();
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
      const compat = semverCompat(verMatch?.[1], availPkgs.get(realPkg));

      if (
        kind === "dev-dependencies" &&
        (dropDevSet.has(realPkg) || dropDevSet.has(depKey) || (offline && !compat))
      ) {
        droppedDevDeps.add(depKey);
        droppedDevDeps.add(depKey.replace(/-/g, "_"));
        droppedDevDeps.add(realPkg.replace(/-/g, "_"));
        continue;
      }
      if (
        kind === "dependencies" &&
        isOpt &&
        (dropOptSet.has(realPkg) || dropOptSet.has(depKey) || (offline && !compat))
      ) {
        removedOptDeps.add(depKey);
        continue;
      }
      if (kind === "dependencies" && !isOpt && offline && !compat && h.startsWith("[target.")) {
        continue;
      }
      if (kind === "build-dependencies" && offline && !compat) {
        continue;
      }
      if (kind === "dependencies") {
        keptNormalDeps.add(depKey);
        keptNormalDeps.add(realPkg);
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
      const featureDepsToStrip = new Set([
        ...removedOptDeps,
        ...[...droppedDevDeps].filter((d) => !keptNormalDeps.has(d)),
      ]);
      for (const dep of featureDepsToStrip) {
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
  return { toml: out, droppedDevDeps: [...droppedDevDeps] };
}

function discoverPureRustIntegrationTests(srcDir, rawToml, droppedDevDeps, enabledFeatures) {
  const testsDir = path.join(srcDir, "tests");
  if (!fs.existsSync(testsDir) || !fs.statSync(testsDir).isDirectory()) return [];
  // Collect integration tests that declare `required-features` not enabled by us.
  const gatedTests = new Set();
  const enabledSet = new Set(enabledFeatures ?? []);
  for (const sec of parseCargoSections(rawToml)) {
    if (sec.header !== "[[test]]") continue;
    const body = sec.lines.join("\n");
    const tname = body.match(/^\s*name\s*=\s*"([^"]+)"/m)?.[1];
    const reqMatch = body.match(/^\s*required-features\s*=\s*\[([^\]]*)\]/m);
    if (tname && reqMatch) {
      const reqs = [...reqMatch[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
      if (reqs.some((f) => !enabledSet.has(f))) {
        gatedTests.add(tname);
      }
    }
  }
  const droppedRe =
    droppedDevDeps.length > 0
      ? new RegExp(`\\b(?:${droppedDevDeps.map(escapeRegExp).join("|")})\\b`)
      : null;
  const discovered = [];
  for (const entry of fs.readdirSync(testsDir).sort()) {
    if (!entry.endsWith(".rs")) continue;
    const stem = entry.slice(0, -3);
    if (gatedTests.has(stem)) continue;
    if (/(?:fuzz|bench|compile_fail|trybuild|ui|macro_fail)/i.test(stem)) continue;
    const full = path.join(testsDir, entry);
    if (!fs.statSync(full).isFile()) continue;
    const src = fs.readFileSync(full, "utf8");
    if (
      /wasm_bindgen_test|proptest!|quickcheck!|trybuild::|std::process::Command|std::fs::/.test(src)
    ) {
      continue;
    }
    if (droppedRe && droppedRe.test(src)) continue;
    discovered.push(stem);
  }
  return discovered.slice(0, 6);
}

function materializeCrateHarness(workRoot, srcDir, lockPkgs, availPkgs, crateCfg, offline) {
  const pkgDir = path.join(workRoot, "pkgs", `${crateCfg.name}-${crateCfg.version}`);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(pkgDir, { recursive: true });

  for (const entry of fs.readdirSync(srcDir)) {
    if (["Cargo.toml", "Cargo.lock", "target", "benches", "examples"].includes(entry)) {
      continue;
    }
    fs.symlinkSync(path.join(srcDir, entry), path.join(pkgDir, entry));
  }

  const rawToml = fs.readFileSync(path.join(srcDir, "Cargo.toml"), "utf8");
  const canUseLock =
    (lockPkgs.get(crateCfg.name) ?? []).includes(crateCfg.version) &&
    allRequiredDepsInLock(rawToml, lockPkgs);
  const depPool = canUseLock ? lockPkgs : availPkgs;
  const effectiveCfg = { ...crateCfg };
  const firstPass = rewriteCargoToml(
    rawToml,
    depPool,
    effectiveCfg,
    offline || canUseLock,
  );
  let toml = firstPass.toml;
  let droppedDevDeps = firstPass.droppedDevDeps;
  if (effectiveCfg.tests === undefined) {
    const autoTests = discoverPureRustIntegrationTests(
      srcDir,
      rawToml,
      droppedDevDeps,
      effectiveCfg.features,
    );
    if (autoTests.length > 0) {
      effectiveCfg.tests = autoTests;
      const secondPass = rewriteCargoToml(
        rawToml,
        depPool,
        effectiveCfg,
        offline || canUseLock,
      );
      toml = secondPass.toml;
      droppedDevDeps = secondPass.droppedDevDeps;
    }
  }
  const manifestPath = path.join(pkgDir, "Cargo.toml");
  fs.writeFileSync(manifestPath, toml);
  if (canUseLock) {
    fs.copyFileSync(LOCK_PATH, path.join(pkgDir, "Cargo.lock"));
  }
  const hasLib =
    fs.existsSync(path.join(srcDir, "src", "lib.rs")) || /^\s*\[lib\]/m.test(rawToml);
  return {
    cfg: effectiveCfg,
    manifestPath,
    pkgDir,
    srcDir,
    droppedDevDeps,
    hasLib,
    usesPinnedLock: canUseLock,
  };
}

function normalizeBinKey(name) {
  return name.replace(/-/g, "_");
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
  let ignoreReason = "";
  if (rhs === "ok" || (validName && rhs.endsWith("ok"))) outcome = "ok";
  else if (rhs === "FAILED" || (validName && rhs.endsWith("FAILED"))) outcome = "FAILED";
  else if (
    rhs === "ignored" ||
    rhs.startsWith("ignored,") ||
    (validName && rhs.endsWith("ignored"))
  ) {
    outcome = "ignored";
    if (rhs.startsWith("ignored,")) {
      ignoreReason = rhs.slice("ignored,".length).trim();
    }
  }
  if (!outcome) return null;
  return { name, outcome, isShouldPanic, ignoreReason };
}

function parseMiresMultiBinaryOutput(stdout) {
  const outcomes = new Map(); // `${kind}:${binKey}::${name}` -> outcome
  const binaries = [];
  let currentBin = "unittests:default";

  for (const rawLine of stdout.split("\n")) {
    const trimmed = stripAnsi(rawLine).replace(/\r$/, "").trim();
    const runMatch = trimmed.match(/^Running (unittests|tests|bin) ([^\s(]+)/);
    if (runMatch) {
      const kind = runMatch[1] === "tests" ? "tests" : "unittests";
      currentBin = `${kind}:${normalizeBinKey(runMatch[2])}`;
      continue;
    }
    const resMatch = trimmed.match(
      /^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out/,
    );
    if (resMatch) {
      binaries.push({
        name: currentBin,
        status: resMatch[1],
        passed: Number(resMatch[2]),
        failed: Number(resMatch[3]),
        ignored: Number(resMatch[4]),
        filteredOut: Number(resMatch[5]),
      });
      continue;
    }
    const parsed = parseSingleTestLine(trimmed);
    if (parsed) {
      outcomes.set(`${currentBin}::${parsed.name}`, parsed.outcome);
    }
  }
  return { outcomes, binaries };
}

function parseRefSingleBinaryOutput(stdout) {
  const outcomes = new Map();
  const shouldPanicIgnored = new Set();
  let state = "running";
  let pendingTrappedTest = null;

  for (const rawLine of stdout.split("\n")) {
    const trimmed = stripAnsi(rawLine).replace(/\r$/, "").trim();
    if (/^running \d+ tests?$/.test(trimmed)) {
      state = "running";
      continue;
    }
    if (trimmed.startsWith("test result: ")) {
      state = "summary";
      continue;
    }
    if (trimmed === "successes:" || trimmed === "failures:") {
      state = state === "running" ? "outputs" : "summary";
      continue;
    }
    if (state === "running") {
      const parsed = parseSingleTestLine(trimmed);
      if (parsed) {
        outcomes.set(parsed.name, parsed.outcome);
        if (
          parsed.outcome === "ignored" &&
          (parsed.isShouldPanic || /unwind|panic\s*=\s*"?abort"?/i.test(parsed.ignoreReason))
        ) {
          shouldPanicIgnored.add(parsed.name);
        }
      } else {
        const trapped = trimmed.match(/^test\s+([^\s]+)(?:\s+-\s+should panic)?\s+\.\.\.\s*/);
        if (trapped) {
          pendingTrappedTest = trapped[1];
        }
      }
    }
  }
  return { outcomes, shouldPanicIgnored, pendingTrappedTest };
}

function extractRustFnBody(src, fnName) {
  const re = new RegExp(`\\bfn\\s+${escapeRegExp(fnName)}\\b[^{]*\\{`);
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

function collectRsFilesBounded(rootDir, maxFiles = 120, maxDepth = 4) {
  const out = [];
  if (!rootDir || !fs.existsSync(rootDir)) return out;
  const stack = [{ dir: rootDir, depth: 0 }];
  while (stack.length > 0 && out.length < maxFiles) {
    const { dir, depth } = stack.pop();
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (out.length >= maxFiles) break;
      const full = path.join(dir, ent.name);
      if (ent.name.endsWith(".rs")) {
        out.push(full);
      } else if (
        depth < maxDepth &&
        (ent.isDirectory() || ent.isSymbolicLink()) &&
        ent.name !== "target" &&
        ent.name !== ".git"
      ) {
        try {
          if (fs.statSync(full).isDirectory()) {
            stack.push({ dir: full, depth: depth + 1 });
          }
        } catch {}
      }
    }
  }
  return out;
}

function candidateSourceFilesForTest(srcPaths, testName, pkgDir) {
  const candidates = [];
  const parts = testName.split("::");
  const mods = parts.slice(0, -1);
  for (const srcPath of srcPaths) {
    if (!srcPath) continue;
    const dir = path.dirname(srcPath);
    for (let len = mods.length; len >= 1; len--) {
      const prefix = mods.slice(0, len);
      candidates.push(path.join(dir, ...prefix.slice(0, -1), `${prefix[prefix.length - 1]}.rs`));
      candidates.push(path.join(dir, ...prefix, "mod.rs"));
      candidates.push(path.join(dir, ...prefix, "tests.rs"));
    }
    candidates.push(srcPath);
  }
  const unique = [...new Set(candidates)];
  if (pkgDir) {
    for (const sub of ["src", "tests"]) {
      for (const f of collectRsFilesBounded(path.join(pkgDir, sub))) {
        if (!unique.includes(f)) unique.push(f);
      }
    }
  }
  return unique;
}

function testGatedOnUnwind(srcPaths, testName, pkgDir) {
  const parts = testName.split("::");
  const leaf = parts[parts.length - 1];
  const mods = parts.slice(0, -1);
  const itemRes = [
    new RegExp(
      `^\\s*(?:pub(?:\\([^)]*\\))?\\s+)?(?:unsafe\\s+)?(?:async\\s+)?fn\\s+${escapeRegExp(leaf)}\\b`,
    ),
    ...mods.map(
      (m) => new RegExp(`^\\s*(?:pub(?:\\([^)]*\\))?\\s+)?mod\\s+${escapeRegExp(m)}\\b`),
    ),
  ];
  for (const file of candidateSourceFilesForTest(srcPaths, testName, pkgDir)) {
    if (!fs.existsSync(file)) continue;
    let lines;
    try {
      lines = fs.readFileSync(file, "utf8").split("\n");
    } catch {
      continue;
    }
    for (let i = 0; i < lines.length; i++) {
      if (!itemRes.some((re) => re.test(lines[i]))) continue;
      const attrs = [];
      for (let j = i - 1; j >= Math.max(0, i - 12); j--) {
        const t = lines[j].trim();
        if (t.startsWith("#[") || t.startsWith("///") || t === "") {
          attrs.push(t);
        } else {
          break;
        }
      }
      const attrText = attrs.join("\n");
      if (/not\(panic\s*=\s*"abort"\)|panic\s*=\s*"unwind"|cfg_attr\([^)]*panic\s*=\s*"abort"[^)]*ignore/.test(attrText)) {
        return true;
      }
    }
  }
  return false;
}

function testUsesUnwind(srcPaths, testName, pkgDir) {
  const leaf = testName.includes("::")
    ? testName.slice(testName.lastIndexOf("::") + 2)
    : testName;
  for (const file of candidateSourceFilesForTest(srcPaths, testName, pkgDir)) {
    if (!fs.existsSync(file)) continue;
    let src;
    try {
      src = fs.readFileSync(file, "utf8");
    } catch {
      continue;
    }
    const body = extractRustFnBody(src, leaf);
    if (body) {
      if (/\b(?:catch_unwind|resume_unwind)\b/.test(body)) return true;
      for (const callMatch of body.matchAll(/\b([a-z_][a-z0-9_]*)\s*\(/g)) {
        const callee = callMatch[1];
        if (callee === leaf) continue;
        const calleeBody = extractRustFnBody(src, callee);
        if (calleeBody && /\b(?:catch_unwind|resume_unwind)\b/.test(calleeBody)) {
          return true;
        }
      }
    }
  }
  return false;
}

function classifyJsUnsupportedMessage(text) {
  if (/spawning threads is not supported on JavaScript targets/.test(text)) return "threads";
  if (/(?:filesystem operations are|current_dir is) not supported on JavaScript targets/.test(text)) {
    return "fs";
  }
  if (/process spawning is not supported on JavaScript targets/.test(text)) return "process";
  if (/networking sockets are not supported on JavaScript targets/.test(text)) return "net";
  if (/(?:set_current_dir|current_exe) is not supported on JavaScript targets/.test(text)) {
    return "env";
  }
  if (/not supported on JavaScript targets/.test(text)) return "host_os";
  return null;
}

function extractJsUnsupportedFailures(miresStdout) {
  const failedKeys = [];
  const jsUnsupportedByKey = new Map();
  let currentBin = "unittests:default";
  let inFailureBlocks = false;
  let activeTest = null;
  let activeLines = [];

  const flushActive = () => {
    if (!activeTest) return;
    const cap = classifyJsUnsupportedMessage(activeLines.join("\n"));
    if (cap) {
      jsUnsupportedByKey.set(`${currentBin}::${activeTest}`, cap);
    }
    activeTest = null;
    activeLines = [];
  };

  for (const rawLine of (miresStdout ?? "").split("\n")) {
    const trimmed = stripAnsi(rawLine).replace(/\r$/, "").trim();
    const runMatch = trimmed.match(/^Running (unittests|tests|bin) ([^\s(]+)/);
    if (runMatch) {
      flushActive();
      const kind = runMatch[1] === "tests" ? "tests" : "unittests";
      currentBin = `${kind}:${normalizeBinKey(runMatch[2])}`;
      inFailureBlocks = false;
      continue;
    }
    if (trimmed === "failures:") {
      flushActive();
      inFailureBlocks = !inFailureBlocks;
      continue;
    }
    if (trimmed.startsWith("test result: ")) {
      flushActive();
      inFailureBlocks = false;
      continue;
    }
    if (inFailureBlocks) {
      const hdr = trimmed.match(/^---- (.+) stdout ----$/);
      if (hdr) {
        flushActive();
        activeTest = hdr[1].trim();
        activeLines = [];
      } else if (activeTest) {
        activeLines.push(trimmed);
      }
      continue;
    }
    const parsed = parseSingleTestLine(trimmed);
    if (parsed && parsed.outcome === "FAILED") {
      failedKeys.push(`${currentBin}::${parsed.name}`);
    }
  }
  flushActive();

  const allFailedAreJsUnsupported =
    failedKeys.length > 0 && failedKeys.every((k) => jsUnsupportedByKey.has(k));
  const primaryCap = allFailedAreJsUnsupported ? jsUnsupportedByKey.get(failedKeys[0]) : null;
  return {
    allFailedAreJsUnsupported,
    failedKeys,
    jsUnsupportedByKey,
    primaryCap,
  };
}

function summarizeRefBuildError(output) {
  const clean = stripAnsi(output ?? "");
  const lines = clean
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  const errLine =
    lines.find((l) => /^error(?:\[E\d+\])?:/.test(l)) ??
    lines.find((l) =>
      /failed to run custom build command|could not compile|linker .* not found|the wasm/i.test(l),
    ) ??
    lines[0] ??
    "reference target build failed";
  return errLine.slice(0, 180);
}

function parseCargoMiresOutput(rawOutput) {
  const output = stripAnsi(rawOutput);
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
    /Differential check (PASSED|FAILED)(?: \(\+ stdout parity\))?: (\d+)\/(\d+) tests matched (?:native rustc|wasm32-wasip1|native) \((\d+) passed, (\d+) failed, (\d+) ignored\)/,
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

function normalizeDiagnosticText(msg) {
  return msg
    .replace(/\s+/g, " ")
    .replace(/`[^`]*\$h[0-9a-f]+[^`]*`/g, "`<item>`")
    .replace(/\b[0-9a-f]{32}\b/g, "<type>")
    .replace(/\b0x[0-9a-fA-F]+\b/g, "<hex>")
    .replace(/\b-?\d+-byte\b/g, "<N>-byte")
    .replace(/\b-?\d+\s+bytes?\b/g, "<N> bytes")
    .replace(/\boffset\s+-?\d+\b/g, "offset <N>")
    .replace(/\bmultiple of\s+\d+\b/g, "multiple of <N>")
    .replace(/\bindex\s+\d+\b/g, "index <N>")
    .replace(/\bsize\s+\d+\b/g, "size <N>")
    .replace(/\balignment\s+\d+\b/g, "alignment <N>")
    .replace(/\b\[E;\s*\d+\]/g, "[E; <N>]")
    .trim()
    .slice(0, 110);
}

function normalizeZombieReason(msg) {
  let s = msg.trim();
  if (s.startsWith("JIR encoding declined:")) {
    const reason = s
      .slice("JIR encoding declined:".length)
      .replace(/\s*\(type `[^`]+`\)\s*$/, "")
      .trim();
    return `encode:${normalizeDiagnosticText(reason).slice(0, 76)}`;
  }
  const castMatch = s.match(
    /^mires cannot cast a pointer to `[^`]+` into a pointer to `[^`]+`(?::\s*(.+))?$/,
  );
  if (castMatch) {
    const why = castMatch[1] ? `: ${normalizeDiagnosticText(castMatch[1]).slice(0, 48)}` : "";
    return `zombie:mires cannot cast pointer${why}`;
  }
  const codeMatch = s.match(/\b((?:encode|merge|lower)\.[a-z0-9_.-]+(?:@[^\s\]]+)?)\b/);
  if (codeMatch) {
    return codeMatch[1];
  }
  return `zombie:${normalizeDiagnosticText(s).slice(0, 76)}`;
}

function extractDeclineIds(cleanText) {
  const ids = new Set();

  // 1. Bracketed stable site IDs emitted by LowerDecline (`[lower.<class>@<file>:<line>]`)
  //    or other decline codes (`[encode.*]`, `[merge.*]`, etc.).
  for (const m of cleanText.matchAll(
    /\[((?:lower|encode|merge|boundary|version|proof)\.[a-z0-9_.-]+(?:@[^\s\]]+)?)\]/g,
  )) {
    ids.add(m[1]);
  }

  // 2. Unlocated JIR lowering decline fallback (`failed (Some(Lower(Other { op: X, detail: "..." })))`).
  for (const m of cleanText.matchAll(
    /JIR lowering of `[^`]+` failed \(Some\((Lower|Encode|Merge|Boundary|Version|Proof)\(([^)\n]+)\)\)\)/g,
  )) {
    const family = m[1].toLowerCase();
    const body = m[2];
    if (/\[(?:lower|encode|merge|boundary|version|proof)\./.test(body)) continue;
    const opMatch = body.match(/\bop:\s*([A-Za-z0-9_]+)/);
    const detailMatch = body.match(/\bdetail:\s*"([^"]+)"/);
    if (family === "lower" && opMatch) {
      const opSlug = opMatch[1].toLowerCase();
      const detailSlug = detailMatch
        ? `:${normalizeDiagnosticText(detailMatch[1]).slice(0, 60)}`
        : "";
      ids.add(`lower.jir-${opSlug}${detailSlug}`);
    } else {
      const variant = body.match(/^([A-Za-z0-9_]+)/)?.[1] ?? "unknown";
      ids.add(`${family}.${variant.toLowerCase()}`);
    }
  }

  // 3. Backend/linker zombie diagnostics:
  //    `error: <path>:<line>:<col>[: <line>:<col>]: <message>` paired with `= note: in \`...\``.
  const lines = cleanText.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    const zMatch = line.match(
      /^error:\s+([^:\s][^:]*:\d+:\d+(?::\s*\d+:\d+)?):\s+(.+)$/,
    );
    const nextLine = lines[i + 1]?.trim() ?? "";
    if (zMatch && /^(?:=\s*)?note:\s+in `/.test(nextLine)) {
      ids.add(normalizeZombieReason(zMatch[2]));
    }
  }

  return [...ids];
}

function isCompilerOrLinkerPanic(cleanText) {
  if (/internal compiler error/i.test(cleanText)) return { kind: "rustc_ice", detail: "internal compiler error" };
  if (
    /\b(WitnessFailure|WitnessedPass dropped|witness (?:check )?failed|witness mismatch|optimization witness failed)\b/i.test(
      cleanText,
    )
  ) {
    const m = cleanText.match(
      /(WitnessFailure[^\n]*|WitnessedPass dropped[^\n]*|[^\n]*witness[^\n]*failed[^\n]*)/i,
    );
    return { kind: "witness_failure", detail: (m?.[1] ?? "witness failure").trim().slice(0, 140) };
  }

  const panicRe = /thread '([^']+)' (?:\(\d+\) )?panicked at ([^:\n]+:\d+:\d+):?\s*([^\n]*)/g;
  for (const m of cleanText.matchAll(panicRe)) {
    const loc = m[2].replace(/\\/g, "/");
    const msg = (m[3] || "").trim();
    const isMiresInternal =
      /(?:^|\/)(?:mires-link|backend|mires-jir-ssa|mires-jsast|mires-object|mires-runtime|structurizer|cargo-mires|rustc_codegen_mires)\//.test(
        loc,
      ) ||
      /compiler\/rustc_/.test(loc) ||
      /mires-link|rustc_codegen_mires/.test(m[1]);
    if (isMiresInternal) {
      const shortLoc = loc.replace(/^.*\/(mires-link|backend|mires-jir-ssa|mires-jsast|mires-object|mires-runtime|structurizer|cargo-mires)\/src\//, "$1/");
      return {
        kind: `panic:${shortLoc}`,
        detail: `panicked at ${shortLoc}${msg ? `: ${msg}` : ""}`.slice(0, 140),
      };
    }
  }

  // Stack overflow or crash signal during compilation/linking (not test execution).
  if (
    /fatal runtime error: stack overflow/.test(cleanText) &&
    !/^\s*Running (?:unittests|tests|bin) /m.test(cleanText)
  ) {
    return { kind: "stack_overflow", detail: "fatal runtime error: stack overflow during compile/link" };
  }
  if (/\b(?:SIGSEGV|SIGABRT|SIGBUS)\b/.test(cleanText) && /mires-link|rustc/.test(cleanText)) {
    return { kind: "signal_crash", detail: "compiler/linker terminated by signal" };
  }

  return null;
}

function extractStdlibGap(cleanText) {
  // E0432: unresolved import `std::...`
  const e0432 = cleanText.match(
    /error\[E0432\]:\s+unresolved imports?\s+`([^`]+)`/,
  );
  if (e0432 && /^(?:std|core|alloc)::|^(?:fs|net|os|process|thread|env|time|sync|io)\b/.test(e0432[1])) {
    const sym = e0432[1].split(",")[0].trim();
    return { symbol: sym, detail: e0432[0].trim() };
  }

  // E0433: failed to resolve: could not find `X` in `std` / `os` / etc.
  const e0433 = cleanText.match(
    /error\[E0433\]:\s+failed to resolve:\s+could not find `([^`]+)` in `([^`]+)`/,
  );
  if (e0433 && /^(?:std|core|alloc)\b/.test(e0433[2])) {
    return { symbol: `${e0433[2]}::${e0433[1]}`, detail: e0433[0].trim() };
  }

  // E0599: no method/function named `X` found for `std::...`
  const e0599 = cleanText.match(
    /error\[E0599\]:\s+no (?:method|function or associated item) named `([^`]+)` found for (?:struct|enum|trait|type|reference)?\s*`([^`]+)`/,
  );
  if (e0599 && /(?:std|core|alloc)::|OsStr|Path|File|Instant|SystemTime|Mutex|RwLock|Condvar|Thread|Command|Tcp|Udp/.test(e0599[2])) {
    const tyShort = e0599[2].replace(/<[^>]*>/g, "").trim();
    return { symbol: `${tyShort}::${e0599[1]}`, detail: e0599[0].trim() };
  }

  // E0277: missing std trait impl
  const e0277 = cleanText.match(
    /error\[E0277\]:\s+the trait bound `([^`]+)` is not satisfied/,
  );
  if (e0277 && /(?:std|core|alloc)::/.test(e0277[1])) {
    return { symbol: `E0277:${normalizeDiagnosticText(e0277[1]).slice(0, 72)}`, detail: e0277[0].trim() };
  }

  // E0412 / E0425 naming a std::* item
  const e04xx = cleanText.match(
    /error\[E04(?:12|25)\]:\s+cannot find (?:type|value|function|macro) `([^`]+)` in (?:module )?`([^`]+)`/,
  );
  if (e04xx && /^(?:std|core|alloc)\b/.test(e04xx[2])) {
    return { symbol: `${e04xx[2]}::${e04xx[1]}`, detail: e04xx[0].trim() };
  }

  return null;
}

function extractRuntimeRefusal(cleanText) {
  // Look for fail-closed `Error: mires: <msg>` emitted by the JS runtime shim
  // (never `cargo-mires:` CLI status messages or compile-time `error: mires:`).
  for (const m of cleanText.matchAll(/(?:^|[\s(])(?:Error:\s+)?(mires:\s+[^\n]+)/gm)) {
    const full = m[1].trim();
    const matchPos = m.index + m[0].indexOf(m[1]);
    const lineStart = cleanText.lastIndexOf("\n", matchPos) + 1;
    const prefix = cleanText.slice(lineStart, matchPos).trim();
    if (/^error(?:\[[^\]]+\])?:?$/i.test(prefix)) continue;
    if (/(?:cargo-|rustc_codegen_)mires:$/i.test(prefix + "mires:")) continue;
    // Ignore compiler-link / CLI status lines.
    if (
      /^mires: (?:JIR lowering|the link step|detected wasm-bindgen|cannot encode|cannot write|cannot find|building sysroot|sysroot|reusing|linked|emitted)/i.test(
        full,
      )
    ) {
      continue;
    }
    // Distinguish genuine unreachable traps (potential codegen bug) from explicit fail-closed runtime guards.
    if (/^mires: entered unreachable code/.test(full)) {
      continue;
    }
    const msg = normalizeDiagnosticText(full.replace(/^mires:\s+/, ""));
    return { key: msg, detail: full.slice(0, 160) };
  }
  return null;
}

function classifyOutcome({
  exitCode,
  timedOut,
  stdout,
  stderr,
  parsed,
  mode,
  refTarget = "native",
  wasiAbortSkipped = 0,
  refBuildFailed = null,
  jsUnsupportedEnvBlock = null,
}) {
  const clean = stripAnsi(`${stdout}\n${stderr}`);
  const declineIds = extractDeclineIds(clean);

  if (timedOut) {
    return {
      bucket: "timeout",
      bucketKey: "timeout",
      declineIds,
      detail: "exceeded per-crate timeout",
    };
  }

  // 1. Compiler/linker ICE or optimizer witness failure (CRITICAL).
  const ice = isCompilerOrLinkerPanic(clean);
  if (ice) {
    return {
      bucket: "ice",
      bucketKey: `ice:${ice.kind}`,
      declineIds,
      detail: ice.detail,
    };
  }

  // 2. Clean pass (differential test match or 0-test library build fallback).
  if (mode === "diff_test" && exitCode === 0 && parsed.diffMatched && parsed.failed === 0) {
    const refLabel = refTarget && refTarget !== "none" ? refTarget : "native";
    const unwindNote = wasiAbortSkipped > 0 ? `, ${wasiAbortSkipped} unwind-only` : "";
    return {
      bucket: "pass",
      bucketKey: "pass",
      declineIds,
      detail: `${parsed.passed} passed, ${parsed.ignored} ignored (100% ${refLabel} parity${unwindNote})`,
    };
  }
  if (mode !== "diff_test" && exitCode === 0) {
    return {
      bucket: "pass",
      bucketKey: "pass",
      declineIds,
      detail: `compiled cleanly (${mode})`,
    };
  }

  // 2b. Reference-target build failure (Mires compiled & ran, only reference target could not build).
  if (refBuildFailed) {
    return {
      bucket: "env_blocked",
      bucketKey: `env_blocked:ref_build_failed:${refBuildFailed.refTarget}`,
      declineIds,
      detail: `${refBuildFailed.refTarget} reference build failed: ${refBuildFailed.reason}`.slice(0, 180),
    };
  }

  // 3. Explicit wasm-bindgen / host-only / offline env blocks detected during compile or link.
  if (/mires: detected wasm-bindgen symbol/i.test(clean) || /wasm-bindgen-test|wasm_bindgen_test/.test(clean)) {
    return {
      bucket: "env_blocked",
      bucketKey: "env_blocked:wasm-bindgen",
      declineIds,
      detail: "depends on wasm-bindgen / wasm-bindgen-test external JS imports",
    };
  }

  // 4. Lowering / encoding / linking compile-time refusals (with stable site IDs!).
  if (declineIds.length > 0) {
    const primary = declineIds[0];
    const lineMatch =
      clean.match(/error:\s+mires:\s+JIR lowering[^\n]+/) ??
      clean.match(/error:\s+[^\n]*\[(?:lower|encode|merge|boundary|version|proof)\.[^\n]+/) ??
      clean.match(/error:\s+[^:\n]+:\d+:\d+:\s+[^\n]+/);
    return {
      bucket: "compile_refusal",
      bucketKey: `compile_refusal:${primary}`,
      declineIds,
      detail: (lineMatch?.[0] ?? primary).trim().slice(0, 180),
    };
  }

  // Other explicit compile-time `error: mires: ...` refusals (line-anchored so
  // `runtime error: mires: ...` from Node execution stays in `runtime_refusal`).
  const miresErr = clean.match(/^error:\s+(mires:\s+(?!the link step reported errors)[^\n]+)/m);
  if (miresErr) {
    const rawMsg = miresErr[1].replace(/^mires:\s+/, "").trim();
    const norm = normalizeDiagnosticText(rawMsg);
    return {
      bucket: "compile_refusal",
      bucketKey: `compile_refusal:mires:${norm.slice(0, 72)}`,
      declineIds: [`mires:${norm.slice(0, 72)}`],
      detail: miresErr[1].trim().slice(0, 180),
    };
  }

  // 5. Missing stdlib APIs (`E0432`/`E0433`/`E0599`/`E0277`).
  const stdGap = extractStdlibGap(clean);
  if (stdGap) {
    return {
      bucket: "stdlib_gap",
      bucketKey: `stdlib_gap:${stdGap.symbol}`,
      declineIds,
      detail: stdGap.detail.slice(0, 180),
    };
  }

  // 6. Runtime fail-closed `mires:` abort vs V8 resource limits vs silent diff_mismatch.
  if (/JavaScript heap out of memory|FATAL ERROR:.*heap limit/i.test(clean)) {
    return {
      bucket: "env_blocked",
      bucketKey: "env_blocked:v8_heap_oom",
      declineIds,
      detail: "Node V8 heap limit reached during test execution",
    };
  }
  if (/(?:RangeError|runtime error):\s+Maximum call stack size exceeded/.test(clean)) {
    return {
      bucket: "env_blocked",
      bucketKey: "env_blocked:js_stack_limit",
      declineIds,
      detail: "JS call stack depth limit exceeded",
    };
  }

  const rtRefusal = extractRuntimeRefusal(clean);
  if (rtRefusal) {
    return {
      bucket: "runtime_refusal",
      bucketKey: `runtime_refusal:${rtRefusal.key}`,
      declineIds,
      detail: rtRefusal.detail,
    };
  }

  // 6b. Explicit JS host-OS unsupported boundaries (threads/fs/process/net/env) when
  //     EVERY failing test panicked with `mires-std`'s `"not supported on JavaScript targets"`
  //     and zero passing/ignored tests diverged from the reference target.
  if (jsUnsupportedEnvBlock) {
    const refLabel = refTarget && refTarget !== "none" ? refTarget : "reference";
    return {
      bucket: "env_blocked",
      bucketKey: `env_blocked:js_unsupported:${jsUnsupportedEnvBlock.capability}`,
      declineIds,
      detail: `${jsUnsupportedEnvBlock.count} test(s) require host ${jsUnsupportedEnvBlock.capability} (not supported on JS); remaining ${parsed.passed} test(s) matched ${refLabel}`,
    };
  }

  // 7. Silent differential mismatch (compiled and ran, disagreed with reference target!).
  if (
    /Differential check(?: vs [^\s]+)? FAILED|error: differential check(?: vs [^\s]+)? FAILED|MISMATCH/.test(clean) ||
    (parsed.failed > 0 && /Running (?:unittests|tests|bin) /.test(clean))
  ) {
    const mLine =
      clean.match(/error: differential check(?: vs [^\s]+)? FAILED[^\n]*/) ??
      clean.match(/Differential check(?: vs [^\s]+)? FAILED[^\n]*/) ??
      clean.match(/MISMATCH[^\n]*/);
    const refLabel = refTarget && refTarget !== "none" ? refTarget : "native rustc";
    return {
      bucket: "diff_mismatch",
      bucketKey: "diff_mismatch",
      declineIds,
      detail: (mLine?.[0] ?? `${parsed.failed} test(s) diverged from ${refLabel}`).trim().slice(0, 180),
    };
  }

  // 8. Environment / Cargo offline / host-only build-script / target-unsupported blocks.
  if (
    /no matching package named|failed to select a version|as a --offline|Attempted to access the internet|failed to get `[^`]+` as a dependency/.test(
      clean,
    )
  ) {
    const dep = clean.match(/(?:package named|failed to get) `([^`]+)`/)?.[1] ?? "dependency";
    return {
      bucket: "env_blocked",
      bucketKey: `env_blocked:offline_dep:${dep}`,
      declineIds,
      detail: `missing offline dependency (${dep})`,
    };
  }
  if (/failed to run custom build command/.test(clean)) {
    const crate = clean.match(/failed to run custom build command for `([^`]+)`/)?.[1] ?? "build.rs";
    return {
      bucket: "env_blocked",
      bucketKey: `env_blocked:build_script:${crate.split(" ")[0]}`,
      declineIds,
      detail: `host build script failed (${crate})`,
    };
  }
  if (
    /the wasm\*-unknown-unknown targets are not supported|The wasm32(?:-unknown-unknown)? target is not supported|target is not supported|unsupported target|only supported on (?:x86|unix|linux|windows|64-bit)/i.test(
      clean,
    )
  ) {
    const m = clean.match(/error:\s+([^\n]*(?:not supported|unsupported target|only supported)[^\n]*)/i);
    return {
      bucket: "env_blocked",
      bucketKey: "env_blocked:unsupported_target",
      declineIds,
      detail: (m?.[1] ?? "crate explicitly rejects wasm32/32-bit target").trim().slice(0, 180),
    };
  }

  // 9. Remaining rustc compilation error.
  const rustcErr = clean.match(/error(?:\[(E\d{4})\])?:\s+([^\n]+)/);
  if (rustcErr) {
    const code = rustcErr[1] ?? "rustc";
    const summary = normalizeDiagnosticText(rustcErr[2]).slice(0, 68);
    return {
      bucket: "compile_error",
      bucketKey: `compile_error:${code}:${summary}`,
      declineIds,
      detail: rustcErr[0].trim().slice(0, 180),
    };
  }

  return {
    bucket: "compile_error",
    bucketKey: `compile_error:exit_${exitCode}`,
    declineIds,
    detail: `exited with code ${exitCode}`,
  };
}

function missingDroppedDevDep(rawOutput, droppedDevDeps) {
  if (!droppedDevDeps || droppedDevDeps.length === 0) return false;
  const clean = stripAnsi(rawOutput);
  for (const dep of droppedDevDeps) {
    const esc = escapeRegExp(dep);
    if (
      new RegExp(
        `(?:unresolved import|undeclared crate or module|can't find crate for|use of unresolved crate|cannot find module or crate)\\s+\`${esc}(?:::|\`)`,
      ).test(clean)
    ) {
      return true;
    }
  }
  return false;
}

function spawnWithTimeout(cmd, args, { cwd, env, timeoutMs, verbose }) {
  return new Promise((resolve) => {
    const started = Date.now();
    const child = spawn(cmd, args, { cwd, env });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    let killEscalation = null;

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill("SIGTERM");
      killEscalation = setTimeout(() => {
        try {
          child.kill("SIGKILL");
        } catch {}
      }, 5000);
    }, timeoutMs);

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
      clearTimeout(timer);
      if (killEscalation) clearTimeout(killEscalation);
      resolve({
        exitCode: code ?? (timedOut ? 124 : 1),
        timedOut,
        stdout,
        stderr,
        durationMs: Date.now() - started,
      });
    });
  });
}

async function runReferenceTarget({
  target,
  manifestPath,
  pkgDir,
  targetDir,
  profile,
  cfg,
  useLib,
  skipKeys,
  knownJsUnsupportedKeys = new Set(),
  offline,
  timeoutMs,
  verbose,
}) {
  const started = Date.now();
  const refEnv = { ...process.env, CARGO_TERM_COLOR: "never" };
  delete refEnv.CARGO_INCREMENTAL;
  delete refEnv.RUSTUP_TOOLCHAIN;
  delete refEnv.RUSTC_WRAPPER;
  delete refEnv.MIRES_WRAPPER_ACTIVE;
  delete refEnv.MIRES_WRAPPER_CONFIG;
  delete refEnv.MIRES_LINK_WRAPPER;
  if (offline) {
    refEnv.CARGO_NET_OFFLINE = "true";
  }

  const refBuildArgs = [
    "test",
    "--no-run",
    ...(target === "wasm32-wasip1" ? ["--target", "wasm32-wasip1"] : []),
    "--manifest-path",
    manifestPath,
    "--target-dir",
    `${targetDir}-ref-${target}`,
    "--color=never",
    "--message-format=json-render-diagnostics",
  ];
  if (profile === "release-size" || profile === "release-speed") {
    refBuildArgs.push("--release");
  }
  if (cfg.noDefaultFeatures) {
    refBuildArgs.push("--no-default-features");
  }
  if (cfg.features && cfg.features.length > 0) {
    refBuildArgs.push("--features", cfg.features.join(","));
  }
  if (useLib) refBuildArgs.push("--lib");
  for (const t of cfg.tests ?? []) {
    refBuildArgs.push("--test", t);
  }

  const buildRes = await spawnWithTimeout("cargo", refBuildArgs, {
    cwd: REPO_ROOT,
    env: refEnv,
    timeoutMs,
    verbose,
  });
  if (buildRes.timedOut) {
    return {
      status: "timeout",
      target,
      durationMs: Date.now() - started,
      stdout: buildRes.stdout,
      stderr: buildRes.stderr,
    };
  }
  if (buildRes.exitCode !== 0) {
    return {
      status: "build_failed",
      target,
      exitCode: buildRes.exitCode,
      durationMs: Date.now() - started,
      stdout: buildRes.stdout,
      stderr: buildRes.stderr,
      reason: summarizeRefBuildError(`${buildRes.stderr}\n${buildRes.stdout}`),
    };
  }

  const refBins = [];
  for (const line of (buildRes.stdout ?? "").split("\n")) {
    if (!line.trim().startsWith("{")) continue;
    try {
      const msg = JSON.parse(line);
      if (msg.reason === "compiler-artifact" && msg.profile?.test && msg.executable) {
        const targetName = msg.target?.name ?? path.basename(msg.executable);
        const targetKind =
          Array.isArray(msg.target?.kind) && msg.target.kind.includes("test")
            ? "tests"
            : "unittests";
        refBins.push({
          binKey: `${targetKind}:${normalizeBinKey(targetName)}`,
          executable: msg.executable,
          srcPath: msg.target?.src_path ?? null,
        });
      }
    } catch {
      // ignore non-JSON lines
    }
  }

  const refBinsByKey = new Map();
  for (const bin of refBins) {
    if (!refBinsByKey.has(bin.binKey)) refBinsByKey.set(bin.binKey, []);
    if (bin.srcPath) refBinsByKey.get(bin.binKey).push(bin.srcPath);
  }

  const runEnv = {
    ...refEnv,
    CARGO_MANIFEST_DIR: pkgDir,
    CARGO_PKG_NAME: cfg.name,
    CARGO_PKG_VERSION: cfg.version,
  };

  const refOutcomes = new Map();
  const refShouldPanicIgnored = new Set();
  const refWasiAborted = new Set();
  const runMismatches = [];
  let refAllOk = true;
  let refStdoutLog = "";
  let refStderrLog = "";

  for (const bin of refBins) {
    const skippedSoFar = [];
    let binOk = false;
    const srcPaths = refBinsByKey.get(bin.binKey) ?? (bin.srcPath ? [bin.srcPath] : []);

    for (let attempt = 0; attempt < 256; attempt++) {
      const elapsed = Date.now() - started;
      const remainingMs = Math.max(5_000, timeoutMs - elapsed);
      const runHarnessArgs = ["--test-threads=1"];
      for (const s of skipKeys) {
        runHarnessArgs.push("--skip", s);
      }
      for (const s of skippedSoFar) {
        runHarnessArgs.push("--skip", s);
      }

      const cmd = target === "wasm32-wasip1" ? process.execPath : bin.executable;
      const args =
        target === "wasm32-wasip1"
          ? [WASI_RUNNER, bin.executable, ...runHarnessArgs]
          : runHarnessArgs;
      const runRes = await spawnWithTimeout(cmd, args, {
        cwd: pkgDir,
        env: runEnv,
        timeoutMs: remainingMs,
        verbose,
      });

      refStdoutLog += `\n--- ref(${target}) ${bin.binKey} stdout ---\n${runRes.stdout}`;
      if (runRes.stderr) {
        refStderrLog += `\n--- ref(${target}) ${bin.binKey} stderr ---\n${runRes.stderr}`;
      }

      if (runRes.timedOut) {
        return {
          status: "timeout",
          target,
          durationMs: Date.now() - started,
          stdout: refStdoutLog,
          stderr: refStderrLog,
        };
      }

      const parsed = parseRefSingleBinaryOutput(runRes.stdout ?? "");
      for (const [t, o] of parsed.outcomes) refOutcomes.set(`${bin.binKey}::${t}`, o);
      for (const t of parsed.shouldPanicIgnored) refShouldPanicIgnored.add(`${bin.binKey}::${t}`);

      if (runRes.exitCode === 0) {
        binOk = true;
        break;
      }

      const isWasiTrap =
        target === "wasm32-wasip1" &&
        parsed.pendingTrappedTest &&
        /WebAssembly trap: unreachable/.test(runRes.stderr ?? "");
      if (isWasiTrap && !skippedSoFar.includes(parsed.pendingTrappedTest)) {
        const trapped = parsed.pendingTrappedTest;
        const trappedKey = `${bin.binKey}::${trapped}`;
        if (testUsesUnwind(srcPaths, trapped, pkgDir)) {
          refWasiAborted.add(trappedKey);
          skippedSoFar.push(trapped);
          continue;
        }
        if (knownJsUnsupportedKeys.has(trappedKey)) {
          skippedSoFar.push(trapped);
          continue;
        }
      }

      runMismatches.push(
        `  ${bin.binKey}: reference ${target} exited with ${runRes.exitCode}: ${(runRes.stderr ?? "").trim().slice(0, 300)}`,
      );
      break;
    }
    if (!binOk) refAllOk = false;
  }

  return {
    status: "ran",
    target,
    durationMs: Date.now() - started,
    refAllOk,
    refOutcomes,
    refShouldPanicIgnored,
    refWasiAborted,
    refBinsByKey,
    runMismatches,
    stdout: refStdoutLog,
    stderr: refStderrLog,
  };
}

function compareMiresAgainstRef(miresParsed, miresSucceeded, refResult, pkgDir, jsUnsupportedInfo) {
  const { target, refOutcomes, refShouldPanicIgnored, refWasiAborted, refBinsByKey, refAllOk } =
    refResult;
  const mismatches = [...refResult.runMismatches];
  const nonJsUnsupportedMismatches = [...refResult.runMismatches];
  const knownJsUnsupportedKeys = jsUnsupportedInfo?.allFailedAreJsUnsupported
    ? new Set(jsUnsupportedInfo.failedKeys)
    : new Set();
  const pushMismatch = (key, msg) => {
    mismatches.push(msg);
    if (!knownJsUnsupportedKeys.has(key)) {
      nonJsUnsupportedMismatches.push(msg);
    }
  };
  let passed = 0;
  let failed = 0;
  let ignored = 0;
  let wasiAbortSkipped = 0;

  for (const [key, miresOutcome] of miresParsed.outcomes) {
    if (miresOutcome === "ok") passed++;
    else if (miresOutcome === "FAILED") failed++;
    else if (miresOutcome === "ignored") ignored++;

    if (target === "wasm32-wasip1" && (refShouldPanicIgnored.has(key) || refWasiAborted.has(key))) {
      if (miresOutcome === "ok") {
        wasiAbortSkipped++;
      } else if (refShouldPanicIgnored.has(key) && miresOutcome === "ignored") {
        // Test carries both `#[ignore]` and `#[should_panic]`: both targets ignored it.
      } else {
        pushMismatch(key, `  ${key}: wasi_abort_skip vs mires=${miresOutcome}`);
      }
      continue;
    }

    const refOutcome = refOutcomes.get(key);
    if (!refOutcome) {
      const sep = key.indexOf("::");
      const binKey = sep !== -1 ? key.slice(0, sep) : "";
      const testName = sep !== -1 ? key.slice(sep + 2) : key;
      const srcPaths = refBinsByKey.get(binKey) ?? [];
      if (
        target === "wasm32-wasip1" &&
        miresOutcome === "ok" &&
        testGatedOnUnwind(srcPaths, testName, pkgDir)
      ) {
        wasiAbortSkipped++;
        continue;
      }
      pushMismatch(key, `  ${key}: ${target}=MISSING vs mires=${miresOutcome}`);
    } else if (refOutcome !== miresOutcome) {
      if (target === "wasm32-wasip1" && refOutcome === "ignored" && miresOutcome === "ok") {
        const sep = key.indexOf("::");
        const binKey = sep !== -1 ? key.slice(0, sep) : "";
        const testName = sep !== -1 ? key.slice(sep + 2) : key;
        const srcPaths = refBinsByKey.get(binKey) ?? [];
        if (testGatedOnUnwind(srcPaths, testName, pkgDir)) {
          wasiAbortSkipped++;
          continue;
        }
      }
      pushMismatch(key, `  ${key}: ${target}=${refOutcome} vs mires=${miresOutcome}`);
    }
  }

  for (const [key, refOutcome] of refOutcomes) {
    if (!miresParsed.outcomes.has(key)) {
      pushMismatch(key, `  ${key}: ${target}=${refOutcome} vs mires=MISSING`);
    }
  }

  if (miresSucceeded !== refAllOk && mismatches.length === 0) {
    const msg = `  exit status mismatch: ${target}_ok=${refAllOk} vs mires_ok=${miresSucceeded}`;
    mismatches.push(msg);
    if (knownJsUnsupportedKeys.size === 0) {
      nonJsUnsupportedMismatches.push(msg);
    }
  }

  const diffMatched = refAllOk && mismatches.length === 0;
  const diffTotal = miresParsed.outcomes.size;
  const jsUnsupportedEnvBlock =
    jsUnsupportedInfo?.allFailedAreJsUnsupported &&
    refAllOk &&
    nonJsUnsupportedMismatches.length === 0
      ? {
          capability: jsUnsupportedInfo.primaryCap,
          count: jsUnsupportedInfo.failedKeys.length,
        }
      : null;
  const summaryLine = diffMatched
    ? `Differential check PASSED: ${diffTotal}/${diffTotal} tests matched ${target} (${passed} passed, ${failed} failed, ${ignored} ignored${wasiAbortSkipped > 0 ? `, ${wasiAbortSkipped} unwind-only` : ""})`
    : `error: differential check vs ${target} FAILED (${mismatches.length} mismatch(es)):\n${mismatches.slice(0, 40).join("\n")}`;

  return {
    diffMatched,
    passed,
    failed,
    ignored,
    diffTotal,
    wasiAbortSkipped,
    jsUnsupportedEnvBlock,
    mismatches,
    summaryLine,
  };
}

async function runCrateProfile({
  cargoMires,
  prepared,
  targetDir,
  profile,
  refTargetMode,
  wasiAvailable,
  witness,
  timeoutSecs,
  offline,
  logsDir,
  verbose,
}) {
  const { cfg, manifestPath, pkgDir, srcDir, droppedDevDeps, hasLib, usesPinnedLock } = prepared;
  const useSeparateRef =
    refTargetMode === "wasm32-wasip1" || (refTargetMode === "auto" && wasiAvailable);

  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  env.MIRES_WITNESS_CHECK = witness;
  if (offline || usesPinnedLock) {
    env.CARGO_NET_OFFLINE = "true";
  }

  const buildCommonFlags = (subcmd) => {
    const args = [
      "mires",
      subcmd,
      ...(subcmd === "test" && !useSeparateRef ? ["--diff"] : []),
      ...(subcmd === "test" && cfg.fixtureFs ? ["--fixture-fs", pkgDir, "--fixture-fs", srcDir] : []),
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
    if (cfg.noDefaultFeatures) {
      args.push("--no-default-features");
    }
    if (cfg.features && cfg.features.length > 0) {
      args.push("--features", cfg.features.join(","));
    }
    return args;
  };

  let mode = "diff_test";
  const testArgs = buildCommonFlags("test");
  const useLib = cfg.lib !== undefined ? cfg.lib : hasLib;
  if (useLib) testArgs.push("--lib");
  for (const t of cfg.tests ?? []) {
    testArgs.push("--test", t);
  }

  const skipKeys = [
    ...Object.keys(cfg.skippedTests ?? {}),
    ...(profile === "dev" ? Object.keys(cfg.devSkippedTests ?? {}) : []),
    ...(profile !== "dev" ? Object.keys(cfg.releaseSkippedTests ?? {}) : []),
  ];
  if (skipKeys.length > 0) {
    testArgs.push("--");
    for (const s of skipKeys) {
      testArgs.push("--skip", s);
    }
  }

  let res = await spawnWithTimeout(cargoMires, testArgs, {
    cwd: REPO_ROOT,
    env,
    timeoutMs: timeoutSecs * 1000,
    verbose,
  });
  let totalDurationMs = res.durationMs;
  let combined = `${res.stdout}\n${res.stderr}`;
  let parsed = parseCargoMiresOutput(combined);

  // If `getrandom 0.2` failed only because `custom` feature was not activated
  // (Mires supplies zero-config getrandom 0.2 custom support), inject it once and retry.
  // Similarly, crates with `#[cfg(target_arch = "wasm32")] use getrandom as _;` gate the
  // dev-dep on `target_os = "unknown"`, which misses `target_os = "mires"` — inject `getrandom = "0.3"`.
  if (
    !res.timedOut &&
    res.exitCode !== 0 &&
    !cfg.enableGetrandom02Custom &&
    /the wasm\*-unknown-unknown targets are not supported by default/.test(combined) &&
    /getrandom/.test(combined)
  ) {
    const curToml = fs.readFileSync(manifestPath, "utf8");
    if (!curToml.includes("mires_getrandom_02_custom")) {
      fs.writeFileSync(
        manifestPath,
        `${curToml}\n[dev-dependencies.mires_getrandom_02_custom]\npackage = "getrandom"\nversion = "0.2"\nfeatures = ["custom"]\n`,
      );
      const retryRes = await spawnWithTimeout(cargoMires, testArgs, {
        cwd: REPO_ROOT,
        env,
        timeoutMs: timeoutSecs * 1000,
        verbose,
      });
      totalDurationMs += retryRes.durationMs;
      res = retryRes;
      combined = `${retryRes.stdout}\n${retryRes.stderr}`;
      parsed = parseCargoMiresOutput(combined);
    }
  } else if (
    !res.timedOut &&
    res.exitCode !== 0 &&
    !cfg.enableGetrandom03 &&
    /unresolved import `getrandom`/.test(combined)
  ) {
    const curToml = fs.readFileSync(manifestPath, "utf8");
    if (!curToml.includes("[dev-dependencies.getrandom]")) {
      fs.writeFileSync(manifestPath, `${curToml}\n[dev-dependencies.getrandom]\nversion = "0.3"\n`);
      const retryRes = await spawnWithTimeout(cargoMires, testArgs, {
        cwd: REPO_ROOT,
        env,
        timeoutMs: timeoutSecs * 1000,
        verbose,
      });
      totalDurationMs += retryRes.durationMs;
      res = retryRes;
      combined = `${retryRes.stdout}\n${retryRes.stderr}`;
      parsed = parseCargoMiresOutput(combined);
    }
  }

  // Fallback to `cargo mires build --lib --panic unwind` when a crate has 0
  // runnable tests (verifying library compilation beyond the empty test harness)
  // or its unit-test module only failed because a dev-dependency was dropped.
  const zeroTests =
    !res.timedOut &&
    res.exitCode === 0 &&
    parsed.passed === 0 &&
    parsed.failed === 0 &&
    parsed.ignored === 0;
  const devDepBlocked =
    !res.timedOut &&
    res.exitCode !== 0 &&
    hasLib &&
    missingDroppedDevDep(combined, droppedDevDeps);

  let actualRefTarget = "none";
  let refFallbackReason = null;
  let wasiAbortSkipped = 0;
  let refBuildFailed = null;
  let jsUnsupportedEnvBlock = null;

  if (hasLib && devDepBlocked) {
    mode = "build_fallback_devdep";
    const buildArgs = buildCommonFlags("build");
    buildArgs.push("--lib", "--panic", "unwind");
    const buildRes = await spawnWithTimeout(cargoMires, buildArgs, {
      cwd: REPO_ROOT,
      env,
      timeoutMs: timeoutSecs * 1000,
      verbose,
    });
    totalDurationMs += buildRes.durationMs;
    res = buildRes;
    combined = `${buildRes.stdout}\n${buildRes.stderr}`;
    parsed = parseCargoMiresOutput(combined);
  } else if (zeroTests) {
    // `cargo mires test` already compiled and linked the test binary cleanly with 0 tests.
    mode = "build_fallback_0tests";
  } else if (!useSeparateRef) {
    const cleanCombined = stripAnsi(combined);
    if (/Running native `cargo test`|Differential check/.test(cleanCombined)) {
      actualRefTarget = "native";
    }
    if (res.exitCode !== 0 && !res.timedOut) {
      const jsUnsup = extractJsUnsupportedFailures(res.stdout ?? "");
      if (jsUnsup.allFailedAreJsUnsupported) {
        const bareFailed = new Set(
          jsUnsup.failedKeys.map((k) => k.replace(/^(?:unittests|tests):/, "")),
        );
        const mismatchLines = [...cleanCombined.matchAll(/^  ([^\s:]+::[^\s:]+(?:::[^\s:]+)*):\s+native=(\S+)\s+vs\s+mires=(\S+)$/gm)];
        const allMismatchesAreKnown =
          mismatchLines.length > 0 &&
          mismatchLines.every((m) => bareFailed.has(m[1]) && m[3] === "FAILED");
        if (allMismatchesAreKnown) {
          jsUnsupportedEnvBlock = {
            capability: jsUnsup.primaryCap,
            count: jsUnsup.failedKeys.length,
          };
        }
      }
    }
  } else {
    const miresParsed = parseMiresMultiBinaryOutput(res.stdout ?? "");
    const jsUnsup = extractJsUnsupportedFailures(res.stdout ?? "");
    const knownJsUnsupportedKeys = jsUnsup.allFailedAreJsUnsupported
      ? new Set(jsUnsup.failedKeys)
      : new Set();
    const miresRanTests =
      miresParsed.outcomes.size > 0 ||
      /^\s*Running (?:unittests|tests|bin) /m.test(stripAnsi(combined));
    const preCheckVerdict =
      res.exitCode !== 0 || res.timedOut
        ? classifyOutcome({
            exitCode: res.exitCode,
            timedOut: res.timedOut,
            stdout: res.stdout,
            stderr: res.stderr,
            parsed,
            mode,
            refTarget: "none",
          })
        : null;
    const skipRefDueToMiresFailure =
      res.timedOut ||
      !miresRanTests ||
      (preCheckVerdict &&
        [
          "ice",
          "compile_refusal",
          "stdlib_gap",
          "runtime_refusal",
          "env_blocked",
          "compile_error",
          "timeout",
        ].includes(preCheckVerdict.bucket));

    if (!skipRefDueToMiresFailure) {
      let refRes = await runReferenceTarget({
        target: "wasm32-wasip1",
        manifestPath,
        pkgDir,
        targetDir,
        profile,
        cfg,
        useLib,
        skipKeys,
        knownJsUnsupportedKeys,
        offline,
        timeoutMs: timeoutSecs * 1000,
        verbose,
      });
      totalDurationMs += refRes.durationMs;

      if (refRes.status === "build_failed" && refTargetMode === "auto") {
        refFallbackReason = refRes.reason;
        res.stderr += `\n[crater] wasm32-wasip1 reference build failed (${refRes.reason}); falling back to native reference\n${refRes.stderr}`;
        refRes = await runReferenceTarget({
          target: "native",
          manifestPath,
          pkgDir,
          targetDir,
          profile,
          cfg,
          useLib,
          skipKeys,
          knownJsUnsupportedKeys,
          offline,
          timeoutMs: timeoutSecs * 1000,
          verbose,
        });
        totalDurationMs += refRes.durationMs;
      }

      if (refRes.status === "timeout") {
        actualRefTarget = refRes.target;
        res = {
          ...res,
          timedOut: true,
          exitCode: 124,
          stdout: `${res.stdout}\n${refRes.stdout ?? ""}`,
          stderr: `${res.stderr}\n${refRes.stderr ?? ""}`,
        };
      } else if (refRes.status === "build_failed") {
        actualRefTarget = refRes.target;
        refBuildFailed = { refTarget: refRes.target, reason: refRes.reason };
        res = {
          ...res,
          exitCode: refRes.exitCode || 1,
          stdout: `${res.stdout}\n${refRes.stdout ?? ""}`,
          stderr: `${res.stderr}\n[crater] ${refRes.target} reference build failed: ${refRes.reason}\n${refRes.stderr ?? ""}`,
        };
      } else {
        actualRefTarget = refRes.target;
        let cmp = compareMiresAgainstRef(
          miresParsed,
          res.exitCode === 0,
          refRes,
          pkgDir,
          jsUnsup,
        );
        // When `wasm32-wasip1` skipped `#[should_panic]` tests (panic=abort) and mires failed ONLY
        // on those skipped tests (e.g. unguarded `debug_assert!` should_panic tests under --release
        // like `kurbo`), verify against native unwinding so we never report a false mismatch OR
        // miss a real panic-unwind divergence.
        const onlyWasiAbortMismatches =
          refTargetMode === "auto" &&
          refRes.target === "wasm32-wasip1" &&
          !cmp.diffMatched &&
          cmp.mismatches.length > 0 &&
          cmp.mismatches.every((m) => m.includes(": wasi_abort_skip vs mires="));
        if (onlyWasiAbortMismatches) {
          const nativeRes = await runReferenceTarget({
            target: "native",
            manifestPath,
            pkgDir,
            targetDir,
            profile,
            cfg,
            useLib,
            skipKeys,
            knownJsUnsupportedKeys,
            offline,
            timeoutMs: timeoutSecs * 1000,
            verbose,
          });
          totalDurationMs += nativeRes.durationMs;
          if (nativeRes.status === "ran") {
            const remaining = cmp.mismatches.filter((m) => {
              const match = m.match(/^\s*(.+?): wasi_abort_skip vs mires=(.+)$/);
              if (!match) return true;
              const [, key, miresOut] = match;
              return nativeRes.refOutcomes.get(key) !== miresOut;
            });
            if (remaining.length === 0) {
              cmp = {
                ...cmp,
                diffMatched: true,
                failed: 0,
                mismatches: [],
                summaryLine: `Differential check PASSED: ${cmp.diffTotal}/${cmp.diffTotal} tests matched wasm32-wasip1 + native unwind verification (${cmp.passed} passed, ${cmp.ignored} ignored, ${cmp.mismatches.length} release should_panic matched native)`,
              };
            }
          }
        }
        wasiAbortSkipped = cmp.wasiAbortSkipped;
        jsUnsupportedEnvBlock = cmp.jsUnsupportedEnvBlock;
        parsed = {
          binaries: miresParsed.binaries,
          passed: cmp.passed,
          failed: cmp.failed,
          ignored: cmp.ignored,
          diffMatched: cmp.diffMatched,
          diffTotal: cmp.diffTotal,
        };
        const ok = (res.exitCode === 0 || onlyWasiAbortMismatches) && cmp.failed === 0 && cmp.diffMatched;
        res = {
          ...res,
          exitCode: ok ? 0 : res.exitCode || 1,
          stdout: `${res.stdout}\n${cmp.summaryLine}\n${refRes.stdout}`,
          stderr: cmp.diffMatched
            ? `${res.stderr}\n${refRes.stderr}`
            : `${res.stderr}\n${cmp.summaryLine}\n${refRes.stderr}`,
        };
      }
    }
  }

  const verdict = classifyOutcome({
    exitCode: res.exitCode,
    timedOut: res.timedOut,
    stdout: res.stdout,
    stderr: res.stderr,
    parsed,
    mode,
    refTarget: actualRefTarget,
    wasiAbortSkipped,
    refBuildFailed,
    jsUnsupportedEnvBlock,
  });

  let logPath = null;
  if (verdict.bucket !== "pass") {
    fs.mkdirSync(logsDir, { recursive: true });
    const safeName = `${cfg.name}-${profile}.log`.replace(/[^a-zA-Z0-9._-]/g, "_");
    logPath = path.join(logsDir, safeName);
    fs.writeFileSync(
      logPath,
      `# ${cfg.name}@${cfg.version} [${profile}] mode=${mode} refTarget=${actualRefTarget}${refFallbackReason ? ` (fallback: ${refFallbackReason})` : ""} bucket=${verdict.bucketKey} exit=${res.exitCode}\n` +
        `# declineIds: ${JSON.stringify(verdict.declineIds)}\n\n` +
        `--- STDOUT ---\n${res.stdout}\n\n--- STDERR ---\n${res.stderr}\n`,
    );
  }

  return {
    crate: cfg.name,
    version: cfg.version,
    category: cfg.category ?? "general",
    status: cfg.status ?? "untested",
    profile,
    mode,
    refTarget: actualRefTarget,
    refFallbackReason,
    wasiAbortSkipped,
    bucket: verdict.bucket,
    bucketKey: verdict.bucketKey,
    declineIds: verdict.declineIds,
    detail: verdict.detail,
    passed: parsed.passed,
    failed: parsed.failed,
    ignored: parsed.ignored,
    diffMatched: parsed.diffMatched,
    exitCode: res.exitCode,
    durationMs: totalDurationMs,
    logPath: logPath ? path.relative(REPO_ROOT, logPath).replace(/\\/g, "/") : null,
  };
}

function buildHistogram(runs) {
  const byKey = new Map();
  for (const r of runs) {
    if (r.bucket === "pass") continue;
    let entry = byKey.get(r.bucketKey);
    if (!entry) {
      entry = {
        bucketKey: r.bucketKey,
        bucket: r.bucket,
        runCount: 0,
        crates: new Set(),
        profiles: new Set(),
        sampleDetail: r.detail,
      };
      byKey.set(r.bucketKey, entry);
    }
    entry.runCount += 1;
    entry.crates.add(r.crate);
    entry.profiles.add(r.profile);
  }

  return [...byKey.values()]
    .map((e) => ({
      bucketKey: e.bucketKey,
      bucket: e.bucket,
      crateCount: e.crates.size,
      runCount: e.runCount,
      crates: [...e.crates].sort(),
      profiles: [...e.profiles].sort(),
      sampleDetail: e.sampleDetail,
    }))
    .sort(
      (a, b) =>
        b.crateCount - a.crateCount ||
        b.runCount - a.runCount ||
        a.bucketKey.localeCompare(b.bucketKey),
    );
}

function buildDeclineSiteHistogram(runs) {
  const bySite = new Map();
  for (const r of runs) {
    const keys =
      r.declineIds.length > 0
        ? r.declineIds
        : r.bucket === "runtime_refusal" || r.bucket === "stdlib_gap" || r.bucket === "compile_refusal"
          ? [r.bucketKey]
          : [];
    for (const key of keys) {
      let entry = bySite.get(key);
      if (!entry) {
        entry = {
          siteId: key,
          bucket: r.bucket,
          runCount: 0,
          crates: new Set(),
          sampleDetail: r.detail,
        };
        bySite.set(key, entry);
      }
      entry.runCount += 1;
      entry.crates.add(r.crate);
    }
  }
  return [...bySite.values()]
    .map((e) => ({
      siteId: e.siteId,
      bucket: e.bucket,
      crateCount: e.crates.size,
      runCount: e.runCount,
      crates: [...e.crates].sort(),
      sampleDetail: e.sampleDetail,
    }))
    .sort(
      (a, b) =>
        b.crateCount - a.crateCount ||
        b.runCount - a.runCount ||
        a.siteId.localeCompare(b.siteId),
    );
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

function formatPct(frac) {
  return `${(frac * 100).toFixed(1)}%`;
}

function escapeMd(s) {
  return String(s ?? "").replace(/\|/g, "\\|").replace(/\n/g, " ");
}

function mdCode(s) {
  const escaped = escapeMd(s);
  if (!escaped.includes("`")) return `\`${escaped}\``;
  const pad = escaped.startsWith("`") || escaped.endsWith("`") ? " " : "";
  return `\`\`${pad}${escaped}${pad}\`\``;
}

function renderHistogramMarkdown(receipt) {
  const s = receipt.summary;
  const lines = [];
  lines.push("# Mires Crater Compatibility & Refusal Histogram");
  lines.push("");
  const refSummaryParts = Object.entries(s.refTargetCounts ?? {})
    .filter(([, count]) => count > 0)
    .map(([k, count]) => `${k}: ${count}`);
  const refSummary =
    refSummaryParts.length > 0
      ? ` (${refSummaryParts.join(", ")}${s.wasiFallbackCount > 0 ? `; ${s.wasiFallbackCount} native fallback` : ""})`
      : "";
  lines.push(
    `- **Selection**: \`${receipt.config.selection}\` | **Profiles**: ${receipt.config.profiles.map((p) => `\`${p}\``).join(", ")} | **Ref Target**: \`${receipt.config.refTarget}\`${refSummary} | **Offline**: \`${receipt.config.offline}\` | **Witness**: \`${receipt.config.witnessCheck}\` | **Commit**: \`${receipt.gitSha}\` | **Toolchain**: \`${receipt.rustcVersion}\``,
  );
  lines.push(
    `- **Headline Metrics**: **${formatPct(s.passRate)} pass rate** (${s.bucketCounts.pass}/${s.evaluatedRuns} non-env-blocked runs; ${s.bucketCounts.pass}/${s.totalRuns} total) | **${formatPct(s.refusalRate)} refusal rate** (${s.refusalRuns}/${s.evaluatedRuns}) | **Silent Diff Mismatches**: **${s.diffMismatchCount}** | **ICEs**: **${s.iceCount}** | **Wall Time**: ${formatDuration(s.durationMs)}`,
  );
  if (receipt.skippedCrates.length > 0) {
    lines.push(
      `- **Skipped Uncached (\`--offline\`)**: ${receipt.skippedCrates.length} crate(s) (${receipt.skippedCrates.slice(0, 10).map((c) => `\`${c.name}\``).join(", ")}${receipt.skippedCrates.length > 10 ? ", ..." : ""})`,
    );
  }
  lines.push("");

  lines.push("## Outcome Breakdown");
  lines.push("");
  lines.push("| Bucket | Runs | Share | Distinct Crates | Severity |");
  lines.push("|---|---:|---:|---:|---|");
  const bucketOrder = [
    ["pass", "OK"],
    ["compile_refusal", "Fail-closed (roadmap)"],
    ["stdlib_gap", "Stdlib surface gap"],
    ["runtime_refusal", "Fail-closed runtime guard"],
    ["diff_mismatch", "CRITICAL: silent divergence"],
    ["ice", "CRITICAL: compiler/witness ICE"],
    ["timeout", "Budget / perf"],
    ["env_blocked", "Host / OS / offline boundary"],
    ["compile_error", "Other rustc error"],
  ];
  for (const [b, sev] of bucketOrder) {
    const count = s.bucketCounts[b] ?? 0;
    const crates = new Set(receipt.runs.filter((r) => r.bucket === b).map((r) => r.crate)).size;
    const share = s.totalRuns > 0 ? formatPct(count / s.totalRuns) : "0.0%";
    lines.push(`| \`${b}\` | ${count} | ${share} | ${crates} | ${sev} |`);
  }

  lines.push("");
  lines.push("## Refusal & Gap Histogram (Compiler Roadmap)");
  lines.push("");
  if (receipt.histogram.length === 0) {
    lines.push("_All evaluated crates passed 100% — zero refusals or failures recorded._");
  } else {
    lines.push("| Rank | Bucket / Decline Site ID | Crates | Runs | Affected Crates | Sample Diagnostic |");
    lines.push("|---:|---|---:|---:|---|---|");
    receipt.histogram.forEach((row, idx) => {
      lines.push(
        `| ${idx + 1} | ${mdCode(row.bucketKey)} | ${row.crateCount} | ${row.runCount} | ${row.crates.map((c) => `\`${c}\``).join(", ")} | ${escapeMd(row.sampleDetail.slice(0, 110))} |`,
      );
    });
  }

  if (receipt.declineSiteHistogram.length > 0) {
    lines.push("");
    lines.push("## Unique Decline & Guard Sites Observed");
    lines.push("");
    lines.push("| Rank | Site / Guard ID | Category | Crates | Runs | Affected Crates |");
    lines.push("|---:|---|---|---:|---:|---|");
    receipt.declineSiteHistogram.forEach((row, idx) => {
      lines.push(
        `| ${idx + 1} | ${mdCode(row.siteId)} | \`${row.bucket}\` | ${row.crateCount} | ${row.runCount} | ${row.crates.map((c) => `\`${c}\``).join(", ")} |`,
      );
    });
  }

  lines.push("");
  lines.push("## Per-Crate Matrix");
  lines.push("");
  const crateMeta = new Map();
  for (const r of receipt.runs) {
    if (!crateMeta.has(r.crate)) {
      crateMeta.set(r.crate, { version: r.version, category: r.category });
    }
  }
  const crateNames = [...crateMeta.keys()].sort();
  lines.push(
    `| Crate | Version | Category | ${receipt.config.profiles.map((p) => `\`${p}\``).join(" | ")} |`,
  );
  lines.push(`|---|---|---|${receipt.config.profiles.map(() => "---").join("|")}|`);
  for (const cname of crateNames) {
    const meta = crateMeta.get(cname);
    const cells = receipt.config.profiles.map((prof) => {
      const r = receipt.runs.find((x) => x.crate === cname && x.profile === prof);
      if (!r) return "-";
      const refTag =
        r.refTarget && r.refTarget !== "none"
          ? `, ${r.refTarget}${r.refFallbackReason ? " fallback" : ""}`
          : "";
      const extra =
        r.bucket === "pass"
          ? r.mode === "diff_test"
            ? `${r.passed} tests${refTag}, ${formatDuration(r.durationMs)}`
            : `${r.mode}, ${formatDuration(r.durationMs)}`
          : `${r.refTarget && r.refTarget !== "none" ? `${r.refTarget}, ` : ""}${formatDuration(r.durationMs)}`;
      return `${mdCode(r.bucketKey)} (${extra})`;
    });
    lines.push(
      `| \`${cname}\` | \`${meta.version}\` | ${meta.category} | ${cells.join(" | ")} |`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

function selectCrates(opts, corpus, upstreamManifest, lockPkgs, registry) {
  const byManifest = new Map(upstreamManifest.crates.map((c) => [c.name, c]));
  const byCorpus = new Map(corpus.crates.map((c) => [c.name, c]));

  const mergeManifestDefaults = (entry) => {
    const m = byManifest.get(entry.name);
    if (!m) {
      return {
        category: "general",
        status: "untested",
        ...entry,
      };
    }
    return {
      ...m,
      ...entry,
      version: entry.version ?? m.version,
      category: entry.category ?? m.category,
      features: entry.features ?? m.features,
      noDefaultFeatures: entry.noDefaultFeatures ?? m.noDefaultFeatures,
      lib: entry.lib ?? m.lib,
      tests: entry.tests ?? m.tests,
      skippedTests: entry.skippedTests ?? m.skippedTests,
      devSkippedTests: entry.devSkippedTests ?? m.devSkippedTests,
      releaseSkippedTests: entry.releaseSkippedTests ?? m.releaseSkippedTests,
      dropDevDeps: entry.dropDevDeps ?? m.dropDevDeps,
      dropOptDeps: entry.dropOptDeps ?? m.dropOptDeps,
      clearFeatures: entry.clearFeatures ?? m.clearFeatures,
      enableGetrandom02Custom: entry.enableGetrandom02Custom ?? m.enableGetrandom02Custom,
    };
  };

  if (opts.crates) {
    return {
      selection: `crates:${opts.crates.join(",")}`,
      entries: opts.crates.map((name) => {
        if (byCorpus.has(name)) return mergeManifestDefaults(byCorpus.get(name));
        if (byManifest.has(name)) return { status: "pinned", ...byManifest.get(name) };
        const lockVers = lockPkgs.get(name) ?? [];
        const cachedVers = registry.cachedMap.get(name) ?? [];
        const version =
          lockVers.slice(-1)[0] ?? cachedVers.slice(-1)[0] ?? undefined;
        return {
          name,
          version,
          category: "ad-hoc",
          status: lockVers.length > 0 ? "lockfile" : "ad-hoc",
        };
      }),
    };
  }

  if (opts.fromLockfile) {
    const entries = [];
    const seen = new Set();
    for (const m of upstreamManifest.crates) {
      seen.add(m.name);
      entries.push({ status: "pinned", ...m });
    }
    for (const [name, versions] of lockPkgs.entries()) {
      if (seen.has(name)) continue;
      if (LOCKFILE_SKIP_PATTERNS.some((re) => re.test(name))) continue;
      seen.add(name);
      const corpusEntry = byCorpus.get(name);
      entries.push({
        name,
        version: versions[versions.length - 1],
        category: corpusEntry?.category ?? "lockfile",
        status: corpusEntry?.status ?? "lockfile",
        ...(corpusEntry ?? {}),
      });
    }
    return { selection: "from-lockfile", entries };
  }

  const allowedTiers =
    opts.tier === "smoke"
      ? new Set(["smoke"])
      : opts.tier === "fast"
        ? new Set(["smoke", "fast"])
        : opts.tier === "full"
          ? new Set(["smoke", "fast", "full"])
          : new Set(["smoke", "fast", "full", "extended"]);

  return {
    selection: `tier:${opts.tier}`,
    entries: corpus.crates
      .filter((c) => allowedTiers.has(c.tier))
      .map(mergeManifestDefaults),
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Run 'bash scripts/build.sh --locked' first.`,
    );
  }

  const wasiAvailable = opts.refTarget === "native" ? false : isWasiTargetInstalled();
  if (opts.refTarget === "wasm32-wasip1" && !wasiAvailable) {
    throw new Error(
      "--ref-target wasm32-wasip1 requested, but wasm32-wasip1 target or scripts/wasi-runner.mjs is unavailable. Run 'rustup target add wasm32-wasip1' first.",
    );
  }

  const corpus = JSON.parse(fs.readFileSync(opts.corpusPath, "utf8"));
  const upstreamManifest = fs.existsSync(UPSTREAM_MANIFEST_PATH)
    ? JSON.parse(fs.readFileSync(UPSTREAM_MANIFEST_PATH, "utf8"))
    : { crates: [] };
  const lockPkgs = fs.existsSync(LOCK_PATH)
    ? parseCargoLock(fs.readFileSync(LOCK_PATH, "utf8"))
    : new Map();
  const registry = scanRegistryDirs();

  // Combined available package index (lockfile + local cargo cache).
  const availPkgs = new Map();
  for (const [k, vs] of lockPkgs.entries()) availPkgs.set(k, [...vs]);
  for (const [k, vs] of registry.cachedMap.entries()) {
    const merged = new Set([...(availPkgs.get(k) ?? []), ...vs]);
    availPkgs.set(k, [...merged].sort(compareSemver));
  }

  const { selection, entries } = selectCrates(
    opts,
    corpus,
    upstreamManifest,
    lockPkgs,
    registry,
  );
  if (entries.length === 0) {
    throw new Error("No crates selected to evaluate.");
  }

  fs.mkdirSync(opts.outDir, { recursive: true });
  const logsDir = path.join(opts.outDir, "logs");
  const workRoot = path.join(REPO_ROOT, "target", "oracle-work", "crater");
  fs.mkdirSync(workRoot, { recursive: true });

  const prepared = [];
  const skippedCrates = [];
  for (const entry of entries) {
    const located = resolveCrateSourceDir(
      entry.name,
      entry.version,
      registry,
      workRoot,
      opts.offline,
      lockPkgs,
    );
    if (!located) {
      skippedCrates.push({
        name: entry.name,
        version: entry.version ?? "any",
        reason: opts.offline ? "not cached locally (--offline)" : "failed to fetch from crates.io",
      });
      continue;
    }
    const cfg = { ...entry, version: located.version };
    const harness = materializeCrateHarness(
      workRoot,
      located.srcDir,
      lockPkgs,
      availPkgs,
      cfg,
      opts.offline,
    );
    prepared.push(harness);
  }

  if (prepared.length === 0) {
    throw new Error(
      `No crates could be prepared (${skippedCrates.length} skipped).`,
    );
  }

  const refBanner =
    opts.refTarget === "auto"
      ? `auto (${wasiAvailable ? "wasm32-wasip1 -> native fallback" : "wasm32-wasip1 unavailable -> native"})`
      : opts.refTarget;
  console.log(
    `==> Mires Crater Runner (${selection}, crates=${prepared.length}, skipped=${skippedCrates.length}, profiles=${opts.profiles.join(",")}, ref-target=${refBanner}, jobs=${opts.jobs}, timeout=${opts.timeoutSecs}s, offline=${opts.offline}, witness=${opts.witness})`,
  );

  const overallStart = Date.now();
  const runs = [];

  for (const profile of opts.profiles) {
    console.log(`\n==> Profile [${profile}] (${prepared.length} crate(s))`);

    // Run the first crate synchronously on worker 0 so cargo-mires warms the keyed sysroot once.
    const [first, ...rest] = prepared;
    const logRow = (r) => {
      const tag = r.bucket === "pass" ? "PASS" : r.bucket.toUpperCase();
      const refSuffix =
        r.refTarget && r.refTarget !== "none"
          ? ` [${r.refTarget}${r.refFallbackReason ? " fallback" : ""}]`
          : "";
      console.log(
        `  [${profile}] ${tag.padEnd(15)} ${(r.crate + "@" + r.version).padEnd(26)} ${r.bucketKey.padEnd(46)} (${formatDuration(r.durationMs)})${refSuffix}`,
      );
    };

    const firstRes = await runCrateProfile({
      cargoMires: opts.cargoMires,
      prepared: first,
      targetDir: path.join(workRoot, `target-${profile}-w0`),
      profile,
      refTargetMode: opts.refTarget,
      wasiAvailable,
      witness: opts.witness,
      timeoutSecs: opts.timeoutSecs,
      offline: opts.offline,
      logsDir,
      verbose: opts.verbose,
    });
    logRow(firstRes);
    runs.push(firstRes);

    const workerCount = Math.min(opts.jobs, Math.max(1, rest.length));
    let nextIdx = 0;
    const workerFn = async (workerId) => {
      const targetDir = path.join(workRoot, `target-${profile}-w${workerId}`);
      while (nextIdx < rest.length) {
        const item = rest[nextIdx++];
        const r = await runCrateProfile({
          cargoMires: opts.cargoMires,
          prepared: item,
          targetDir,
          profile,
          refTargetMode: opts.refTarget,
          wasiAvailable,
          witness: opts.witness,
          timeoutSecs: opts.timeoutSecs,
          offline: opts.offline,
          logsDir,
          verbose: opts.verbose,
        });
        logRow(r);
        runs.push(r);
      }
    };
    if (rest.length > 0) {
      await Promise.all(
        Array.from({ length: workerCount }, (_, i) => workerFn(i)),
      );
    }
  }

  runs.sort((a, b) => {
    const pCmp = opts.profiles.indexOf(a.profile) - opts.profiles.indexOf(b.profile);
    if (pCmp !== 0) return pCmp;
    return a.crate.localeCompare(b.crate);
  });

  const bucketCounts = {
    pass: 0,
    compile_refusal: 0,
    stdlib_gap: 0,
    runtime_refusal: 0,
    diff_mismatch: 0,
    ice: 0,
    timeout: 0,
    env_blocked: 0,
    compile_error: 0,
  };
  const refTargetCounts = {
    "wasm32-wasip1": 0,
    native: 0,
    none: 0,
  };
  let wasiFallbackCount = 0;
  for (const r of runs) {
    bucketCounts[r.bucket] = (bucketCounts[r.bucket] ?? 0) + 1;
    const rt = r.refTarget ?? "none";
    refTargetCounts[rt] = (refTargetCounts[rt] ?? 0) + 1;
    if (r.refFallbackReason) wasiFallbackCount += 1;
  }

  const totalRuns = runs.length;
  const evaluatedRuns = totalRuns - bucketCounts.env_blocked;
  const refusalRuns =
    bucketCounts.compile_refusal +
    bucketCounts.stdlib_gap +
    bucketCounts.runtime_refusal;
  const passRate = evaluatedRuns > 0 ? bucketCounts.pass / evaluatedRuns : 0;
  const refusalRate = evaluatedRuns > 0 ? refusalRuns / evaluatedRuns : 0;
  const compileRefusalRate =
    evaluatedRuns > 0 ? bucketCounts.compile_refusal / evaluatedRuns : 0;

  const histogram = buildHistogram(runs);
  const declineSiteHistogram = buildDeclineSiteHistogram(runs);

  const receipt = {
    schemaVersion: 1,
    timestamp: new Date().toISOString(),
    gitSha: getGitSha(),
    rustcVersion: getRustcVersion(),
    nodeVersion: process.version,
    config: {
      selection,
      tier: opts.tier,
      profiles: opts.profiles,
      refTarget: opts.refTarget,
      wasiTargetAvailable: wasiAvailable,
      jobs: opts.jobs,
      timeoutSecs: opts.timeoutSecs,
      offline: opts.offline,
      fromLockfile: opts.fromLockfile,
      maxRefusalRate: opts.maxRefusalRate,
      witnessCheck: opts.witness,
      corpusPath: path.relative(REPO_ROOT, opts.corpusPath).replace(/\\/g, "/"),
    },
    summary: {
      totalCrates: new Set(runs.map((r) => r.crate)).size,
      totalRuns,
      evaluatedRuns,
      skippedUncached: skippedCrates.length,
      bucketCounts,
      refTargetCounts,
      wasiFallbackCount,
      refusalRuns,
      passRate: Number(passRate.toFixed(4)),
      refusalRate: Number(refusalRate.toFixed(4)),
      compileRefusalRate: Number(compileRefusalRate.toFixed(4)),
      diffMismatchCount: bucketCounts.diff_mismatch,
      iceCount: bucketCounts.ice,
      durationMs: Date.now() - overallStart,
    },
    histogram,
    declineSiteHistogram,
    skippedCrates,
    runs,
  };

  const receiptPath = path.join(opts.outDir, "receipt.json");
  const histogramPath = path.join(opts.outDir, "histogram.md");
  const histogramMd = renderHistogramMarkdown(receipt);

  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
  fs.writeFileSync(histogramPath, histogramMd);

  console.log("");
  console.log(histogramMd);
  console.log(
    `Wrote ${path.relative(REPO_ROOT, receiptPath)} and ${path.relative(REPO_ROOT, histogramPath)}`,
  );

  // Critical soundness/stability gates always fail non-zero.
  if (receipt.summary.diffMismatchCount > 0) {
    console.error(
      `crater gate FAILED: ${receipt.summary.diffMismatchCount} silent differential mismatch(es) detected!`,
    );
    process.exit(1);
  }
  if (receipt.summary.iceCount > 0) {
    console.error(
      `crater gate FAILED: ${receipt.summary.iceCount} compiler/linker ICE or witness failure(s) detected!`,
    );
    process.exit(1);
  }
  if (opts.maxRefusalRate !== null && refusalRate > opts.maxRefusalRate) {
    console.error(
      `crater gate FAILED: refusal rate ${formatPct(refusalRate)} exceeded --max-refusal-rate ${formatPct(opts.maxRefusalRate)}`,
    );
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(
    `crater runner error: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
