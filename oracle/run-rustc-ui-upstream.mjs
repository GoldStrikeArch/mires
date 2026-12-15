#!/usr/bin/env node
// Upstream `rustc/tests/ui` & `miri/tests/pass` Differential Oracle Runner for Mires.
//
// Ingests pinned, 100% unmodified safe-Rust upstream tests from `rust-lang/rust`
// (commit dc3f85158a955a87a6e4363af1fbe9cf2d063cce, matching nightly-2026-07-27),
// caches files under `target/oracle-work/rustc-ui-upstream-cache/` with strict
// SHA-256 verification, bundles compatible tests into Cargo `--test` shards by
// edition, and executes `cargo mires test --diff` with `MIRES_WITNESS_CHECK=1`.
//
// Outputs:
//   - build/oracle/rustc-ui-upstream-receipt.json
//   - build/oracle/rustc-ui-upstream-scorecard.md
//
// Exits non-zero on ANY compilation failure, runtime failure, witness mismatch,
// or native-vs-Mires differential mismatch.

import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import dns from "node:dns";
import fs from "node:fs";
import https from "node:https";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

// Prefer IPv4 first to avoid slow IPv6 DNS fallback delays when fetching from GitHub.
dns.setDefaultResultOrder("ipv4first");

const HTTPS_AGENT_V4 = new https.Agent({ keepAlive: true, maxSockets: 16 });

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const DEFAULT_MANIFEST = path.join(__dirname, "rustc-ui-upstream", "manifest.json");
const VALID_PROFILES = ["dev", "release", "release-size", "release-speed"];
const VALID_REF_TARGETS = ["native", "wasm32-wasip1", "i686"];
const WASI_RUNNER = path.join(REPO_ROOT, "scripts", "wasi-runner.mjs");

function refTargetTriple(refTarget) {
  if (refTarget === "wasm32-wasip1") return "wasm32-wasip1";
  if (refTarget === "i686") return "i686-unknown-linux-gnu";
  return null;
}

function parseArgs(argv) {
  let tier = "fast";
  let only = null;
  let profiles = null;
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let compareStdout = true;
  let refTarget = "native";
  let jobs = Math.max(1, Math.min(4, os.cpus().length));
  let shardSize = 30;
  let miresRoot = process.env.MIRES_ROOT ? path.resolve(process.env.MIRES_ROOT) : REPO_ROOT;
  let cargoMires = null;
  let cacheDir = path.join(REPO_ROOT, "target", "oracle-work", "rustc-ui-upstream-cache");
  let outDir = path.join(REPO_ROOT, "build", "oracle");
  let manifestPath = DEFAULT_MANIFEST;
  let nativeOnly = false;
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
    } else if (a === "--ref-target" && i + 1 < argv.length) {
      refTarget = argv[++i].trim();
    } else if (a.startsWith("--ref-target=")) {
      refTarget = a.slice("--ref-target=".length).trim();
    } else if (a === "--jobs" && i + 1 < argv.length) {
      jobs = Number(argv[++i]);
    } else if (a.startsWith("--jobs=")) {
      jobs = Number(a.slice("--jobs=".length));
    } else if (a === "--shard-size" && i + 1 < argv.length) {
      shardSize = Number(argv[++i]);
    } else if (a.startsWith("--shard-size=")) {
      shardSize = Number(a.slice("--shard-size=".length));
    } else if (a === "--mires-root" && i + 1 < argv.length) {
      miresRoot = path.resolve(argv[++i]);
    } else if (a.startsWith("--mires-root=")) {
      miresRoot = path.resolve(a.slice("--mires-root=".length));
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--cache-dir" && i + 1 < argv.length) {
      cacheDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--cache-dir=")) {
      cacheDir = path.resolve(a.slice("--cache-dir=".length));
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--manifest" && i + 1 < argv.length) {
      manifestPath = path.resolve(argv[++i]);
    } else if (a.startsWith("--manifest=")) {
      manifestPath = path.resolve(a.slice("--manifest=".length));
    } else if (a === "--native-only") {
      nativeOnly = true;
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node oracle/run-rustc-ui-upstream.mjs [OPTIONS]

Options:
  --tier <fast|full>         Suite tier (default: fast)
  --only <c1,c2,...>         Filter by category name(s) or test id/path substring(s)
  --profiles <p1,p2,...>     Profiles: ${VALID_PROFILES.join(", ")}
                             (default: dev for fast; dev,release-size,release-speed for full)
  --witness <0|1>            Set MIRES_WITNESS_CHECK (default: 1)
  --compare-stdout           Compare per-test stdout against reference oracle (default: enabled)
  --no-compare-stdout        Disable per-test stdout comparison
  --ref-target <target>      Reference oracle target: ${VALID_REF_TARGETS.join("|")} (default: native)
  --jobs <N>                 Max concurrent shard workers per profile (default: ${jobs})
  --shard-size <N>           Tests bundled per shard binary (default: ${shardSize})
  --mires-root <path>        Mires checkout/bundle root (default: $MIRES_ROOT or repo root)
  --cargo-mires <path>       Path to cargo-mires binary (default: <mires-root>/target/release/cargo-mires)
  --cache-dir <path>         Upstream source cache dir (default: target/oracle-work/rustc-ui-upstream-cache)
  --out-dir <path>           Output directory (default: build/oracle)
  --manifest <path>          Manifest JSON path (default: oracle/rustc-ui-upstream/manifest.json)
  --native-only              Run reference 'cargo test' only (for curation validation)
  -v, --verbose              Stream full cargo-mires output for every shard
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
  if (!VALID_REF_TARGETS.includes(refTarget)) {
    throw new Error(
      `Invalid --ref-target '${refTarget}'; expected one of: ${VALID_REF_TARGETS.join(", ")}`,
    );
  }
  if (!Number.isInteger(jobs) || jobs < 1) {
    throw new Error(`Invalid --jobs '${jobs}'; expected a positive integer`);
  }
  if (!Number.isInteger(shardSize) || shardSize < 1) {
    throw new Error(`Invalid --shard-size '${shardSize}'; expected a positive integer`);
  }

  const selectedProfiles =
    profiles ?? (tier === "full" ? ["dev", "release-size", "release-speed"] : ["dev"]);
  for (const p of selectedProfiles) {
    if (!VALID_PROFILES.includes(p)) {
      throw new Error(
        `Unsupported profile '${p}'; expected one of: ${VALID_PROFILES.join(", ")}`,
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
    tier,
    only,
    profiles: selectedProfiles,
    witness,
    compareStdout,
    refTarget,
    jobs,
    shardSize,
    miresRoot,
    cargoMires: resolvedCargoMires,
    cacheDir,
    outDir,
    manifestPath,
    nativeOnly,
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

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function httpsGetBuffer(url, family, timeoutMs = 20_000) {
  return new Promise((resolve, reject) => {
    const req = https.get(
      url,
      {
        agent: HTTPS_AGENT_V4,
        ...(family ? { family } : {}),
        headers: { "User-Agent": "mires-rustc-ui-upstream-oracle/1.0" },
        timeout: timeoutMs,
      },
      (res) => {
        if (
          res.statusCode &&
          res.statusCode >= 300 &&
          res.statusCode < 400 &&
          res.headers.location
        ) {
          res.resume();
          httpsGetBuffer(res.headers.location, family, timeoutMs).then(resolve, reject);
          return;
        }
        if (res.statusCode !== 200) {
          res.resume();
          reject(new Error(`HTTP ${res.statusCode} for ${url}`));
          return;
        }
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => resolve(Buffer.concat(chunks)));
        res.on("error", reject);
      },
    );
    req.on("timeout", () => {
      req.destroy(new Error(`HTTPS timeout (${timeoutMs}ms) for ${url}`));
    });
    req.on("error", reject);
  });
}

async function fetchRawFileWithRetry(commit, relPath, expectedSha256, maxAttempts = 4) {
  const url = `https://raw.githubusercontent.com/rust-lang/rust/${commit}/${relPath}`;
  let lastErr = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      // Use IPv4 first; on final attempt allow dual-stack fallback for IPv6-only hosts.
      const family = attempt < maxAttempts ? 4 : undefined;
      const buf = await httpsGetBuffer(url, family, 20_000);
      const actual = sha256Hex(buf);
      if (expectedSha256 && actual !== expectedSha256) {
        throw new Error(
          `SHA-256 mismatch for ${relPath}: expected ${expectedSha256}, got ${actual}`,
        );
      }
      return buf;
    } catch (err) {
      lastErr = err;
      if (attempt < maxAttempts) {
        await new Promise((r) => setTimeout(r, 400 * attempt));
      }
    }
  }
  throw lastErr;
}

async function ensureCachedSources(manifest, selectedTests, cacheDir) {
  const commit = manifest.rustcCommit;
  const filesRoot = path.join(cacheDir, "files", commit);
  const sources = new Map(); // relPath -> Buffer
  const toFetch = [];
  const seenPaths = new Set();

  const fileEntries = [];
  for (const t of selectedTests) {
    if (!seenPaths.has(t.path)) {
      seenPaths.add(t.path);
      fileEntries.push({ path: t.path, sha256: t.sha256 });
    }
    for (const aux of t.auxBuilds ?? []) {
      if (!seenPaths.has(aux.path)) {
        seenPaths.add(aux.path);
        fileEntries.push({ path: aux.path, sha256: aux.sha256 });
      }
    }
  }

  for (const entry of fileEntries) {
    // 1. Check flat file cache (populated by raw HTTPS downloads).
    const flatPath = path.join(filesRoot, entry.path);
    if (fs.existsSync(flatPath)) {
      const buf = fs.readFileSync(flatPath);
      if (!entry.sha256 || sha256Hex(buf) === entry.sha256) {
        sources.set(entry.path, buf);
        continue;
      }
    }
    // 2. Check sparse git checkout directly in cacheDir.
    const repoPath = path.join(cacheDir, entry.path);
    if (fs.existsSync(repoPath)) {
      const buf = fs.readFileSync(repoPath);
      if (!entry.sha256 || sha256Hex(buf) === entry.sha256) {
        sources.set(entry.path, buf);
        continue;
      }
    }
    toFetch.push(entry);
  }

  if (toFetch.length > 0) {
    console.log(
      `==> Fetching ${toFetch.length} pinned upstream test file(s) from rust-lang/rust@${commit.slice(0, 12)}...`,
    );
    const concurrency = 16;
    let idx = 0;
    const worker = async () => {
      while (idx < toFetch.length) {
        const entry = toFetch[idx++];
        const buf = await fetchRawFileWithRetry(commit, entry.path, entry.sha256);
        const dest = path.join(filesRoot, entry.path);
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        fs.writeFileSync(dest, buf);
        sources.set(entry.path, buf);
      }
    };
    await Promise.all(
      Array.from({ length: Math.min(concurrency, toFetch.length) }, () => worker()),
    );
    HTTPS_AGENT_V4.destroy();
  }

  return sources;
}

/**
 * Parse and strictly allowlist upstream `//@ compile-flags:` entries into Cargo
 * edition / profile settings so both native `cargo test` and `cargo-mires test`
 * compile with identical safe flags.
 */
function parseSafeCompileFlags(flags = []) {
  const result = {
    edition: null,
    optLevel: null,
    overflowChecks: null,
    debugAssertions: null,
    cfgs: [],
  };
  for (let i = 0; i < flags.length; i++) {
    const tok = flags[i];
    if (tok === "--edition" && i + 1 < flags.length) {
      const ed = flags[++i];
      if (!/^(?:2015|2018|2021|2024)$/.test(ed)) {
        throw new Error(`Unsupported edition in compileFlags: ${ed}`);
      }
      result.edition = ed;
    } else if (/^--edition=(2015|2018|2021|2024)$/.test(tok)) {
      result.edition = tok.slice("--edition=".length);
    } else if (tok === "-C" && i + 1 < flags.length) {
      applySafeCodegenFlag(flags[++i], result);
    } else if (tok.startsWith("-C") && tok.length > 2) {
      applySafeCodegenFlag(tok.slice(2), result);
    } else if (tok === "--cfg" && i + 1 < flags.length) {
      const cfgSpec = flags[++i];
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(cfgSpec)) {
        throw new Error(`Unsupported --cfg in compileFlags: ${cfgSpec}`);
      }
      result.cfgs.push(cfgSpec);
    } else {
      throw new Error(`Unsupported or unsafe compile-flag '${tok}'`);
    }
  }
  return result;
}

function applySafeCodegenFlag(spec, result) {
  const optMatch = spec.match(/^opt-level=(0|1|2|3|s|z)$/);
  if (optMatch) {
    result.optLevel = optMatch[1];
    return;
  }
  const ovfMatch = spec.match(/^overflow-checks=(yes|no|on|off|true|false)$/);
  if (ovfMatch) {
    result.overflowChecks = ["yes", "on", "true"].includes(ovfMatch[1]);
    return;
  }
  const dbgMatch = spec.match(/^debug-assertions=(yes|no|on|off|true|false)$/);
  if (dbgMatch) {
    result.debugAssertions = ["yes", "on", "true"].includes(dbgMatch[1]);
    return;
  }
  throw new Error(`Unsupported or unsafe -C compile-flag '${spec}'`);
}

function needsDedicatedPackage(t) {
  return (t.auxBuilds && t.auxBuilds.length > 0) || (t.compileFlags && t.compileFlags.length > 0);
}

function buildShards(selectedTests, shardSize) {
  const shards = [];
  const dedicatedTests = selectedTests.filter((t) => needsDedicatedPackage(t));
  const runFailSimple = selectedTests.filter(
    (t) => !needsDedicatedPackage(t) && t.mode === "run-fail",
  );
  const soloPassTests = selectedTests.filter(
    (t) => !needsDedicatedPackage(t) && t.mode !== "run-fail" && t.solo,
  );
  const bundleTests = selectedTests.filter(
    (t) => !needsDedicatedPackage(t) && t.mode !== "run-fail" && !t.solo,
  );

  // Group bundled tests by edition so every Cargo [[test]] target uses the exact upstream edition.
  const byEdition = new Map();
  for (const t of bundleTests) {
    const ed = t.edition ?? "2015";
    if (!byEdition.has(ed)) byEdition.set(ed, []);
    byEdition.get(ed).push(t);
  }

  for (const ed of [...byEdition.keys()].sort()) {
    const list = byEdition.get(ed);
    // Keep categories grouped and deterministic.
    list.sort((a, b) => a.category.localeCompare(b.category) || a.path.localeCompare(b.path));
    for (let i = 0; i < list.length; i += shardSize) {
      const chunk = list.slice(i, i + shardSize);
      const idx = Math.floor(i / shardSize) + 1;
      const name = `shard_ed${ed}_${String(idx).padStart(3, "0")}`;
      shards.push({
        name,
        edition: ed,
        solo: false,
        mode: "run-pass",
        dedicatedPkg: false,
        tests: chunk,
      });
    }
  }

  // Solo run-pass tests (crate:: paths, crate-only attributes, set_hook, line!/file! assertions).
  for (let i = 0; i < soloPassTests.length; i++) {
    const t = soloPassTests[i];
    const ed = t.edition ?? "2015";
    const safeShort = t.id.slice(0, 48).replace(/_+$/, "");
    const name = `solo_ed${ed}_${String(i + 1).padStart(3, "0")}_${safeShort}`;
    shards.push({
      name,
      edition: ed,
      solo: true,
      mode: "run-pass",
      dedicatedPkg: false,
      tests: [t],
    });
  }

  // Simple run-fail tests (no aux-build / compile-flags): solo [[test]] targets in edition pkg.
  for (let i = 0; i < runFailSimple.length; i++) {
    const t = runFailSimple[i];
    const ed = t.edition ?? "2015";
    const safeShort = t.id.slice(0, 44).replace(/_+$/, "");
    const name = `fail_ed${ed}_${String(i + 1).padStart(3, "0")}_${safeShort}`;
    shards.push({
      name,
      edition: ed,
      solo: true,
      mode: "run-fail",
      dedicatedPkg: false,
      tests: [t],
    });
  }

  // Dedicated-package tests (aux-build cross-crate dependencies and/or safe compile-flags).
  for (let i = 0; i < dedicatedTests.length; i++) {
    const t = dedicatedTests[i];
    const parsedFlags = parseSafeCompileFlags(t.compileFlags ?? []);
    const ed = parsedFlags.edition ?? t.edition ?? "2015";
    const mode = t.mode === "run-fail" ? "run-fail" : "run-pass";
    const prefix = mode === "run-fail" ? "auxfail" : "aux";
    const safeShort = t.id.slice(0, 42).replace(/_+$/, "");
    const name = `${prefix}_ed${ed}_${String(i + 1).padStart(3, "0")}_${safeShort}`;
    shards.push({
      name,
      edition: ed,
      solo: true,
      mode,
      dedicatedPkg: true,
      parsedFlags,
      tests: [t],
    });
  }

  return shards;
}

function renderSoloTestSource(t, rawSrc) {
  const hasDenyOrLoc =
    /#!\[(?:deny|forbid)\b/.test(rawSrc) || /\b(?:line!|file!)\b/.test(rawSrc);
  const prefix = hasDenyOrLoc ? "" : "#![allow(warnings)]\n";
  const invoke = t.mainReturnsResult
    ? `self::main().expect("upstream main returned Err");`
    : `self::main();`;
  return `${prefix}${rawSrc}\n\n#[test]\nfn ${t.id}() {\n    ${invoke}\n}\n`;
}

function materializeHarness(workRoot, shards, sources) {
  const harnessRoot = path.join(workRoot, "harness");
  fs.rmSync(harnessRoot, { recursive: true, force: true });
  fs.mkdirSync(harnessRoot, { recursive: true });

  const manifestByShard = new Map();

  // 1. Standard edition-grouped packages (shared across bundle, solo, and simple run-fail shards).
  const shardsByEdition = new Map();
  const dedicatedShards = [];
  for (const shard of shards) {
    if (shard.dedicatedPkg) {
      dedicatedShards.push(shard);
    } else {
      if (!shardsByEdition.has(shard.edition)) shardsByEdition.set(shard.edition, []);
      shardsByEdition.get(shard.edition).push(shard);
    }
  }

  for (const [ed, edShards] of shardsByEdition) {
    const pkgDir = path.join(harnessRoot, `ed${ed}`);
    fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
    fs.mkdirSync(path.join(pkgDir, "tests"), { recursive: true });

    const cargoLines = [
      "[workspace]",
      "",
      "[package]",
      `name = "mires_oracle_rustc_ui_ed${ed}"`,
      'version = "0.1.0"',
      `edition = "${ed}"`,
      "autotests = false",
      "",
    ];

    for (const shard of edShards) {
      cargoLines.push("[[test]]");
      cargoLines.push(`name = "${shard.name}"`);
      cargoLines.push(`path = "tests/${shard.name}.rs"`);
      cargoLines.push("");

      const relFile = path.join(pkgDir, "tests", `${shard.name}.rs`);
      if (shard.solo) {
        const t = shard.tests[0];
        const rawSrc = sources.get(t.path).toString("utf8");
        fs.writeFileSync(relFile, renderSoloTestSource(t, rawSrc));
      } else {
        const parts = ["#![allow(warnings)]", ""];
        for (const t of shard.tests) {
          const rawSrc = sources.get(t.path).toString("utf8");
          const invoke = t.mainReturnsResult
            ? `self::main().expect("upstream main returned Err");`
            : `self::main();`;
          parts.push(`// Upstream: ${t.path} (sha256: ${t.sha256})`);
          parts.push(`pub mod ${t.id} {`);
          parts.push(rawSrc);
          parts.push("");
          parts.push("#[test]");
          parts.push("fn run() {");
          parts.push(`    ${invoke}`);
          parts.push("}");
          parts.push("}");
          parts.push("");
        }
        fs.writeFileSync(relFile, parts.join("\n"));
      }
    }

    const manifestPath = path.join(pkgDir, "Cargo.toml");
    fs.writeFileSync(manifestPath, cargoLines.join("\n"));
    fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");
    for (const shard of edShards) {
      manifestByShard.set(shard.name, manifestPath);
    }
  }

  // 2. Dedicated standalone packages for `aux-build` cross-crate tests and `compile-flags` tests.
  for (let idx = 0; idx < dedicatedShards.length; idx++) {
    const shard = dedicatedShards[idx];
    const t = shard.tests[0];
    const pkgDir = path.join(harnessRoot, `pkg_${shard.name}`);
    fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
    fs.mkdirSync(path.join(pkgDir, "tests"), { recursive: true });

    const auxList = t.auxBuilds ?? [];
    const depLines = [];
    const builtAuxDeps = [];

    for (let k = 0; k < auxList.length; k++) {
      const aux = auxList[k];
      const auxDirName = `aux_${k}`;
      const auxDir = path.join(pkgDir, auxDirName);
      fs.mkdirSync(path.join(auxDir, "src"), { recursive: true });

      const auxPkgName = `mires_aux_${idx}_${k}_${aux.crateName}`;
      const auxEd = aux.edition ?? "2015";
      const auxCargo = [
        "[package]",
        `name = "${auxPkgName}"`,
        'version = "0.1.0"',
        `edition = "${auxEd}"`,
        "",
        "[lib]",
        `name = "${aux.crateName}"`,
        'path = "src/lib.rs"',
        'crate-type = ["lib"]',
        "",
      ];
      if (builtAuxDeps.length > 0) {
        auxCargo.push("[dependencies]");
        for (const prev of builtAuxDeps) {
          auxCargo.push(`${prev.crateName} = { package = "${prev.pkgName}", path = "../${prev.dirName}" }`);
        }
        auxCargo.push("");
      }
      fs.writeFileSync(path.join(auxDir, "Cargo.toml"), auxCargo.join("\n"));

      const auxRaw = sources.get(aux.path).toString("utf8");
      const auxPrefix = /#!\[(?:deny|forbid)\b/.test(auxRaw) ? "" : "#![allow(warnings)]\n";
      fs.writeFileSync(path.join(auxDir, "src", "lib.rs"), `${auxPrefix}${auxRaw}`);

      depLines.push(`${aux.crateName} = { package = "${auxPkgName}", path = "${auxDirName}" }`);
      builtAuxDeps.push({ crateName: aux.crateName, pkgName: auxPkgName, dirName: auxDirName });
    }

    const cargoLines = [
      "[workspace]",
      "",
      "[package]",
      `name = "mires_oracle_${shard.name}"`,
      'version = "0.1.0"',
      `edition = "${shard.edition}"`,
      "autotests = false",
      "",
    ];
    if (depLines.length > 0) {
      cargoLines.push("[dependencies]");
      cargoLines.push(...depLines);
      cargoLines.push("");
    }
    const pf = shard.parsedFlags ?? {};
    const profileSettings = [];
    if (pf.optLevel !== null && pf.optLevel !== undefined) {
      const optVal = /^[0-3]$/.test(pf.optLevel) ? pf.optLevel : `"${pf.optLevel}"`;
      profileSettings.push(`opt-level = ${optVal}`);
    }
    if (pf.overflowChecks !== null && pf.overflowChecks !== undefined) {
      profileSettings.push(`overflow-checks = ${pf.overflowChecks ? "true" : "false"}`);
    }
    if (pf.debugAssertions !== null && pf.debugAssertions !== undefined) {
      profileSettings.push(`debug-assertions = ${pf.debugAssertions ? "true" : "false"}`);
    }
    if (profileSettings.length > 0) {
      cargoLines.push("[profile.dev]");
      cargoLines.push(...profileSettings);
      cargoLines.push("");
      cargoLines.push("[profile.release]");
      cargoLines.push(...profileSettings);
      cargoLines.push("");
    }

    cargoLines.push("[[test]]");
    cargoLines.push(`name = "${shard.name}"`);
    cargoLines.push(`path = "tests/${shard.name}.rs"`);
    cargoLines.push("");

    const relFile = path.join(pkgDir, "tests", `${shard.name}.rs`);
    const rawSrc = sources.get(t.path).toString("utf8");
    fs.writeFileSync(relFile, renderSoloTestSource(t, rawSrc));

    const manifestPath = path.join(pkgDir, "Cargo.toml");
    fs.writeFileSync(manifestPath, cargoLines.join("\n"));
    fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");
    manifestByShard.set(shard.name, manifestPath);
  }

  return manifestByShard;
}

function parseCargoMiresOutput(output) {
  const binaries = [];
  const summaryRe =
    /test result:\s+(ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;\s+(\d+)\s+measured;\s+(\d+)\s+filtered out/g;
  for (const m of output.matchAll(summaryRe)) {
    binaries.push({
      status: m[1],
      passed: Number(m[2]),
      failed: Number(m[3]),
      ignored: Number(m[4]),
      measured: Number(m[5]),
      filteredOut: Number(m[6]),
    });
  }

  const diffMatch = output.match(
    /Differential check (PASSED|FAILED)(?: \(\+ stdout parity\))?: (\d+)\/(\d+) tests matched native rustc \((\d+) passed, (\d+) failed, (\d+) ignored\)/,
  );
  const diffFailedMatch = output.match(/differential check FAILED \((\d+) mismatch\(es\)\)/);

  const failedTests = [];
  for (const m of output.matchAll(/^test\s+([^\s]+)\s+\.\.\.\s+FAILED\b/gm)) {
    failedTests.push(m[1]);
  }
  const mismatches = [];
  for (const m of output.matchAll(/^\s+([^\s]+::[^\s]+:\s+(?:native=|stdout mismatch)[^\n]*)$/gm)) {
    mismatches.push(m[1].trim());
  }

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
    passed,
    failed,
    ignored,
    diffMatched,
    diffTotal,
    failedTests: [...new Set(failedTests)],
    mismatches,
  };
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

function parseMiresLibtestOutput(stdout) {
  const outcomes = new Map();
  const testStdout = new Map();
  let inTestBody = false;
  const pending = [];
  for (const rawLine of stdout.split("\n")) {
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
  return { outcomes, testStdout };
}

function parseRefLibtestOutput(stdout) {
  const outcomes = new Map();
  const shouldPanicIgnored = new Set();
  const testStdout = new Map();
  let state = "running"; // "running" | "outputs" | "summary"
  let activeName = null;
  const activeLines = [];
  let pendingTrappedTest = null;

  const lines = stdout.split("\n");
  for (const rawLine of lines) {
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
  return { outcomes, shouldPanicIgnored, testStdout, pendingTrappedTest };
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
    if (refLines[i] !== undefined) out.push(`    -ref  [${i + 1}]: ${refLines[i]}`);
    if (miresLines[i] !== undefined) out.push(`    +mires[${i + 1}]: ${miresLines[i]}`);
  }
  return out.join("\n");
}

function testUsesUnwind(srcPath, testName) {
  if (!srcPath || !fs.existsSync(srcPath)) return false;
  const src = fs.readFileSync(srcPath, "utf8");
  const modPart = testName.includes("::") ? testName.split("::")[0] : null;
  if (modPart) {
    const modStart = src.indexOf(`pub mod ${modPart} {`);
    if (modStart !== -1) {
      let depth = 0;
      let started = false;
      let end = src.length;
      for (let i = modStart; i < src.length; i++) {
        if (src[i] === "{") {
          depth++;
          started = true;
        } else if (src[i] === "}") {
          depth--;
          if (started && depth === 0) {
            end = i + 1;
            break;
          }
        }
      }
      const modBody = src.slice(modStart, end);
      return /\b(?:catch_unwind|resume_unwind|should_panic)\b|\/\/@\s*needs-unwind\b/.test(modBody);
    }
  }
  return /\b(?:catch_unwind|resume_unwind|should_panic)\b|\/\/@\s*needs-unwind\b/.test(src);
}

function execAsync(cmd, args, { cwd = REPO_ROOT, env, streamVerbose = false } = {}) {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, { cwd, env });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      const s = d.toString();
      stdout += s;
      if (streamVerbose) process.stdout.write(s);
    });
    child.stderr.on("data", (d) => {
      const s = d.toString();
      stderr += s;
      if (streamVerbose) process.stderr.write(s);
    });
    child.on("close", (code) => resolve({ code: code ?? 1, stdout, stderr }));
  });
}

async function runRefTargetShard({
  manifestPath,
  targetDir,
  profile,
  shard,
  refTarget,
  compareStdout,
  verbose,
}) {
  const triple = refTargetTriple(refTarget);
  const env = {
    ...process.env,
    CARGO_TERM_COLOR: "never",
    CARGO_NET_OFFLINE: "true",
    RUST_BACKTRACE: "0",
  };
  delete env.CARGO_INCREMENTAL;
  delete env.RUSTUP_TOOLCHAIN;
  delete env.RUSTC_WRAPPER;

  const buildArgs = [
    "test",
    "--no-run",
    ...(triple ? ["--target", triple] : []),
    "--manifest-path",
    manifestPath,
    "--target-dir",
    targetDir,
    "--test",
    shard.name,
    "--message-format=json-render-diagnostics",
  ];
  if (profile !== "dev") buildArgs.push("--release");

  const buildRes = await execAsync("cargo", buildArgs, { env, streamVerbose: false });
  if (buildRes.code !== 0) {
    return {
      ok: false,
      exitCode: buildRes.code,
      error: `cargo test --no-run${triple ? ` --target ${triple}` : ""} failed:\n${buildRes.stderr}`,
      outcomes: new Map(),
      shouldPanicIgnored: new Set(),
      wasiAbortedTests: new Set(),
      testStdout: new Map(),
      combined: `${buildRes.stdout}\n${buildRes.stderr}`,
    };
  }

  let exePath = null;
  let srcPath = null;
  for (const line of buildRes.stdout.split("\n")) {
    if (!line.trim().startsWith("{")) continue;
    try {
      const msg = JSON.parse(line);
      if (msg.reason === "compiler-artifact" && msg.profile?.test && msg.executable) {
        exePath = msg.executable;
        srcPath = msg.target?.src_path ?? null;
      }
    } catch {
      // ignore non-JSON lines
    }
  }
  if (!exePath) {
    return {
      ok: false,
      exitCode: 1,
      error: `No compiled ${triple} test executable found for shard ${shard.name}`,
      outcomes: new Map(),
      shouldPanicIgnored: new Set(),
      wasiAbortedTests: new Set(),
      testStdout: new Map(),
      combined: buildRes.stderr,
    };
  }

  const outcomes = new Map();
  const shouldPanicIgnored = new Set();
  const wasiAbortedTests = new Set();
  const testStdout = new Map();
  const skippedSoFar = [];
  let combined = "";
  let finalExitCode = 0;

  for (let attempt = 0; attempt <= shard.tests.length; attempt++) {
    const harnessArgs = ["--test-threads=1"];
    if (compareStdout) harnessArgs.push("--show-output");
    for (const s of skippedSoFar) {
      harnessArgs.push("--skip", s);
    }
    const runCmd = refTarget === "wasm32-wasip1" ? process.execPath : exePath;
    const runArgs =
      refTarget === "wasm32-wasip1" ? [WASI_RUNNER, exePath, ...harnessArgs] : harnessArgs;
    const runRes = await execAsync(runCmd, runArgs, { env, streamVerbose: verbose });
    combined += `${runRes.stdout}\n${runRes.stderr}`;
    const parsed = parseRefLibtestOutput(runRes.stdout);
    for (const [k, v] of parsed.outcomes) outcomes.set(k, v);
    for (const k of parsed.shouldPanicIgnored) shouldPanicIgnored.add(k);
    for (const [k, v] of parsed.testStdout) testStdout.set(k, v);
    finalExitCode = runRes.code;

    if (runRes.code === 0) {
      break;
    }
    const isWasiTrap =
      refTarget === "wasm32-wasip1" &&
      parsed.pendingTrappedTest &&
      /WebAssembly trap: unreachable/.test(runRes.stderr);
    if (isWasiTrap && !skippedSoFar.includes(parsed.pendingTrappedTest)) {
      const trapped = parsed.pendingTrappedTest;
      if (testUsesUnwind(srcPath, trapped)) {
        wasiAbortedTests.add(trapped);
        skippedSoFar.push(trapped);
        continue;
      }
    }
    break;
  }

  return {
    ok: finalExitCode === 0,
    exitCode: finalExitCode,
    outcomes,
    shouldPanicIgnored,
    wasiAbortedTests,
    testStdout,
    combined,
  };
}

function extractMiresFailureStdout(stdout, testId) {
  const lines = stripAnsi(stdout).split("\n");
  const marker = `---- ${testId} stdout ----`;
  const idx = lines.findIndex((l) => l.trim() === marker);
  if (idx === -1) return "";
  const out = [];
  for (let i = idx + 1; i < lines.length; i++) {
    const t = lines[i].trim();
    if (t === "failures:" || t.startsWith("test result: ") || /^---- .+ stdout ----$/.test(t)) {
      break;
    }
    out.push(lines[i].replace(/\r$/, ""));
  }
  while (out.length > 0 && out[out.length - 1] === "") out.pop();
  return out.join("\n");
}

function extractMiresRuntimeOutput(stdout, stderr) {
  const cleanOut = stripAnsi(stdout);
  const runIdx = cleanOut.search(/^running \d+ tests?$/m);
  const rtOut = runIdx >= 0 ? cleanOut.slice(runIdx) : cleanOut;

  const cleanErr = stripAnsi(stderr);
  const finMatches = [...cleanErr.matchAll(/^\s*Finished `[^`]+` profile.*$/gm)];
  let rtErr = cleanErr;
  if (finMatches.length > 0) {
    const last = finMatches[finMatches.length - 1];
    rtErr = cleanErr.slice(last.index + last[0].length);
  }
  // Remove cargo-mires summary line so it cannot mask or match runtime patterns.
  rtErr = rtErr.replace(/^error: test failed \([^\n]*\)\s*$/gm, "");
  return `${rtOut}\n${rtErr}`;
}

function extractPanicMessage(block, isMires) {
  if (!block) return null;
  const lines = block.split("\n");
  const hdrRe = isMires
    ? /^thread '[^']+' panicked(?: at .*)?:$/
    : /^thread '[^']+'(?:\s+\(\d+\))? panicked at .+:$/;
  const start = lines.findIndex((l) => hdrRe.test(l));
  if (start === -1) return null;
  const msg = [];
  for (let i = start + 1; i < lines.length; i++) {
    if (
      /^note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace$/.test(
        lines[i],
      ) ||
      lines[i] === "stack backtrace:"
    ) {
      break;
    }
    msg.push(lines[i]);
  }
  while (msg.length > 0 && msg[msg.length - 1] === "") msg.pop();
  return msg.join("\n");
}

async function runFailShard({
  cargoMires,
  miresRoot,
  manifestPath,
  targetDir,
  profile,
  witness,
  compareStdout,
  refTarget,
  shard,
  nativeOnly,
  verbose,
  env,
}) {
  const started = Date.now();
  const t = shard.tests[0];
  const mismatches = [];

  // 1. Run reference target (must compile cleanly and fail at runtime via Rust panic unwind).
  const refRes = await runRefTargetShard({
    manifestPath,
    targetDir: nativeOnly ? targetDir : `${targetDir}-ref-${refTarget}`,
    profile,
    shard,
    refTarget,
    compareStdout: true,
    verbose,
  });

  if (refRes.error) {
    mismatches.push(`reference build failed: ${refRes.error}`);
  }
  const isWasiRef = refTarget === "wasm32-wasip1";
  const refOutcome = refRes.outcomes.get(t.id);
  const refWasiTrapped =
    isWasiRef &&
    (refRes.wasiAbortedTests.has(t.id) ||
      /WebAssembly trap: unreachable/.test(refRes.combined));
  if (!refRes.error) {
    if (refRes.exitCode === 0) {
      mismatches.push(`${shard.name}::${t.id}: reference ${refTarget} exited 0 (expected run-fail panic)`);
    } else if (!isWasiRef && refOutcome !== "FAILED") {
      mismatches.push(`${shard.name}::${t.id}: reference ${refTarget} outcome=${refOutcome ?? "MISSING"} (expected FAILED)`);
    } else if (isWasiRef && refOutcome !== "FAILED" && !refWasiTrapped) {
      mismatches.push(`${shard.name}::${t.id}: reference wasm32-wasip1 did not panic/trap`);
    }
  }

  const refBlock = refRes.testStdout.get(t.id) ?? "";
  const refRuntimeCombined = `${refBlock}\n${refRes.combined}`;
  const nativePanicMsg = extractPanicMessage(refBlock, false);

  if (!isWasiRef && !refRes.error) {
    for (const pat of t.errorPatterns ?? []) {
      if (!refRuntimeCombined.includes(pat)) {
        mismatches.push(
          `${shard.name}::${t.id}: reference ${refTarget} output missing error-pattern ${JSON.stringify(pat)}`,
        );
      }
    }
  }

  if (nativeOnly) {
    const durationMs = Date.now() - started;
    const ok = mismatches.length === 0;
    if (!ok && !verbose) {
      process.stderr.write(`\n--- FAILURE LOG (run-fail): ${shard.name} [${profile}/${refTarget}] ---\n`);
      process.stderr.write(`Mismatches (${mismatches.length}):\n  ${mismatches.join("\n  ")}\n`);
      process.stderr.write((refRes.error ?? refRes.combined).slice(-2000));
      process.stderr.write(`\n--- END FAILURE LOG ---\n`);
    }
    return {
      shard: shard.name,
      edition: shard.edition,
      solo: true,
      mode: "run-fail",
      categories: [t.category],
      expected: 1,
      profile,
      ok,
      exitCode: ok ? 0 : 1,
      durationMs,
      passed: ok ? 1 : 0,
      failed: ok ? 0 : 1,
      ignored: 0,
      wasiAbortSkipped: 0,
      diffMatched: ok,
      diffTotal: 1,
      failedTests: ok ? [] : [t.id],
      mismatches,
      ...(ok ? {} : { errorTail: (mismatches.join("\n") || refRes.combined).slice(-2000) }),
    };
  }

  // 2. Compile & run Mires (default cargo-mires test uses --panic unwind --panic-fmt full).
  const miresArgs = [
    "mires",
    "test",
    "--manifest-path",
    manifestPath,
    "--target-dir",
    targetDir,
    "--mires-root",
    miresRoot,
    "--test",
    shard.name,
  ];
  if (profile !== "dev") miresArgs.push("--profile", profile);
  const miresEnv = { ...env, MIRES_WITNESS_CHECK: witness };
  const miresExec = await execAsync(cargoMires, miresArgs, {
    env: miresEnv,
    streamVerbose: verbose,
  });
  const miresParsed = parseMiresLibtestOutput(miresExec.stdout);
  const miresOutcome = miresParsed.outcomes.get(t.id);
  const miresBlock = extractMiresFailureStdout(miresExec.stdout, t.id);
  const miresRuntimeCombined = extractMiresRuntimeOutput(miresExec.stdout, miresExec.stderr);
  const miresPanicMsg = extractPanicMessage(miresBlock, true);

  // Distinguish compile/link failure from expected runtime panic exit.
  const miresCompiledAndRan = /running \d+ tests?/.test(stripAnsi(miresExec.stdout));
  if (!miresCompiledAndRan) {
    mismatches.push(`${shard.name}::${t.id}: Mires failed to compile or run (exit=${miresExec.code})`);
  } else {
    if (miresExec.code === 0) {
      mismatches.push(`${shard.name}::${t.id}: Mires exited 0 (expected non-zero run-fail panic)`);
    }
    if (miresOutcome !== "FAILED") {
      mismatches.push(`${shard.name}::${t.id}: Mires outcome=${miresOutcome ?? "MISSING"} (expected FAILED)`);
    }

    // Reject JS engine crashes and Mires runtime-guard aborts disguised as failures.
    if (
      /runtime error: mires:/.test(miresRuntimeCombined) ||
      /mires: entered unreachable code/.test(miresRuntimeCombined) ||
      /\b(?:TypeError|ReferenceError|RangeError|SyntaxError):/.test(miresRuntimeCombined)
    ) {
      mismatches.push(
        `${shard.name}::${t.id}: Mires hit a runtime abort or JS exception instead of Rust panic unwind`,
      );
    }
    const nativeDoublePanic = /panic in a destructor during cleanup/.test(refRuntimeCombined);
    const miresDoublePanic = /panic in a destructor during cleanup/.test(miresRuntimeCombined);
    if (miresDoublePanic && !nativeDoublePanic) {
      mismatches.push(`${shard.name}::${t.id}: Mires hit unexpected double-panic abort`);
    }

    // Verify Rust panic unwind & panic message parity.
    if (!isWasiRef && nativePanicMsg !== null) {
      if (miresPanicMsg === null) {
        mismatches.push(
          `${shard.name}::${t.id}: Mires missing default Rust panic output (native panicked with ${JSON.stringify(nativePanicMsg)})`,
        );
      } else if (miresPanicMsg !== nativePanicMsg) {
        mismatches.push(
          `${shard.name}::${t.id}: panic message mismatch:\n    -ref  : ${JSON.stringify(nativePanicMsg)}\n    +mires: ${JSON.stringify(miresPanicMsg)}`,
        );
      }
    }

    // Verify all upstream `//@ error-pattern:` directives appear in Mires runtime output.
    for (const pat of t.errorPatterns ?? []) {
      if (!miresRuntimeCombined.includes(pat)) {
        mismatches.push(
          `${shard.name}::${t.id}: Mires runtime output missing error-pattern ${JSON.stringify(pat)}`,
        );
      }
    }

    // Verify stdout emitted before panic (when compareStdout is enabled and native didn't mix stderr).
    if (compareStdout && !isWasiRef && nativePanicMsg !== null) {
      const miresPreStdout = miresParsed.testStdout.get(t.id) ?? "";
      const refPreStdout = stripNativePanicHook(refBlock);
      // Only compare if native did not capture eprintln! after panic (which goes to Mires stderr).
      if (miresPreStdout && !refPreStdout.includes(miresPreStdout)) {
        mismatches.push(
          `${shard.name}::${t.id}: pre-panic stdout mismatch:\n${formatStdoutDiff(refPreStdout, miresPreStdout)}`,
        );
      }
    }
  }

  const durationMs = Date.now() - started;
  const ok = mismatches.length === 0;
  const combined = `${miresExec.stdout}\n${miresExec.stderr}\n${refRes.combined}`;
  if (!ok && !verbose) {
    process.stderr.write(`\n--- FAILURE LOG (run-fail): ${shard.name} [${profile}/${refTarget}] ---\n`);
    process.stderr.write(`Mismatches (${mismatches.length}):\n  ${mismatches.join("\n  ")}\n`);
    process.stderr.write(combined.slice(-3000));
    process.stderr.write(`\n--- END FAILURE LOG ---\n`);
  }

  return {
    shard: shard.name,
    edition: shard.edition,
    solo: true,
    mode: "run-fail",
    categories: [t.category],
    expected: 1,
    profile,
    ok,
    exitCode: ok ? 0 : 1,
    durationMs,
    passed: ok ? 1 : 0,
    failed: ok ? 0 : 1,
    ignored: 0,
    wasiAbortSkipped: 0,
    diffMatched: ok,
    diffTotal: 1,
    failedTests: ok ? [] : [t.id],
    mismatches,
    ...(ok ? {} : { errorTail: (mismatches.join("\n") || combined).slice(-2000) }),
  };
}

async function runShard({
  cargoMires,
  miresRoot,
  manifestPath,
  targetDir,
  profile,
  witness,
  compareStdout,
  refTarget,
  shard,
  nativeOnly,
  verbose,
}) {
  const started = Date.now();
  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  env.CARGO_NET_OFFLINE = "true";
  env.RUST_BACKTRACE = "0";

  if (shard.mode === "run-fail") {
    return runFailShard({
      cargoMires,
      miresRoot,
      manifestPath,
      targetDir,
      profile,
      witness,
      compareStdout,
      refTarget,
      shard,
      nativeOnly,
      verbose,
      env,
    });
  }

  if (nativeOnly && refTarget !== "native") {
    const refRes = await runRefTargetShard({
      manifestPath,
      targetDir,
      profile,
      shard,
      refTarget,
      compareStdout,
      verbose,
    });
    const durationMs = Date.now() - started;
    let passed = 0;
    let failed = 0;
    let ignored = 0;
    for (const o of refRes.outcomes.values()) {
      if (o === "ok") passed++;
      else if (o === "FAILED") failed++;
      else if (o === "ignored") ignored++;
    }
    const wasiAbortSkipped = refRes.shouldPanicIgnored.size + refRes.wasiAbortedTests.size;
    const expected = shard.tests.length;
    const ok = refRes.ok && failed === 0 && passed + wasiAbortSkipped === expected;
    if (!ok && !verbose) {
      process.stderr.write(`\n--- FAILURE LOG: ${shard.name} [${profile}/${refTarget}] ---\n`);
      process.stderr.write(refRes.error ?? refRes.combined);
      process.stderr.write(`\n--- END FAILURE LOG ---\n`);
    }
    return {
      shard: shard.name,
      edition: shard.edition,
      solo: shard.solo,
      categories: [...new Set(shard.tests.map((t) => t.category))].sort(),
      expected,
      profile,
      ok,
      exitCode: refRes.exitCode,
      durationMs,
      passed,
      failed,
      ignored,
      wasiAbortSkipped,
      diffMatched: true,
      diffTotal: expected,
      failedTests: [],
      mismatches: [],
      ...(ok ? {} : { errorTail: (refRes.error ?? refRes.combined).slice(-2000) }),
    };
  }

  if (!nativeOnly && (refTarget !== "native" || compareStdout)) {
    // 1. Run Mires (without --diff)
    const miresArgs = [
      "mires",
      "test",
      "--manifest-path",
      manifestPath,
      "--target-dir",
      targetDir,
      "--mires-root",
      miresRoot,
      "--test",
      shard.name,
    ];
    if (profile !== "dev") miresArgs.push("--profile", profile);
    const miresEnv = { ...env, MIRES_WITNESS_CHECK: witness };
    const miresExec = await execAsync(cargoMires, miresArgs, {
      env: miresEnv,
      streamVerbose: verbose,
    });
    const miresParsed = parseMiresLibtestOutput(miresExec.stdout);

    // 2. Run reference target (native, wasm32-wasip1, or i686)
    const refRes = await runRefTargetShard({
      manifestPath,
      targetDir: `${targetDir}-ref-${refTarget}`,
      profile,
      shard,
      refTarget,
      compareStdout,
      verbose,
    });

    const durationMs = Date.now() - started;
    const mismatches = [];
    const failedTests = [];
    let passed = 0;
    let failed = 0;
    let ignored = 0;
    let wasiAbortSkipped = 0;

    for (const [name, miresOutcome] of miresParsed.outcomes) {
      if (miresOutcome === "ok") passed++;
      else if (miresOutcome === "FAILED") {
        failed++;
        failedTests.push(name);
      } else if (miresOutcome === "ignored") ignored++;

      if (refTarget === "wasm32-wasip1" && refRes.shouldPanicIgnored.has(name)) {
        if (miresOutcome === "ok") {
          wasiAbortSkipped++;
        } else {
          mismatches.push(`${shard.name}::${name}: wasi_should_panic=ignored vs mires=${miresOutcome}`);
        }
        continue;
      }
      if (refTarget === "wasm32-wasip1" && refRes.wasiAbortedTests.has(name)) {
        if (miresOutcome === "ok") {
          wasiAbortSkipped++;
        } else {
          mismatches.push(`${shard.name}::${name}: wasi_unwind_abort vs mires=${miresOutcome}`);
        }
        continue;
      }

      const refOutcome = refRes.outcomes.get(name);
      if (!refOutcome) {
        mismatches.push(`${shard.name}::${name}: ${refTarget}=MISSING vs mires=${miresOutcome}`);
      } else if (refOutcome !== miresOutcome) {
        mismatches.push(`${shard.name}::${name}: ${refTarget}=${refOutcome} vs mires=${miresOutcome}`);
      } else if (compareStdout && miresOutcome === "ok") {
        const rawRefOut = refRes.testStdout.get(name) ?? "";
        const miresOut = miresParsed.testStdout.get(name) ?? "";
        const refOut = rawRefOut === miresOut ? rawRefOut : stripNativePanicHook(rawRefOut);
        if (refOut !== miresOut) {
          mismatches.push(
            `${shard.name}::${name}: stdout mismatch:\n${formatStdoutDiff(refOut, miresOut)}`,
          );
        }
      }
    }

    for (const [name, refOutcome] of refRes.outcomes) {
      if (!miresParsed.outcomes.has(name)) {
        mismatches.push(`${shard.name}::${name}: ${refTarget}=${refOutcome} vs mires=MISSING`);
      }
    }

    if (!refRes.ok && refRes.error) {
      mismatches.push(refRes.error);
    }

    const expected = shard.tests.length;
    const diffMatched = mismatches.length === 0 && refRes.ok;
    const ok =
      miresExec.code === 0 &&
      failed === 0 &&
      diffMatched &&
      passed === expected;

    const combined = `${miresExec.stdout}\n${miresExec.stderr}\n${refRes.combined}`;
    if (!ok && !verbose) {
      process.stderr.write(`\n--- FAILURE LOG: ${shard.name} [${profile}/${refTarget}] ---\n`);
      if (mismatches.length > 0) {
        process.stderr.write(`Mismatches (${mismatches.length}):\n  ${mismatches.join("\n  ")}\n`);
      }
      process.stderr.write(combined.slice(-3000));
      process.stderr.write(`\n--- END FAILURE LOG ---\n`);
    }

    return {
      shard: shard.name,
      edition: shard.edition,
      solo: shard.solo,
      categories: [...new Set(shard.tests.map((t) => t.category))].sort(),
      expected,
      profile,
      ok,
      exitCode: ok ? 0 : miresExec.code || refRes.exitCode || 1,
      durationMs,
      passed,
      failed,
      ignored,
      wasiAbortSkipped,
      diffMatched,
      diffTotal: miresParsed.outcomes.size,
      failedTests: [...new Set(failedTests)],
      mismatches,
      ...(ok ? {} : { errorTail: (mismatches.join("\n") || combined).slice(-2000) }),
    };
  }

  // Native reference target path (`cargo test` or `cargo-mires test --diff [--compare-stdout]`)
  let cmd;
  let args;
  if (nativeOnly) {
    cmd = "cargo";
    args = [
      "test",
      "--manifest-path",
      manifestPath,
      "--target-dir",
      targetDir,
      "--test",
      shard.name,
    ];
    if (profile !== "dev") {
      args.push("--release");
    }
  } else {
    cmd = cargoMires;
    args = [
      "mires",
      "test",
      "--diff",
      ...(compareStdout ? ["--compare-stdout"] : []),
      "--manifest-path",
      manifestPath,
      "--target-dir",
      targetDir,
      "--mires-root",
      miresRoot,
      "--test",
      shard.name,
    ];
    if (profile !== "dev") {
      args.push("--profile", profile);
    }
    env.MIRES_WITNESS_CHECK = witness;
  }

  const execRes = await execAsync(cmd, args, { env, streamVerbose: verbose });
  const durationMs = Date.now() - started;
  const combined = `${execRes.stdout}\n${execRes.stderr}`;
  const parsed = parseCargoMiresOutput(combined);
  const expected = shard.tests.length;
  const ok = nativeOnly
    ? execRes.code === 0 && parsed.failed === 0 && parsed.passed === expected
    : execRes.code === 0 &&
      parsed.failed === 0 &&
      parsed.diffMatched &&
      parsed.passed === expected;

  if (!ok && !verbose) {
    process.stderr.write(`\n--- FAILURE LOG: ${shard.name} [${profile}] ---\n`);
    if (execRes.stdout) process.stderr.write(execRes.stdout);
    if (execRes.stderr) process.stderr.write(execRes.stderr);
    process.stderr.write(`--- END FAILURE LOG ---\n`);
  }

  return {
    shard: shard.name,
    edition: shard.edition,
    solo: shard.solo,
    categories: [...new Set(shard.tests.map((t) => t.category))].sort(),
    expected,
    profile,
    ok,
    exitCode: execRes.code,
    durationMs,
    wasiAbortSkipped: 0,
    ...parsed,
    ...(ok ? {} : { errorTail: combined.slice(-2000) }),
  };
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires Upstream `rustc/tests/ui` & `miri/tests/pass` Differential Scorecard");
  lines.push("");
  lines.push(
    `- **Upstream**: \`rust-lang/rust@${receipt.rustcCommit.slice(0, 12)}\` (\`${receipt.rustcToolchain}\`) | **Tier**: \`${receipt.tier}\` | **Profiles**: ${receipt.profiles.map((p) => `\`${p}\``).join(", ")} | **Ref Target**: \`${receipt.refTarget}\` | **Stdout Parity**: \`${receipt.compareStdout ? "on" : "off"}\` | **Witness**: \`${receipt.witnessCheck}\` | **Mires Commit**: \`${receipt.gitSha}\``,
  );
  const auxSummary =
    receipt.totals.auxBuildTests || receipt.totals.runFailTests
      ? `, ${receipt.totals.auxBuildTests} \`aux-build\` + ${receipt.totals.runFailTests} \`run-fail\``
      : "";
  lines.push(
    `- **Overall**: ${receipt.allPassed ? "**PASS (100% differential parity)**" : "**FAIL**"} — **${receipt.totals.passed} passed**, ${receipt.totals.failed} failed, ${receipt.totals.ignored} ignored across **${receipt.totals.uniqueTests} unmodified upstream tests** (${receipt.totals.rustcUiTests} \`tests/ui\` + ${receipt.totals.miriPassTests} \`miri/tests/pass\`${auxSummary}, ${receipt.totals.shards} shards, ${receipt.totals.skippedTests} manifest skips / ${receipt.totals.discoveredBugs} discovered bugs, wall time ${formatDuration(receipt.totals.durationMs)})`,
  );
  lines.push("");
  lines.push("## Profile Summary");
  lines.push("");
  lines.push("| Profile | Shards | Status | Passed | Failed | Ignored | Cumulative Time |");
  lines.push("|---|---:|---|---:|---:|---:|---:|");
  for (const prof of receipt.profiles) {
    const pruns = receipt.runs.filter((r) => r.profile === prof);
    const profOk = pruns.every((r) => r.ok);
    const passed = pruns.reduce((s, r) => s + r.passed, 0);
    const failed = pruns.reduce((s, r) => s + r.failed, 0);
    const ignored = pruns.reduce((s, r) => s + r.ignored, 0);
    const cumMs = pruns.reduce((s, r) => s + r.durationMs, 0);
    lines.push(
      `| \`${prof}\` | ${pruns.length} | ${profOk ? "PASS" : "FAIL"} | ${passed} | ${failed} | ${ignored} | ${formatDuration(cumMs)} |`,
    );
  }
  lines.push("");
  lines.push("## Category Coverage");
  lines.push("");
  lines.push("| Category | Source | Selected Tests |");
  lines.push("|---|---|---:|");
  for (const [cat, info] of Object.entries(receipt.categoryBreakdown).sort(([a], [b]) =>
    a.localeCompare(b),
  )) {
    lines.push(`| \`${cat}\` | \`${info.source}\` | ${info.count} |`);
  }
  lines.push("");
  return lines.join("\n");
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!opts.nativeOnly && !fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Pass --mires-root <path> / --cargo-mires <path> or build cargo-mires first.`,
    );
  }

  const manifest = JSON.parse(fs.readFileSync(opts.manifestPath, "utf8"));
  let selectedTests =
    opts.tier === "fast"
      ? manifest.tests.filter((t) => t.tier === "fast")
      : [...manifest.tests];

  if (opts.only) {
    const knownCategories = new Set(manifest.tests.map((t) => t.category));
    const knownSources = new Set(manifest.tests.map((t) => t.source));
    const filters = opts.only;
    selectedTests = selectedTests.filter((t) =>
      filters.some((f) => {
        if (f === "aux-build") return Boolean(t.auxBuilds && t.auxBuilds.length > 0);
        if (f === "run-fail") return t.mode === "run-fail";
        if (knownCategories.has(f)) return t.category === f;
        if (knownSources.has(f)) return t.source === f;
        return t.id === f || t.path === f || t.path.includes(f);
      }),
    );
  }

  if (selectedTests.length === 0) {
    throw new Error("No upstream tests selected to run.");
  }

  const sources = await ensureCachedSources(manifest, selectedTests, opts.cacheDir);
  const shards = buildShards(selectedTests, opts.shardSize);

  fs.mkdirSync(opts.outDir, { recursive: true });
  const workRoot = path.join(REPO_ROOT, "target", "oracle-work", "rustc-ui-upstream-work");
  fs.mkdirSync(workRoot, { recursive: true });
  const manifestByShard = materializeHarness(workRoot, shards, sources);

  const rustcUiCount = selectedTests.filter((t) => t.source === "rustc-ui").length;
  const miriPassCount = selectedTests.filter((t) => t.source === "miri-pass").length;
  const auxBuildCount = selectedTests.filter((t) => t.auxBuilds && t.auxBuilds.length > 0).length;
  const runFailCount = selectedTests.filter((t) => t.mode === "run-fail").length;

  console.log(
    `==> Mires Upstream rustc-ui & miri-pass Differential Oracle (tier=${opts.tier}, tests=${selectedTests.length} [${rustcUiCount} tests/ui + ${miriPassCount} miri/pass; ${auxBuildCount} aux-build, ${runFailCount} run-fail], shards=${shards.length}, profiles=${opts.profiles.join(",")}, ref=${opts.refTarget}, compare-stdout=${opts.compareStdout ? "on" : "off"}, witness=${opts.witness}, jobs=${opts.jobs}${opts.nativeOnly ? ", NATIVE-ONLY" : ""})`,
  );

  const overallStart = Date.now();
  const runs = [];

  for (const profile of opts.profiles) {
    console.log(`\n==> Profile [${profile}] (${shards.length} shard(s))`);

    // Warm up the lightest shard on worker 0 so cargo-mires ensures the sysroot
    // for this profile once before parallel workers fan out.
    const sorted = [...shards].sort((a, b) => a.tests.length - b.tests.length);
    const warmupShard = sorted[0];
    const remaining = sorted.slice(1).reverse(); // Longest-Processing-Time-First

    const logResult = (r) => {
      const tag = r.ok ? "PASS" : "FAIL";
      const diffStr = opts.nativeOnly ? opts.refTarget : r.diffMatched ? "OK" : "MISMATCH";
      const wasiNote = r.wasiAbortSkipped ? `, wasi-abort-skip=${r.wasiAbortSkipped}` : "";
      console.log(
        `  [${profile}] ${tag.padEnd(4)} ${r.shard.padEnd(36)} ${String(r.passed).padStart(3)}/${String(r.expected).padEnd(3)} passed, ${r.failed} failed (diff=${diffStr}${wasiNote}, ${formatDuration(r.durationMs)})`,
      );
    };

    const firstRes = await runShard({
      cargoMires: opts.cargoMires,
      miresRoot: opts.miresRoot,
      manifestPath: manifestByShard.get(warmupShard.name),
      targetDir: path.join(workRoot, `target-${profile}-w0`),
      profile,
      witness: opts.witness,
      compareStdout: opts.compareStdout,
      refTarget: opts.refTarget,
      shard: warmupShard,
      nativeOnly: opts.nativeOnly,
      verbose: opts.verbose,
    });
    logResult(firstRes);
    runs.push(firstRes);

    const workerCount = Math.min(opts.jobs, Math.max(1, remaining.length));
    let nextIdx = 0;
    const workerFn = async (workerId) => {
      const targetDir = path.join(workRoot, `target-${profile}-w${workerId}`);
      while (nextIdx < remaining.length) {
        const shard = remaining[nextIdx++];
        const r = await runShard({
          cargoMires: opts.cargoMires,
          miresRoot: opts.miresRoot,
          manifestPath: manifestByShard.get(shard.name),
          targetDir,
          profile,
          witness: opts.witness,
          compareStdout: opts.compareStdout,
          refTarget: opts.refTarget,
          shard,
          nativeOnly: opts.nativeOnly,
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

  runs.sort((a, b) => {
    const pCmp = opts.profiles.indexOf(a.profile) - opts.profiles.indexOf(b.profile);
    if (pCmp !== 0) return pCmp;
    return a.shard.localeCompare(b.shard);
  });

  const categoryBreakdown = {};
  for (const t of selectedTests) {
    if (!categoryBreakdown[t.category]) {
      categoryBreakdown[t.category] = { source: t.source, count: 0 };
    }
    categoryBreakdown[t.category].count++;
  }

  const allPassed = runs.every((r) => r.ok);
  const receipt = {
    schemaVersion: 1,
    timestamp: new Date().toISOString(),
    rustcCommit: manifest.rustcCommit,
    rustcToolchain: manifest.rustcToolchain,
    tier: opts.tier,
    profiles: opts.profiles,
    refTarget: opts.refTarget,
    compareStdout: opts.compareStdout,
    witnessCheck: opts.witness,
    nativeOnly: opts.nativeOnly,
    gitSha: getGitSha(),
    rustcVersion: getRustcVersion(),
    nodeVersion: process.version,
    allPassed,
    totals: {
      uniqueTests: selectedTests.length,
      rustcUiTests: rustcUiCount,
      miriPassTests: miriPassCount,
      auxBuildTests: auxBuildCount,
      runFailTests: runFailCount,
      shards: shards.length,
      runs: runs.length,
      passed: runs.reduce((s, r) => s + r.passed, 0),
      failed: runs.reduce((s, r) => s + r.failed, 0),
      ignored: runs.reduce((s, r) => s + r.ignored, 0),
      wasiAbortSkipped: runs.reduce((s, r) => s + (r.wasiAbortSkipped ?? 0), 0),
      skippedTests: Object.keys(manifest.skippedTests ?? {}).length,
      discoveredBugs: (manifest.discoveredBugs ?? []).length,
      durationMs: Date.now() - overallStart,
    },
    categoryBreakdown,
    runs,
  };

  const receiptPath = path.join(opts.outDir, "rustc-ui-upstream-receipt.json");
  const scorecardPath = path.join(opts.outDir, "rustc-ui-upstream-scorecard.md");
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
    `rustc-ui-upstream runner error: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
