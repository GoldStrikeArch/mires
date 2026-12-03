#!/usr/bin/env node
// Upstream `rustc/tests/ui` & `miri/tests/pass` Differential Oracle Runner for Mires.
//
// Ingests pinned, 100% unmodified safe-Rust upstream tests from `rust-lang/rust`
// (commit dc3f85158a955a87a6e4363af1fbe9cf2d063cce, matching nightly-2026-07-27),
// caches files under `target/oracle-work/rustc-ui-upstream-cache/` with strict
// SHA-256 verification, bundles compatible tests into Cargo `--test` shards by
// edition, and executes `cargo mires test --diff` with `RCGJS_WITNESS_CHECK=1`.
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

function parseArgs(argv) {
  let tier = "fast";
  let only = null;
  let profiles = null;
  let witness = process.env.RCGJS_WITNESS_CHECK ?? "1";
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
  --witness <0|1>            Set RCGJS_WITNESS_CHECK (default: 1)
  --jobs <N>                 Max concurrent shard workers per profile (default: ${jobs})
  --shard-size <N>           Tests bundled per shard binary (default: ${shardSize})
  --mires-root <path>        Mires checkout/bundle root (default: $MIRES_ROOT or repo root)
  --cargo-mires <path>       Path to cargo-mires binary (default: <mires-root>/target/release/cargo-mires)
  --cache-dir <path>         Upstream source cache dir (default: target/oracle-work/rustc-ui-upstream-cache)
  --out-dir <path>           Output directory (default: build/oracle)
  --manifest <path>          Manifest JSON path (default: oracle/rustc-ui-upstream/manifest.json)
  --native-only              Run native 'cargo test' only (for curation validation)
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

  for (const t of selectedTests) {
    // 1. Check flat file cache (populated by raw HTTPS downloads).
    const flatPath = path.join(filesRoot, t.path);
    if (fs.existsSync(flatPath)) {
      const buf = fs.readFileSync(flatPath);
      if (!t.sha256 || sha256Hex(buf) === t.sha256) {
        sources.set(t.path, buf);
        continue;
      }
    }
    // 2. Check sparse git checkout directly in cacheDir.
    const repoPath = path.join(cacheDir, t.path);
    if (fs.existsSync(repoPath)) {
      const buf = fs.readFileSync(repoPath);
      if (!t.sha256 || sha256Hex(buf) === t.sha256) {
        sources.set(t.path, buf);
        continue;
      }
    }
    toFetch.push(t);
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

function buildShards(selectedTests, shardSize) {
  const shards = [];
  const soloTests = selectedTests.filter((t) => t.solo);
  const bundleTests = selectedTests.filter((t) => !t.solo);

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
        tests: chunk,
      });
    }
  }

  // Solo tests (crate:: paths, crate-only attributes, set_hook, line!/file! assertions).
  for (let i = 0; i < soloTests.length; i++) {
    const t = soloTests[i];
    const ed = t.edition ?? "2015";
    const safeShort = t.id.slice(0, 48).replace(/_+$/, "");
    const name = `solo_ed${ed}_${String(i + 1).padStart(3, "0")}_${safeShort}`;
    shards.push({
      name,
      edition: ed,
      solo: true,
      tests: [t],
    });
  }

  return shards;
}

function materializeHarness(workRoot, shards, sources) {
  const harnessRoot = path.join(workRoot, "harness");
  fs.rmSync(harnessRoot, { recursive: true, force: true });
  fs.mkdirSync(harnessRoot, { recursive: true });

  // Group shards by edition into separate standalone Cargo packages so every
  // test runs with its exact upstream edition and zero Cargo deprecation warnings.
  const shardsByEdition = new Map();
  for (const shard of shards) {
    if (!shardsByEdition.has(shard.edition)) shardsByEdition.set(shard.edition, []);
    shardsByEdition.get(shard.edition).push(shard);
  }

  const manifestByEdition = new Map();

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
        const hasDenyOrLoc =
          /#!\[(?:deny|forbid)\b/.test(rawSrc) || /\b(?:line!|file!)\b/.test(rawSrc);
        const prefix = hasDenyOrLoc ? "" : "#![allow(warnings)]\n";
        const invoke = t.mainReturnsResult
          ? `self::main().expect("upstream main returned Err");`
          : `self::main();`;
        const content = `${prefix}${rawSrc}\n\n#[test]\nfn ${t.id}() {\n    ${invoke}\n}\n`;
        fs.writeFileSync(relFile, content);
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
    manifestByEdition.set(ed, manifestPath);
  }

  return manifestByEdition;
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
    /Differential check (PASSED|FAILED): (\d+)\/(\d+) tests matched native rustc \((\d+) passed, (\d+) failed, (\d+) ignored\)/,
  );
  const diffFailedMatch = output.match(/differential check FAILED \((\d+) mismatch\(es\)\)/);

  const failedTests = [];
  for (const m of output.matchAll(/^test\s+([^\s]+)\s+\.\.\.\s+FAILED\b/gm)) {
    failedTests.push(m[1]);
  }
  const mismatches = [];
  for (const m of output.matchAll(/^\s+([^\s]+::[^\s]+:\s+native=[^\n]+)$/gm)) {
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

function runShard({
  cargoMires,
  miresRoot,
  manifestPath,
  targetDir,
  profile,
  witness,
  shard,
  nativeOnly,
  verbose,
}) {
  return new Promise((resolve) => {
    let cmd;
    let args;
    const env = { ...process.env };
    delete env.CARGO_INCREMENTAL;
    env.CARGO_NET_OFFLINE = "true";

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
      env.RCGJS_WITNESS_CHECK = witness;
    }

    const started = Date.now();
    const child = spawn(cmd, args, { cwd: REPO_ROOT, env });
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
      const expected = shard.tests.length;
      const ok = nativeOnly
        ? code === 0 && parsed.failed === 0 && parsed.passed === expected
        : code === 0 &&
          parsed.failed === 0 &&
          parsed.diffMatched &&
          parsed.passed === expected;

      if (!ok && !verbose) {
        process.stderr.write(`\n--- FAILURE LOG: ${shard.name} [${profile}] ---\n`);
        if (stdout) process.stderr.write(stdout);
        if (stderr) process.stderr.write(stderr);
        process.stderr.write(`--- END FAILURE LOG ---\n`);
      }

      resolve({
        shard: shard.name,
        edition: shard.edition,
        solo: shard.solo,
        categories: [...new Set(shard.tests.map((t) => t.category))].sort(),
        expected,
        profile,
        ok,
        exitCode: code ?? 1,
        durationMs,
        ...parsed,
        ...(ok ? {} : { errorTail: combined.slice(-2000) }),
      });
    });
  });
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires Upstream `rustc/tests/ui` & `miri/tests/pass` Differential Scorecard");
  lines.push("");
  lines.push(
    `- **Upstream**: \`rust-lang/rust@${receipt.rustcCommit.slice(0, 12)}\` (\`${receipt.rustcToolchain}\`) | **Tier**: \`${receipt.tier}\` | **Profiles**: ${receipt.profiles.map((p) => `\`${p}\``).join(", ")} | **Witness**: \`${receipt.witnessCheck}\` | **Mires Commit**: \`${receipt.gitSha}\``,
  );
  lines.push(
    `- **Overall**: ${receipt.allPassed ? "**PASS (100% differential parity)**" : "**FAIL**"} — **${receipt.totals.passed} passed**, ${receipt.totals.failed} failed, ${receipt.totals.ignored} ignored across **${receipt.totals.uniqueTests} unmodified upstream tests** (${receipt.totals.rustcUiTests} \`tests/ui\` + ${receipt.totals.miriPassTests} \`miri/tests/pass\`, ${receipt.totals.shards} shards, ${receipt.totals.skippedTests} manifest skips / ${receipt.totals.discoveredBugs} discovered bugs, wall time ${formatDuration(receipt.totals.durationMs)})`,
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
  const manifestByEdition = materializeHarness(workRoot, shards, sources);

  const rustcUiCount = selectedTests.filter((t) => t.source === "rustc-ui").length;
  const miriPassCount = selectedTests.filter((t) => t.source === "miri-pass").length;

  console.log(
    `==> Mires Upstream rustc-ui & miri-pass Differential Oracle (tier=${opts.tier}, tests=${selectedTests.length} [${rustcUiCount} tests/ui + ${miriPassCount} miri/pass], shards=${shards.length}, profiles=${opts.profiles.join(",")}, witness=${opts.witness}, jobs=${opts.jobs}${opts.nativeOnly ? ", NATIVE-ONLY" : ""})`,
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
      const diffStr = opts.nativeOnly ? "native" : r.diffMatched ? "OK" : "MISMATCH";
      console.log(
        `  [${profile}] ${tag.padEnd(4)} ${r.shard.padEnd(36)} ${String(r.passed).padStart(3)}/${String(r.expected).padEnd(3)} passed, ${r.failed} failed (diff=${diffStr}, ${formatDuration(r.durationMs)})`,
      );
    };

    const firstRes = await runShard({
      cargoMires: opts.cargoMires,
      miresRoot: opts.miresRoot,
      manifestPath: manifestByEdition.get(warmupShard.edition),
      targetDir: path.join(workRoot, `target-${profile}-w0`),
      profile,
      witness: opts.witness,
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
          manifestPath: manifestByEdition.get(shard.edition),
          targetDir,
          profile,
          witness: opts.witness,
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
      shards: shards.length,
      runs: runs.length,
      passed: runs.reduce((s, r) => s + r.passed, 0),
      failed: runs.reduce((s, r) => s + r.failed, 0),
      ignored: runs.reduce((s, r) => s + r.ignored, 0),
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
