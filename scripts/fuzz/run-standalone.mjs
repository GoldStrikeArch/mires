#!/usr/bin/env node
// Standalone combinatorial differential fuzzer runner.
//
// For each seed, generates a tiny single-focus standalone crate via `scripts/fuzz/gen-standalone.mjs`,
// runs the dual native oracle (`rustc -O` == `rustc debug`), compares against `dev`, `release-speed`,
// `release-size`, `release-speed-mir-inline` (`RUSTFLAGS=-Zinline-mir=yes`), and `release-speed-unwind`
// (`--panic unwind --panic-fmt full`), verifies fast-tier activation telemetry, and auto-shrinks any
// mismatch via `scripts/fuzz/shrink.mjs` (optionally saving permanent regressions into
// `oracle/standalone-diff/cases/`).
//
// Usage:
//   node scripts/fuzz/run-standalone.mjs <count> [options]
//
// Options:
//   --seed <N>            Starting seed (default: 0)
//   --profiles <csv>      Profiles to check (default: dev,release-speed,release-size,release-speed-mir-inline,release-speed-unwind)
//   -j, --jobs <N>        Parallel worker slots (default: min(4, cpus))
//   --verify-tiers        Collect MIRES_EXPLAIN_REPR=1 on release-speed and assert key tiers fire
//   --no-shrink           Disable auto-shrinking on mismatch
//   --shrink-budget <N>   Max shrinker evaluations (default: 80)
//   --save-cases          Copy shrunk repros into oracle/standalone-diff/cases/fuzz_s<seed>.rs
//   --keep                Keep build/fuzz-standalone/<seed>/ even for passing seeds

import { execFile } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..", "..");
const genScript = path.join(here, "gen-standalone.mjs");
const shrinkScript = path.join(here, "shrink.mjs");
const casesDir = path.join(repoRoot, "oracle", "standalone-diff", "cases");
const cargoMires = path.join(
  repoRoot,
  "target",
  "release",
  process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires"
);

const DEFAULT_PROFILES = [
  "dev",
  "release-speed",
  "release-size",
  "release-speed-mir-inline",
  "release-speed-unwind",
];

const argv = process.argv.slice(2);
let count = 30;
let startSeed = 0;
let profiles = [...DEFAULT_PROFILES];
let jobs = Math.min(4, Math.max(1, os.cpus().length > 2 ? 4 : 1));
let verifyTiers = false;
let doShrink = true;
let shrinkBudget = 80;
let saveCases = false;
let keep = false;

let positionalConsumed = false;
for (let i = 0; i < argv.length; i += 1) {
  const a = argv[i];
  if (!positionalConsumed && /^\d+$/.test(a)) {
    count = Number.parseInt(a, 10);
    positionalConsumed = true;
  } else if (a === "--seed" && i + 1 < argv.length) {
    startSeed = Number.parseInt(argv[++i], 10);
  } else if (a === "--profiles" && i + 1 < argv.length) {
    profiles = argv[++i]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if ((a === "-j" || a === "--jobs") && i + 1 < argv.length) {
    jobs = Number.parseInt(argv[++i], 10);
  } else if (a === "--verify-tiers") {
    verifyTiers = true;
  } else if (a === "--no-shrink") {
    doShrink = false;
  } else if (a === "--shrink-budget" && i + 1 < argv.length) {
    shrinkBudget = Number.parseInt(argv[++i], 10);
  } else if (a === "--save-cases") {
    saveCases = true;
  } else if (a === "--keep") {
    keep = true;
  } else if (a === "-h" || a === "--help") {
    console.log(
      "Usage: node scripts/fuzz/run-standalone.mjs [<count>] [--seed N] [--profiles csv] [-j N] [--verify-tiers] [--no-shrink] [--shrink-budget N] [--save-cases] [--keep]"
    );
    process.exit(0);
  } else {
    console.error(`run-standalone.mjs: unknown argument: ${a}`);
    process.exit(2);
  }
}

if (!existsSync(cargoMires)) {
  console.error(`missing ${cargoMires}; build the toolchain first (bash scripts/build.sh --locked)`);
  process.exit(1);
}

const baseEnv = { ...process.env, MIRES_DAEMON_DISABLE: "1", CARGO_BUILD_JOBS: "2" };
delete baseEnv.CARGO_INCREMENTAL;

function execAsync(cmd, args, cwd, extraEnv, timeoutMs = 45000) {
  const mergedEnv = extraEnv ? { ...baseEnv, ...extraEnv } : baseEnv;
  return new Promise((resolve) => {
    execFile(
      cmd,
      args,
      { cwd, env: mergedEnv, maxBuffer: 1 << 26, timeout: timeoutMs },
      (err, stdout, stderr) => {
        resolve({
          ok: !err,
          killed: Boolean(err && err.killed),
          stdout: (stdout || "").trim(),
          stderr: stderr || "",
        });
      }
    );
  });
}

function profileSpec(prof, caseNeedsUnwind) {
  switch (prof) {
    case "dev":
      return {
        cargoProfile: "dev",
        panicMode: caseNeedsUnwind ? "unwind" : null,
        mirInline: false,
        targetTag: caseNeedsUnwind ? "dev-unwind" : "dev",
      };
    case "release-fast":
      return {
        cargoProfile: "release-fast",
        panicMode: caseNeedsUnwind ? "unwind" : null,
        mirInline: false,
        targetTag: caseNeedsUnwind ? "release-fast-unwind" : "release-fast",
      };
    case "release-size":
      return {
        cargoProfile: "release-size",
        panicMode: caseNeedsUnwind ? "unwind" : null,
        mirInline: false,
        targetTag: caseNeedsUnwind ? "release-size-unwind" : "release-size",
      };
    case "release-speed":
      return {
        cargoProfile: "release-speed",
        panicMode: caseNeedsUnwind ? "unwind" : null,
        mirInline: false,
        targetTag: caseNeedsUnwind ? "release-speed-unwind" : "release-speed",
      };
    case "release-speed-mir-inline":
      return {
        cargoProfile: "release-speed",
        panicMode: caseNeedsUnwind ? "unwind" : null,
        mirInline: true,
        targetTag: caseNeedsUnwind ? "rs-mir-inline-unwind" : "rs-mir-inline",
      };
    case "release-speed-unwind":
      return {
        cargoProfile: "release-speed",
        panicMode: "unwind",
        mirInline: false,
        targetTag: "release-speed-unwind",
      };
    default:
      throw new Error(`unknown profile: ${prof}`);
  }
}

async function runDualNative(code, dir) {
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "native.rs"), `${code}\nfn main() { show(); }\n`);
  const optBin = path.join(dir, process.platform === "win32" ? "native-opt.exe" : "native-opt");
  const dbgBin = path.join(dir, process.platform === "win32" ? "native-dbg.exe" : "native-dbg");
  const [optBuild, dbgBuild] = await Promise.all([
    execAsync("rustc", ["--edition=2021", "-O", "-Awarnings", "-o", optBin, "native.rs"], dir),
    execAsync("rustc", ["--edition=2021", "-Awarnings", "-o", dbgBin, "native.rs"], dir),
  ]);
  if (!optBuild.ok) {
    return { status: "compile-error", detail: `rustc -O failed:\n${optBuild.stderr.slice(-500)}` };
  }
  if (!dbgBuild.ok) {
    return { status: "compile-error", detail: `rustc debug failed:\n${dbgBuild.stderr.slice(-500)}` };
  }
  const [optRun, dbgRun] = await Promise.all([
    execAsync(optBin, [], dir),
    execAsync(dbgBin, [], dir),
  ]);
  if (!optRun.ok || !dbgRun.ok) {
    return {
      status: "oracle-error",
      detail: `native failed (opt.ok=${optRun.ok}, dbg.ok=${dbgRun.ok}): ${(optRun.stderr || dbgRun.stderr).slice(-300)}`,
    };
  }
  if (optRun.stdout !== dbgRun.stdout) {
    return {
      status: "oracle-diverge",
      detail: `native -O (${JSON.stringify(optRun.stdout)}) != native debug (${JSON.stringify(dbgRun.stdout)})`,
    };
  }
  return { status: "ok", stdout: optRun.stdout };
}

async function runMiresProfile(code, prof, caseNeedsUnwind, dir, targetRoot, slot, collectRepr) {
  const spec = profileSpec(prof, caseNeedsUnwind);
  const srcDir = path.join(dir, "src");
  const outDir = path.join(dir, "out");
  mkdirSync(srcDir, { recursive: true });
  writeFileSync(
    path.join(dir, "Cargo.toml"),
    `[package]
name = "case"
version = "0.1.0"
edition = "2021"

[workspace]

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = ${JSON.stringify(path.join(repoRoot, "mires"))} }
`
  );
  copyFileSync(path.join(repoRoot, "rust-toolchain.toml"), path.join(dir, "rust-toolchain.toml"));
  copyFileSync(path.join(repoRoot, "Cargo.lock"), path.join(dir, "Cargo.lock"));
  writeFileSync(
    path.join(srcDir, "lib.rs"),
    `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`
  );

  const buildArgs = [
    "build",
    "--profile",
    spec.cargoProfile,
    "--no-dev-esm",
    "--out-dir",
    outDir,
    "--target-dir",
    path.join(targetRoot, `slot-${slot}-${spec.targetTag}`),
    "--mires-root",
    repoRoot,
  ];
  if (spec.panicMode) {
    buildArgs.push("--panic", spec.panicMode, "--panic-fmt", "full");
  }
  const extraEnv = {};
  if (collectRepr) extraEnv.MIRES_EXPLAIN_REPR = "1";
  if (spec.mirInline) extraEnv.RUSTFLAGS = "-Zinline-mir=yes";

  const built = await execAsync(
    cargoMires,
    buildArgs,
    dir,
    Object.keys(extraEnv).length > 0 ? extraEnv : undefined,
    90000
  );
  if (!built.ok) {
    return { status: "compile-error", detail: built.stderr.slice(-500), reprLines: "" };
  }

  const reprLines = collectRepr
    ? built.stderr
        .split("\n")
        .filter((l) => /^\[(?:repr(?:\.decision)?|rc_cell(?:\.rc)?)\]/.test(l.trim()))
        .join("\n")
    : "";

  const modUrl = pathToFileURL(path.join(outDir, "case.mjs")).href;
  const js = await execAsync(
    process.execPath,
    ["--input-type=module", "-e", `(await import(${JSON.stringify(modUrl)})).run_case()`],
    dir
  );
  if (!js.ok) {
    const errLine =
      (js.stderr.match(/^.*Error.*$/m) ?? [js.stderr.trim().split("\n").pop() ?? "crash"])[0];
    return { status: "crash", detail: errLine.slice(0, 200), reprLines };
  }
  return { status: "ok", stdout: js.stdout, reprLines };
}

function recordTierHits(reprLines, tierHits) {
  if (!reprLines) return;
  if (/rcfree=[1-9]\d*/.test(reprLines)) tierHits.rcfree += 1;
  if (/rc_counted=[1-9]\d*/.test(reprLines)) tierHits.rc_counted += 1;
  if (/nstr=true/.test(reprLines)) tierHits.nstr += 1;
  if (/host_str="part\([1-9]\d*\)"/.test(reprLines) || /host_str="whole"/.test(reprLines)) {
    tierHits.host_utf16 += 1;
  }
  if (/nvec=true/.test(reprLines)) tierHits.nvec += 1;
  if (/soa_types=[1-9]\d*/.test(reprLines)) tierHits.soa_vec += 1;
  if (/chosen=native-map-tier1/.test(reprLines)) tierHits.tier1_map += 1;
  if (/null_niche=[1-9]\d*/.test(reprLines)) tierHits.null_niche += 1;
  if (/sentinel_niche=[1-9]\d*/.test(reprLines)) tierHits.sentinel_niche += 1;
  if (/w2=Active/.test(reprLines)) tierHits.world2 += 1;
}

async function shrinkMismatch(seedDir, origPath, failingProf, caseNeedsUnwind, devAgreed, targetRoot, slot) {
  const shrunkPath = path.join(seedDir, "shrunk.rs");
  const predScript = path.join(seedDir, "pred.mjs");
  // Self-contained predicate script invoked by shrink.mjs.
  writeFileSync(
    predScript,
    `#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [mode, file] = process.argv.slice(2);
const code = readFileSync(file, "utf8");
const tmp = mkdtempSync(path.join(os.tmpdir(), "mires-st-shrink-"));
const env = { ...process.env, MIRES_DAEMON_DISABLE: "1", CARGO_BUILD_JOBS: "2" };
delete env.CARGO_INCREMENTAL;
const cargoMires = ${JSON.stringify(cargoMires)};
const repoRoot = ${JSON.stringify(repoRoot)};
const targetRoot = ${JSON.stringify(targetRoot)};
const slot = ${slot};
const failingProf = ${JSON.stringify(failingProf)};
const caseNeedsUnwind = ${JSON.stringify(caseNeedsUnwind)};

function runMires(prof) {
  const dir = path.join(tmp, prof);
  mkdirSync(path.join(dir, "src"), { recursive: true });
  writeFileSync(path.join(dir, "Cargo.toml"), \`[package]\\nname = "case"\\nversion = "0.1.0"\\nedition = "2021"\\n[workspace]\\n[lib]\\ncrate-type = ["cdylib", "rlib"]\\n[dependencies]\\nmires = { path = \${JSON.stringify(path.join(repoRoot, "mires"))} }\\n\`);
  copyFileSync(path.join(repoRoot, "rust-toolchain.toml"), path.join(dir, "rust-toolchain.toml"));
  copyFileSync(path.join(repoRoot, "Cargo.lock"), path.join(dir, "Cargo.lock"));
  writeFileSync(path.join(dir, "src", "lib.rs"), code + '\\n#[mires::js_export(name = "run_case")]\\npub fn run_case() { show(); }\\n');
  const isMir = prof === "release-speed-mir-inline";
  const isUnw = prof === "release-speed-unwind" || caseNeedsUnwind;
  const cProf = isMir || prof === "release-speed-unwind" ? "release-speed" : prof;
  const args = ["build", "--profile", cProf, "--no-dev-esm", "--out-dir", path.join(dir, "out"), "--target-dir", path.join(targetRoot, "shrink-" + slot + "-" + prof), "--mires-root", repoRoot];
  if (isUnw) args.push("--panic", "unwind", "--panic-fmt", "full");
  const e = isMir ? { ...env, RUSTFLAGS: "-Zinline-mir=yes" } : env;
  try {
    execFileSync(cargoMires, args, { cwd: dir, env: e, stdio: "pipe", timeout: 60000 });
  } catch {
    return { kind: "compile-err" };
  }
  const modUrl = pathToFileURL(path.join(dir, "out", "case.mjs")).href;
  try {
    const out = execFileSync(process.execPath, ["--input-type=module", "-e", \`(await import(\${JSON.stringify(modUrl)})).run_case()\`], { cwd: dir, env, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 15000 });
    return { kind: "ok", out: out.trim() };
  } catch {
    return { kind: "crash" };
  }
}

function runNative() {
  const dir = path.join(tmp, "native");
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "native.rs"), code + "\\nfn main() { show(); }\\n");
  try {
    execFileSync("rustc", ["--edition=2021", "-O", "-Awarnings", "-o", path.join(dir, "opt"), "native.rs"], { cwd: dir, stdio: "pipe", timeout: 30000 });
    execFileSync("rustc", ["--edition=2021", "-Awarnings", "-o", path.join(dir, "dbg"), "native.rs"], { cwd: dir, stdio: "pipe", timeout: 30000 });
    const o1 = execFileSync(path.join(dir, "opt"), [], { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 15000 }).trim();
    const o2 = execFileSync(path.join(dir, "dbg"), [], { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 15000 }).trim();
    if (o1 !== o2) return { kind: "compile-err" };
    return { kind: "ok", out: o1 };
  } catch {
    return { kind: "compile-err" };
  }
}

try {
  const ref = mode === "fast" ? runMires("dev") : runNative();
  if (ref.kind !== "ok") process.exit(2);
  const got = runMires(failingProf);
  if (got.kind === "compile-err") process.exit(2);
  const diverges = got.kind !== "ok" || got.out !== ref.out;
  process.exit(diverges ? 0 : 1);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
`
  );

  const shrinkArgs = [shrinkScript, origPath, shrunkPath, "--budget", String(shrinkBudget), "--quiet"];
  if (devAgreed && failingProf !== "dev") {
    shrinkArgs.push(
      "--fast-cmd",
      `${JSON.stringify(process.execPath)} ${JSON.stringify(predScript)} fast {file}`,
      "--verify-cmd",
      `${JSON.stringify(process.execPath)} ${JSON.stringify(predScript)} verify {file}`
    );
  } else {
    shrinkArgs.push(
      "--cmd",
      `${JSON.stringify(process.execPath)} ${JSON.stringify(predScript)} verify {file}`
    );
  }
  const res = await execAsync(process.execPath, shrinkArgs, seedDir, undefined, 180000);
  if (existsSync(shrunkPath)) {
    return { shrunkPath, summary: res.stdout || "shrunk" };
  }
  return { shrunkPath: origPath, summary: `shrink skipped (${res.stderr.slice(0, 120)})` };
}

// Pre-warm needed sysroots sequentially before spawning parallel workers.
async function prewarmSysroots() {
  const combos = new Set();
  for (const p of profiles) {
    const base = profileSpec(p, false);
    combos.add(`${base.cargoProfile}|${base.panicMode ?? "abort"}`);
    const unw = profileSpec(p, true);
    combos.add(`${unw.cargoProfile}|${unw.panicMode ?? "unwind"}`);
  }
  for (const combo of combos) {
    const [prof, panic] = combo.split("|");
    const args = [
      "sysroot",
      "--profile",
      prof,
      "--panic",
      panic,
      "--panic-fmt",
      panic === "unwind" ? "full" : "minimal",
      "--mires-root",
      repoRoot,
    ];
    const res = await execAsync(cargoMires, args, repoRoot, undefined, 180000);
    if (!res.ok) {
      throw new Error(`sysroot prewarm failed (${combo}):\n${res.stderr.slice(-500)}`);
    }
  }
}

const workRoot = path.join(repoRoot, "build", "fuzz-standalone");
mkdirSync(workRoot, { recursive: true });
const targetRoot = mkdtempSync(path.join(os.tmpdir(), "mires-fuzz-standalone-target-"));

const tierHits = {
  rcfree: 0,
  rc_counted: 0,
  nstr: 0,
  host_utf16: 0,
  nvec: 0,
  soa_vec: 0,
  tier1_map: 0,
  null_niche: 0,
  sentinel_niche: 0,
  world2: 0,
};

let agreed = 0;
let mismatched = 0;
let rejected = 0;
const failures = [];
const startMs = Date.now();

try {
  await prewarmSysroots();
  console.log(
    `==> standalone combinatorial fuzz: seeds ${startSeed}..${startSeed + count - 1} (${count} seeds), profiles=[${profiles.join(",")}], jobs=${jobs}, verifyTiers=${verifyTiers}`
  );

  const queue = Array.from({ length: count }, (_, idx) => startSeed + idx);

  async function worker(slot) {
    for (let seed; (seed = queue.shift()) !== undefined; ) {
      const seedDir = path.join(workRoot, `s${seed}`);
      rmSync(seedDir, { recursive: true, force: true });
      mkdirSync(seedDir, { recursive: true });

      const gen = await execAsync(process.execPath, [genScript, String(seed)], repoRoot);
      if (!gen.ok) {
        rejected += 1;
        failures.push(`seed ${seed}: generator error: ${gen.stderr}`);
        console.error(`  REJECT  s${seed} generator error`);
        continue;
      }
      const code = gen.stdout;
      const origPath = path.join(seedDir, "prog.rs");
      writeFileSync(origPath, code);
      const axesLine = (code.match(/^\/\/ Axes:\s*(.+)$/m) ?? ["", "?"])[1];
      const caseNeedsUnwind = /^\/\/ panic:\s*unwind/m.test(code);

      const native = await runDualNative(code, path.join(seedDir, "native"));
      if (native.status !== "ok") {
        rejected += 1;
        failures.push(`seed ${seed} (${axesLine}): ${native.status}: ${native.detail}`);
        console.error(`  REJECT  s${seed} (${axesLine}) ${native.status}`);
        continue;
      }

      let devAgreed = false;
      let firstMismatch = null;
      let compileErr = null;
      for (const prof of profiles) {
        // Avoid duplicating release-speed and release-speed-unwind when the case itself already uses unwind.
        if (prof === "release-speed-unwind" && caseNeedsUnwind && profiles.includes("release-speed")) {
          continue;
        }
        const collectRepr = verifyTiers && prof === "release-speed";
        const res = await runMiresProfile(
          code,
          prof,
          caseNeedsUnwind,
          path.join(seedDir, prof),
          targetRoot,
          slot,
          collectRepr
        );
        if (collectRepr && res.reprLines) {
          recordTierHits(res.reprLines, tierHits);
        }
        if (res.status === "compile-error") {
          compileErr = `${prof}: ${res.detail}`;
          break;
        }
        if (res.status !== "ok" || res.stdout !== native.stdout) {
          if (!firstMismatch) {
            firstMismatch = {
              prof,
              detail:
                res.status === "ok"
                  ? `native=${JSON.stringify(native.stdout)} mires=${JSON.stringify(res.stdout)}`
                  : `${res.status}: ${res.detail}`,
            };
          }
        } else if (prof === "dev") {
          devAgreed = true;
        }
      }

      if (compileErr) {
        rejected += 1;
        failures.push(`seed ${seed} (${axesLine}): mires compile error: ${compileErr}`);
        console.error(`  REJECT  s${seed} (${axesLine}) compile error`);
      } else if (firstMismatch) {
        mismatched += 1;
        let shrunkNote = "";
        if (doShrink) {
          const shrunk = await shrinkMismatch(
            seedDir,
            origPath,
            firstMismatch.prof,
            caseNeedsUnwind,
            devAgreed,
            targetRoot,
            slot
          );
          shrunkNote = ` [${shrunk.summary}]`;
          if (saveCases && existsSync(shrunk.shrunkPath)) {
            const dest = path.join(casesDir, `fuzz_s${seed}.rs`);
            copyFileSync(shrunk.shrunkPath, dest);
            shrunkNote += ` -> saved ${path.relative(repoRoot, dest)}`;
          }
        }
        const msg = `seed ${seed} (${axesLine}) [${firstMismatch.prof}]: ${firstMismatch.detail}${shrunkNote}`;
        failures.push(msg);
        console.error(`  MISMATCH ${msg}`);
      } else {
        agreed += 1;
        console.log(`  PASS    s${String(seed).padStart(4, "0")}  (${axesLine})`);
        if (!keep) rmSync(seedDir, { recursive: true, force: true });
      }
    }
  }

  await Promise.all(Array.from({ length: jobs }, (_, slot) => worker(slot)));

  const secs = ((Date.now() - startMs) / 1000).toFixed(1);
  console.log(`\n================================================================`);
  console.log(`standalone-fuzz seeds ${startSeed}..${startSeed + count - 1} (${secs}s): ${agreed} agreed, ${mismatched} mismatched, ${rejected} rejected`);

  let tierOk = true;
  if (verifyTiers) {
    console.log("Tier activation telemetry (release-speed):");
    for (const [k, v] of Object.entries(tierHits)) {
      console.log(`  ${k.padEnd(16)} ${v}/${count}`);
    }
    const requiredTiers = ["rcfree", "rc_counted", "nstr", "nvec", "soa_vec", "tier1_map", "null_niche", "world2"];
    const missing = requiredTiers.filter((t) => tierHits[t] === 0);
    if (missing.length > 0) {
      tierOk = false;
      console.error(`TIER VERIFY FAILED: required tiers never fired: ${missing.join(", ")}`);
    } else {
      console.log(`TIER VERIFY OK: all required tiers [${requiredTiers.join(", ")}] fired!`);
    }
  }
  console.log(`================================================================`);

  if (failures.length > 0) {
    console.error("\nFailures:");
    for (const f of failures) console.error(`  - ${f}`);
  }
  if (mismatched > 0 || rejected > 0 || !tierOk) {
    process.exitCode = 1;
  }
} finally {
  rmSync(targetRoot, { recursive: true, force: true });
}
