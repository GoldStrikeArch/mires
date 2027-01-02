#!/usr/bin/env node
/**
 * Reproducible compile-time + emitted-size + Node runtime performance gate over
 * `chess-perft`, `fflate`, `zod`, and `acorn`.
 *
 * Uses a temporary `--target-dir` (never dirtying the repo), cleans leaf crate
 * fingerprints before measuring cold link time with
 * `MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_COST_PROFILE=1`, and
 * writes `build/oracle/arch-perf-gate.{json,md}`.
 *
 * Examples:
 *   node scripts/arch-perf-gate.mjs
 *   node scripts/arch-perf-gate.mjs --only chess-perft,fflate --save-baseline build/oracle/arch-baseline.json
 *   node scripts/arch-perf-gate.mjs --baseline build/oracle/arch-baseline.json --max-compile-regression-pct 10 --max-runtime-regression-pct 5
 */

import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import zlib from 'node:zlib';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const MATRIX_DIR = path.join(REPO_ROOT, 'experiments', 'library-matrix');

export const ALL_WORKLOADS = ['chess-perft', 'fflate', 'zod', 'acorn'];

function printHelp() {
  console.log(`Usage: node scripts/arch-perf-gate.mjs [options]

Measures cold link time (phase.link.total.ms, phase.lower.js_emit.ms,
phase.post_opt.hoist_props.ms), emitted JS size, and Node median runtime across
chess-perft, fflate, zod, and acorn.

Options:
  --only <csv>                         Subset of workloads (${ALL_WORKLOADS.join(',')})
  --profile <name>                     Compiler profile (default: release-speed)
  --samples <N>                        Timed runtime samples per case (default: 7)
  --warmup <N>                         Warmup iterations per case (default: 2)
  --baseline <json>                    Baseline JSON to compare against and enforce gates
  --save-baseline <json>               Save measured results as baseline JSON
  --max-compile-regression-pct <N>     Max cold-link regression % vs baseline (default: 10)
  --max-runtime-regression-pct <N>     Max Node median runtime regression % vs baseline (default: 5)
  --max-size-regression-pct <N>        Max emitted JS size regression % vs baseline (default: 5)
  --out-dir <dir>                      Output directory for receipts (default: build/oracle)
  --cargo-mires <path>                 Explicit cargo-mires binary path
  --mires-root <dir>                   Explicit mires toolchain root (default: inferred from --cargo-mires or repo root)
  -v, --verbose                        Stream build stderr/stdout
  -h, --help                           Show this help text
`);
}

function parseArgs(argv) {
  const opts = {
    only: [...ALL_WORKLOADS],
    profile: 'release-speed',
    samples: 7,
    warmup: 2,
    baseline: null,
    saveBaseline: null,
    maxCompileRegressionPct: 10,
    maxRuntimeRegressionPct: 5,
    maxSizeRegressionPct: 5,
    outDir: path.join(REPO_ROOT, 'build', 'oracle'),
    cargoMires: path.join(
      REPO_ROOT,
      'target',
      'release',
      process.platform === 'win32' ? 'cargo-mires.exe' : 'cargo-mires',
    ),
    miresRoot: null,
    verbose: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) {
        throw new Error(`missing value for ${arg}`);
      }
      return argv[++i];
    };
    if (arg === '-h' || arg === '--help') {
      opts.help = true;
    } else if (arg === '--only') {
      opts.only = next().split(',').map((s) => s.trim()).filter(Boolean);
    } else if (arg.startsWith('--only=')) {
      opts.only = arg.slice('--only='.length).split(',').map((s) => s.trim()).filter(Boolean);
    } else if (arg === '--profile') {
      opts.profile = next();
    } else if (arg.startsWith('--profile=')) {
      opts.profile = arg.slice('--profile='.length);
    } else if (arg === '--samples') {
      opts.samples = Number.parseInt(next(), 10);
    } else if (arg.startsWith('--samples=')) {
      opts.samples = Number.parseInt(arg.slice('--samples='.length), 10);
    } else if (arg === '--warmup') {
      opts.warmup = Number.parseInt(next(), 10);
    } else if (arg.startsWith('--warmup=')) {
      opts.warmup = Number.parseInt(arg.slice('--warmup='.length), 10);
    } else if (arg === '--baseline') {
      opts.baseline = path.resolve(next());
    } else if (arg.startsWith('--baseline=')) {
      opts.baseline = path.resolve(arg.slice('--baseline='.length));
    } else if (arg === '--save-baseline') {
      opts.saveBaseline = path.resolve(next());
    } else if (arg.startsWith('--save-baseline=')) {
      opts.saveBaseline = path.resolve(arg.slice('--save-baseline='.length));
    } else if (arg === '--max-compile-regression-pct') {
      opts.maxCompileRegressionPct = Number(next());
    } else if (arg.startsWith('--max-compile-regression-pct=')) {
      opts.maxCompileRegressionPct = Number(arg.slice('--max-compile-regression-pct='.length));
    } else if (arg === '--max-runtime-regression-pct') {
      opts.maxRuntimeRegressionPct = Number(next());
    } else if (arg.startsWith('--max-runtime-regression-pct=')) {
      opts.maxRuntimeRegressionPct = Number(arg.slice('--max-runtime-regression-pct='.length));
    } else if (arg === '--max-size-regression-pct') {
      opts.maxSizeRegressionPct = Number(next());
    } else if (arg.startsWith('--max-size-regression-pct=')) {
      opts.maxSizeRegressionPct = Number(arg.slice('--max-size-regression-pct='.length));
    } else if (arg === '--out-dir') {
      opts.outDir = path.resolve(next());
    } else if (arg.startsWith('--out-dir=')) {
      opts.outDir = path.resolve(arg.slice('--out-dir='.length));
    } else if (arg === '--cargo-mires') {
      opts.cargoMires = path.resolve(next());
    } else if (arg.startsWith('--cargo-mires=')) {
      opts.cargoMires = path.resolve(arg.slice('--cargo-mires='.length));
    } else if (arg === '--mires-root') {
      opts.miresRoot = path.resolve(next());
    } else if (arg.startsWith('--mires-root=')) {
      opts.miresRoot = path.resolve(arg.slice('--mires-root='.length));
    } else if (arg === '-v' || arg === '--verbose') {
      opts.verbose = true;
    } else {
      throw new Error(`unknown option: ${arg}`);
    }
  }

  for (const w of opts.only) {
    if (!ALL_WORKLOADS.includes(w)) {
      throw new Error(`unknown workload '${w}'; expected one of: ${ALL_WORKLOADS.join(', ')}`);
    }
  }
  if (opts.only.length === 0) {
    throw new Error('--only must select at least one workload');
  }
  if (!Number.isInteger(opts.samples) || opts.samples < 1) {
    throw new Error('--samples must be a positive integer');
  }
  if (!Number.isInteger(opts.warmup) || opts.warmup < 0) {
    throw new Error('--warmup must be a non-negative integer');
  }
  if (!opts.miresRoot) {
    const inferredRoot = path.resolve(path.dirname(opts.cargoMires), '..', '..');
    opts.miresRoot = existsSync(path.join(inferredRoot, 'mires', 'Cargo.toml'))
      ? inferredRoot
      : REPO_ROOT;
  }
  return opts;
}

function getGitSha(repoRoot = REPO_ROOT) {
  const res = spawnSync('git', ['rev-parse', '--short', 'HEAD'], {
    cwd: repoRoot,
    encoding: 'utf8',
  });
  return res.status === 0 ? res.stdout.trim() : 'unknown';
}

function parseCostProfile(stderr) {
  const metrics = {};
  for (const line of (stderr ?? '').split(/\r?\n/)) {
    const match = line.match(/^mires-cost-profile:\s+([^=\s]+)=(.+)$/);
    if (!match) continue;
    const key = match[1];
    const num = Number(match[2].trim());
    metrics[key] = Number.isFinite(num) ? num : match[2].trim();
  }
  return metrics;
}

/**
 * Removes leaf crate fingerprint and compiled artifacts inside a temp `--target-dir`
 * so the subsequent build performs a true cold leaf compile + link while keeping
 * already-built dependency `.rlib`s (`mires`, etc.) intact.
 */
function cleanLeafFingerprints(targetDir, crateName) {
  if (!existsSync(targetDir)) return;
  const snake = crateName.replaceAll('-', '_');
  const hyphen = crateName.replaceAll('_', '-');
  const matchesLeaf = (entryName) =>
    entryName === snake ||
    entryName === hyphen ||
    entryName.startsWith(`${snake}-`) ||
    entryName.startsWith(`${hyphen}-`) ||
    entryName.startsWith(`${snake}.`) ||
    entryName.startsWith(`${hyphen}.`) ||
    entryName.startsWith(`lib${snake}-`) ||
    entryName.startsWith(`lib${snake}.`);

  const stack = [targetDir];
  while (stack.length > 0) {
    const dir = stack.pop();
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === '.fingerprint' || entry.name === 'deps' || entry.name === 'build') {
          let sub;
          try {
            sub = readdirSync(full, { withFileTypes: true });
          } catch {
            continue;
          }
          for (const child of sub) {
            if (matchesLeaf(child.name)) {
              rmSync(path.join(full, child.name), { recursive: true, force: true });
            }
          }
        } else {
          stack.push(full);
        }
      } else if (matchesLeaf(entry.name)) {
        rmSync(full, { force: true });
      }
    }
  }
}

function stageWorkloadCrate(workload, workDir, miresRoot) {
  const crateDir = path.join(workDir, 'crates', workload);
  const srcDir = path.join(crateDir, 'src');
  mkdirSync(srcDir, { recursive: true });
  copyFileSync(path.join(miresRoot, 'rust-toolchain.toml'), path.join(crateDir, 'rust-toolchain.toml'));

  if (workload === 'chess-perft') {
    const crateName = 'gate_chess_perft';
    writeFileSync(
      path.join(crateDir, 'Cargo.toml'),
      `[package]
name = "${crateName}"
version = "0.1.0"
edition = "2021"
publish = false

[workspace]

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = ${JSON.stringify(path.join(miresRoot, 'mires'))} }
mires-oracle-chess-perft = { path = ${JSON.stringify(path.join(REPO_ROOT, 'oracle', 'chess-perft'))} }
`,
    );
    writeFileSync(
      path.join(srcDir, 'lib.rs'),
      `use mires::js_export;
use mires_oracle_chess_perft::perft::perft;
use mires_oracle_chess_perft::position::Position;

const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[js_export]
pub fn run_perft(depth: u32) -> f64 {
    let mut pos = Position::from_fen(STARTPOS).expect("valid startpos FEN");
    perft(&mut pos, depth, false).nodes as f64
}
`,
    );
    return {
      workload,
      crateName,
      manifestPath: path.join(crateDir, 'Cargo.toml'),
      panic: 'abort',
    };
  }

  const portDir = path.join(MATRIX_DIR, 'ports', workload, 'rust');
  const portJson = JSON.parse(readFileSync(path.join(portDir, 'port.json'), 'utf8'));
  const crateName = portJson.crateName || `matrix_${workload.replaceAll('-', '_')}`;
  const entryPath = path.join(portDir, portJson.entry || 'src/lib.rs');
  const extraDeps = Object.entries(portJson.dependencies || {})
    .map(([depName, spec]) => {
      if (typeof spec === 'string' && spec.startsWith('workspace:')) {
        const rel = spec.slice(10);
        const inMiresRoot = path.resolve(miresRoot, rel);
        const depPath = existsSync(inMiresRoot) ? inMiresRoot : path.resolve(REPO_ROOT, rel);
        return `${depName} = { path = ${JSON.stringify(depPath)} }`;
      }
      if (typeof spec === 'string' && spec.startsWith('{')) {
        return `${depName} = ${spec}`;
      }
      return `${depName} = ${JSON.stringify(spec)}`;
    })
    .join('\n');

  writeFileSync(
    path.join(crateDir, 'Cargo.toml'),
    `[package]
name = "${crateName}"
version = "0.0.0"
edition = "2021"
publish = false

[workspace]

[lib]
path = ${JSON.stringify(entryPath)}
crate-type = ["cdylib"]

[dependencies]
mires = { path = ${JSON.stringify(path.join(miresRoot, 'mires'))} }
${extraDeps}
`,
  );

  return {
    workload,
    crateName,
    manifestPath: path.join(crateDir, 'Cargo.toml'),
    panic: 'abort',
  };
}

function buildWorkloadMeasured(spec, opts, tmpTargetDir, outDir) {
  const ecmaTarget = opts.profile === 'release-size' ? '2018' : '2020';
  const commonArgs = [
    'build',
    '--manifest-path',
    spec.manifestPath,
    '--mires-root',
    opts.miresRoot,
    '--profile',
    opts.profile,
    '--panic',
    spec.panic,
    '--ecma-target',
    ecmaTarget,
    '--runtime',
    'inline',
    '--out-dir',
    outDir,
    '--no-dts',
    '--no-source-map',
    '--target-dir',
    tmpTargetDir,
  ];

  const baseEnv = {
    ...process.env,
    MIRES_DAEMON_DISABLE: '1',
    MIRES_CACHE_DISABLE: '1',
  };
  delete baseEnv.CARGO_INCREMENTAL;

  // Step 1: Pre-warm dependency crates (`mires`, etc.) in the isolated temp target-dir.
  const warmup = spawnSync(opts.cargoMires, commonArgs, {
    cwd: REPO_ROOT,
    env: baseEnv,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (warmup.status !== 0) {
    throw new Error(
      `warmup build failed for ${spec.workload} (exit ${warmup.status}):\n${warmup.stderr}`,
    );
  }

  // Step 2: Clean ONLY leaf crate fingerprints & output dir for a true cold leaf link.
  cleanLeafFingerprints(tmpTargetDir, spec.crateName);
  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });

  // Step 3: Measured cold link with `MIRES_COST_PROFILE=1`.
  const measuredEnv = {
    ...baseEnv,
    MIRES_COST_PROFILE: '1',
  };
  const started = process.hrtime.bigint();
  const build = spawnSync(opts.cargoMires, commonArgs, {
    cwd: REPO_ROOT,
    env: measuredEnv,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  const compileWallMs = Number(process.hrtime.bigint() - started) / 1e6;

  if (opts.verbose && build.stderr) {
    process.stderr.write(build.stderr);
  }
  if (build.status !== 0) {
    throw new Error(
      `cold-link build failed for ${spec.workload} (exit ${build.status}):\n${build.stderr}`,
    );
  }

  const mjsPath = path.join(outDir, `${spec.crateName}.mjs`);
  if (!existsSync(mjsPath)) {
    throw new Error(`missing emitted bundle for ${spec.workload}: ${mjsPath}`);
  }

  const costProfile = parseCostProfile(build.stderr);
  const rawBuf = readFileSync(mjsPath);
  const gzipBytes = zlib.gzipSync(rawBuf, { level: 9 }).length;
  const brotli11Bytes = zlib.brotliCompressSync(rawBuf, {
    params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 },
  }).length;

  return {
    mjsPath,
    compileWallMs: Number(compileWallMs.toFixed(2)),
    linkTotalMs: Number((costProfile['phase.link.total.ms'] ?? compileWallMs).toFixed(3)),
    jsEmitMs: Number((costProfile['phase.lower.js_emit.ms'] ?? 0).toFixed(3)),
    hoistPropsMs: Number((costProfile['phase.post_opt.hoist_props.ms'] ?? 0).toFixed(3)),
    rssKb: costProfile.rss_peak_kb ?? costProfile.rss_end_kb ?? null,
    sizeBytes: rawBuf.length,
    sizeKb: Number((rawBuf.length / 1024).toFixed(2)),
    gzipBytes,
    brotli11Bytes,
  };
}

function hydrateAcornIfNeeded() {
  const acornLibDir = path.join(MATRIX_DIR, 'libraries', 'acorn');
  const corpusPath = path.join(acornLibDir, 'corpus.json');
  const restrictedPath = path.join(acornLibDir, 'restricted', 'acorn.mjs');
  const prepareScript = path.join(acornLibDir, 'prepare.mjs');
  if (!existsSync(restrictedPath) && existsSync(prepareScript)) {
    const res = spawnSync(process.execPath, [prepareScript], {
      cwd: acornLibDir,
      encoding: 'utf8',
    });
    if (res.status !== 0 && !existsSync(corpusPath)) {
      throw new Error(`acorn prepare.mjs failed:\n${res.stderr}`);
    }
  }
  return corpusPath;
}

function runWorkloadRuntimeInChild(workload, mjsPath, opts, workDir) {
  const runnerPath = path.join(workDir, `bench_${workload}.mjs`);
  const payload = {
    workload,
    mjsUrl: pathToFileURL(mjsPath).href,
    matrixDir: MATRIX_DIR,
    samples: opts.samples,
    warmup: opts.warmup,
  };
  if (workload === 'acorn') {
    payload.corpusPath = hydrateAcornIfNeeded();
  } else if (workload === 'fflate' || workload === 'zod') {
    payload.corpusPath = path.join(MATRIX_DIR, 'libraries', workload, 'corpus.json');
  }

  const runnerCode = `
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';

const cfg = ${JSON.stringify(payload)};

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function measureCase(fn, verify) {
  for (let i = 0; i < cfg.warmup; i++) {
    verify(fn());
  }
  const times = [];
  for (let i = 0; i < cfg.samples; i++) {
    const t0 = performance.now();
    const out = fn();
    const elapsed = performance.now() - t0;
    verify(out);
    times.push(elapsed);
  }
  return {
    medianMs: Number(median(times).toFixed(3)),
    minMs: Number(Math.min(...times).toFixed(3)),
    maxMs: Number(Math.max(...times).toFixed(3)),
    samplesMs: times.map((v) => Number(v.toFixed(3))),
  };
}

function sha256Bytes(u8) {
  return createHash('sha256').update(u8).digest('hex');
}

const mod = await import(cfg.mjsUrl);
const cases = {};
let totalMedianMs = 0;

if (cfg.workload === 'chess-perft') {
  if (typeof mod.runPerft !== 'function' && typeof mod.run_perft !== 'function') {
    throw new Error('chess-perft bundle missing runPerft / run_perft export');
  }
  const runPerft = mod.runPerft ?? mod.run_perft;
  const stats = measureCase(
    () => runPerft(4),
    (nodes) => {
      if (nodes !== 197281) {
        throw new Error(\`chess-perft perft(4) mismatch: got \${nodes}, expected 197281\`);
      }
    },
  );
  cases['perft(4)'] = { ...stats, expected: 197281 };
  totalMedianMs = stats.medianMs;
} else if (cfg.workload === 'fflate') {
  const runFn = mod.matrixRun ?? mod.matrix_run;
  if (typeof runFn !== 'function') throw new Error('fflate bundle missing matrixRun export');
  const corpus = JSON.parse(readFileSync(cfg.corpusPath, 'utf8'));
  const targetIds = ['bench-compress', 'bench-decompress'];
  let refRun = null;
  const refPath = path.join(cfg.matrixDir, 'libraries', 'fflate', 'reference.mjs');
  if (existsSync(refPath)) {
    try {
      refRun = (await import(pathToFileURL(refPath).href)).run;
    } catch {}
  }
  for (const id of targetIds) {
    const entry = corpus.cases.find((c) => c.id === id);
    if (!entry) throw new Error(\`fflate corpus missing case \${id}\`);
    const refHash = refRun ? sha256Bytes(refRun(entry.input)) : null;
    const stats = measureCase(
      () => runFn(entry.input),
      (out) => {
        if (!(out instanceof Uint8Array) || out.length === 0) {
          throw new Error(\`fflate \${id}: expected non-empty Uint8Array\`);
        }
        if (refHash && sha256Bytes(out) !== refHash) {
          throw new Error(\`fflate \${id}: SHA-256 mismatch against reference.mjs\`);
        }
      },
    );
    cases[id] = stats;
    totalMedianMs += stats.medianMs;
  }
} else if (cfg.workload === 'zod') {
  const runFn = mod.matrixRun ?? mod.matrix_run;
  if (typeof runFn !== 'function') throw new Error('zod bundle missing matrixRun export');
  const corpus = JSON.parse(readFileSync(cfg.corpusPath, 'utf8'));
  const benchCases = corpus.cases.filter((c) => String(c.id).startsWith('bench-'));
  if (benchCases.length === 0) throw new Error('zod corpus has no bench-* cases');
  let refRun = null;
  const refPath = path.join(cfg.matrixDir, 'libraries', 'zod', 'reference.mjs');
  if (existsSync(refPath)) {
    try {
      refRun = (await import(pathToFileURL(refPath).href)).run;
    } catch {}
  }
  for (const entry of benchCases) {
    const expectedJson = refRun ? JSON.stringify(refRun(entry.input)) : null;
    const stats = measureCase(
      () => runFn(entry.input),
      (out) => {
        if (!out || typeof out.valid !== 'number' || typeof out.data !== 'number') {
          throw new Error(\`zod \${entry.id}: malformed summary output\`);
        }
        if (expectedJson && JSON.stringify(out) !== expectedJson) {
          throw new Error(\`zod \${entry.id}: output mismatch against reference.mjs\`);
        }
      },
    );
    cases[entry.id] = stats;
    totalMedianMs += stats.medianMs;
  }
} else if (cfg.workload === 'acorn') {
  const runFn = mod.matrixRun ?? mod.matrix_run;
  if (typeof runFn !== 'function') throw new Error('acorn bundle missing matrixRun export');
  const corpus = JSON.parse(readFileSync(cfg.corpusPath, 'utf8'));
  const entry = corpus.cases.find((c) => c.id === 'bench-large');
  if (!entry) throw new Error('acorn corpus missing bench-large');
  let refRun = null;
  const refPath = path.join(cfg.matrixDir, 'libraries', 'acorn', 'reference.mjs');
  if (existsSync(refPath)) {
    try {
      refRun = (await import(pathToFileURL(refPath).href)).run;
    } catch {}
  }
  const expectedJson = refRun ? JSON.stringify(refRun(entry.input)) : null;
  const stats = measureCase(
    () => runFn(entry.input),
    (out) => {
      if (!out || !Array.isArray(out.files) || out.files.length !== entry.input.sources.length) {
        throw new Error('acorn bench-large: malformed output');
      }
      for (const f of out.files) {
        if (!f.ok || !(f.nodes > 0)) {
          throw new Error(\`acorn bench-large: parse failed (\${JSON.stringify(f)})\`);
        }
      }
      if (expectedJson && JSON.stringify(out) !== expectedJson) {
        throw new Error('acorn bench-large: output mismatch against reference.mjs');
      }
    },
  );
  cases['bench-large'] = stats;
  totalMedianMs = stats.medianMs;
}

process.stdout.write(JSON.stringify({
  runtimeMs: Number(totalMedianMs.toFixed(3)),
  cases,
}));
`;
  writeFileSync(runnerPath, runnerCode, 'utf8');

  const run = spawnSync(process.execPath, [runnerPath], {
    cwd: REPO_ROOT,
    env: process.env,
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
    timeout: 300_000,
  });
  if (run.status !== 0) {
    throw new Error(
      `runtime benchmark failed for ${workload} (exit ${run.status}):\n${run.stderr || run.stdout}`,
    );
  }
  return JSON.parse(run.stdout);
}

function pctDelta(current, baseline) {
  if (!(baseline > 0)) return null;
  return Number((((current - baseline) / baseline) * 100).toFixed(2));
}

function fmtDelta(delta) {
  if (delta === null || delta === undefined) return '';
  return ` (${delta >= 0 ? '+' : ''}${delta.toFixed(1)}%)`;
}

function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`arch-perf-gate.mjs: ${err.message}`);
    process.exit(2);
  }
  if (opts.help) {
    printHelp();
    process.exit(0);
  }

  if (!existsSync(opts.cargoMires)) {
    console.error(
      `arch-perf-gate.mjs: missing ${opts.cargoMires}; run \`bash scripts/build.sh --locked\` first.`,
    );
    process.exit(1);
  }

  let baselineByName = null;
  if (opts.baseline) {
    if (!existsSync(opts.baseline)) {
      console.error(`arch-perf-gate.mjs: baseline file not found: ${opts.baseline}`);
      process.exit(2);
    }
    const baseData = JSON.parse(readFileSync(opts.baseline, 'utf8'));
    baselineByName = new Map((baseData.workloads ?? []).map((w) => [w.name, w]));
  }

  const workDir = mkdtempSync(path.join(os.tmpdir(), 'mires-arch-perf-gate-'));
  const tmpTargetDir = path.join(workDir, 'target');
  const results = [];
  const failures = [];

  try {
    console.error(
      `==> Mires Arch Perf Gate (${opts.only.join(', ')}, profile=${opts.profile}, warmup=${opts.warmup}, samples=${opts.samples})`,
    );

    for (const workload of opts.only) {
      console.error(`  [${workload}] staging & cold-linking...`);
      const spec = stageWorkloadCrate(workload, workDir, opts.miresRoot);
      const outDir = path.join(workDir, 'out', workload);
      const compile = buildWorkloadMeasured(spec, opts, tmpTargetDir, outDir);

      console.error(
        `  [${workload}] cold link=${compile.linkTotalMs}ms (js_emit=${compile.jsEmitMs}ms, hoist_props=${compile.hoistPropsMs}ms), size=${compile.sizeKb} KB; timing Node runtime...`,
      );
      const runtime = runWorkloadRuntimeInChild(workload, compile.mjsPath, opts, workDir);

      const base = baselineByName?.get(workload) ?? null;
      const deltas = base
        ? {
            linkTotalPct: pctDelta(compile.linkTotalMs, base.compile.linkTotalMs),
            runtimePct: pctDelta(runtime.runtimeMs, base.runtime.runtimeMs),
            sizePct: pctDelta(compile.sizeBytes, base.compile.sizeBytes),
          }
        : null;

      if (deltas) {
        if (deltas.linkTotalPct !== null && deltas.linkTotalPct > opts.maxCompileRegressionPct) {
          failures.push(
            `${workload}: cold link regressed ${deltas.linkTotalPct}% (${compile.linkTotalMs}ms vs ${base.compile.linkTotalMs}ms, max +${opts.maxCompileRegressionPct}%)`,
          );
        }
        if (deltas.runtimePct !== null && deltas.runtimePct > opts.maxRuntimeRegressionPct) {
          failures.push(
            `${workload}: runtime regressed ${deltas.runtimePct}% (${runtime.runtimeMs}ms vs ${base.runtime.runtimeMs}ms, max +${opts.maxRuntimeRegressionPct}%)`,
          );
        }
        if (deltas.sizePct !== null && deltas.sizePct > opts.maxSizeRegressionPct) {
          failures.push(
            `${workload}: JS size regressed ${deltas.sizePct}% (${compile.sizeKb} KB vs ${base.compile.sizeKb} KB, max +${opts.maxSizeRegressionPct}%)`,
          );
        }
      }

      results.push({
        name: workload,
        compile: {
          compileWallMs: compile.compileWallMs,
          linkTotalMs: compile.linkTotalMs,
          jsEmitMs: compile.jsEmitMs,
          hoistPropsMs: compile.hoistPropsMs,
          rssKb: compile.rssKb,
          sizeBytes: compile.sizeBytes,
          sizeKb: compile.sizeKb,
          gzipBytes: compile.gzipBytes,
          brotli11Bytes: compile.brotli11Bytes,
        },
        runtime,
        deltas,
      });
    }

    const receipt = {
      schema: 1,
      timestamp: new Date().toISOString(),
      gitSha: getGitSha(opts.miresRoot),
      nodeVersion: process.version,
      profile: opts.profile,
      warmup: opts.warmup,
      samples: opts.samples,
      thresholds: {
        maxCompileRegressionPct: opts.maxCompileRegressionPct,
        maxRuntimeRegressionPct: opts.maxRuntimeRegressionPct,
        maxSizeRegressionPct: opts.maxSizeRegressionPct,
      },
      baseline: opts.baseline ? path.relative(REPO_ROOT, opts.baseline) : null,
      passed: failures.length === 0,
      failures,
      workloads: results,
    };

    mkdirSync(opts.outDir, { recursive: true });
    const jsonPath = path.join(opts.outDir, 'arch-perf-gate.json');
    const mdPath = path.join(opts.outDir, 'arch-perf-gate.md');
    writeFileSync(jsonPath, `${JSON.stringify(receipt, null, 2)}\n`, 'utf8');

    if (opts.saveBaseline) {
      mkdirSync(path.dirname(opts.saveBaseline), { recursive: true });
      writeFileSync(opts.saveBaseline, `${JSON.stringify(receipt, null, 2)}\n`, 'utf8');
    }

    const mdLines = [
      '# Mires Architecture Compile + Runtime Performance Gate',
      '',
      `- **Status**: **${receipt.passed ? 'PASS' : 'FAIL'}** (profile=\`${opts.profile}\`, commit \`${receipt.gitSha}\`, Node \`${process.version}\`, warmup=${opts.warmup}, samples=${opts.samples})`,
      opts.baseline
        ? `- **Baseline**: \`${path.relative(REPO_ROOT, opts.baseline)}\` (budgets: compile +${opts.maxCompileRegressionPct}%, runtime +${opts.maxRuntimeRegressionPct}%, size +${opts.maxSizeRegressionPct}%)`
        : '- **Baseline**: none (measurement-only run)',
      '',
      '| Workload | Cold Link `phase.link.total.ms` | `lower.js_emit.ms` | `post_opt.hoist_props.ms` | JS Size (KB) | Runtime Median (ms) |',
      '| :--- | ---: | ---: | ---: | ---: | ---: |',
      ...results.map((r) => {
        const d = r.deltas;
        return `| \`${r.name}\` | ${r.compile.linkTotalMs.toFixed(1)} ms${fmtDelta(d?.linkTotalPct)} | ${r.compile.jsEmitMs.toFixed(1)} ms | ${r.compile.hoistPropsMs.toFixed(1)} ms | ${r.compile.sizeKb.toFixed(1)} KB${fmtDelta(d?.sizePct)} | ${r.runtime.runtimeMs.toFixed(2)} ms${fmtDelta(d?.runtimePct)} |`;
      }),
      '',
      '## Per-Case Runtime Breakdown',
      '',
      '| Workload | Case | Median (ms) | Min (ms) | Max (ms) |',
      '| :--- | :--- | ---: | ---: | ---: |',
      ...results.flatMap((r) =>
        Object.entries(r.runtime.cases).map(
          ([caseId, s]) =>
            `| \`${r.name}\` | \`${caseId}\` | ${s.medianMs.toFixed(2)} | ${s.minMs.toFixed(2)} | ${s.maxMs.toFixed(2)} |`,
        ),
      ),
      '',
    ];
    if (failures.length > 0) {
      mdLines.push('## Regressions', '', ...failures.map((f) => `- ${f}`), '');
    }
    const mdText = mdLines.join('\n');
    writeFileSync(mdPath, mdText, 'utf8');

    console.log(`\n${mdText}`);
    if (failures.length > 0) {
      console.error(`arch-perf-gate FAILED with ${failures.length} regression(s).`);
      process.exitCode = 1;
    } else {
      console.error(
        `==> arch-perf-gate PASSED (wrote ${path.relative(REPO_ROOT, jsonPath)} and ${path.relative(REPO_ROOT, mdPath)})`,
      );
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  main();
}
