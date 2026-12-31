#!/usr/bin/env node
/**
 * Equivalence Modulo Inputs (EMI: Orion / Athena / Hermes) differential compiler fuzzer.
 *
 * Compiles real ports (`chess-perft`, `fflate`, `zod`, `acorn`), standalone differential cases
 * (`oracle/standalone-diff/cases/`), and core fixtures (`examples/core-tests/`) unmutated under
 * `MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`, records canonical outputs/digests, then
 * recompiles and runs each target under K deterministic `MIRES_EMI_SEED` seeds asserting
 * byte-identical observable behavior.
 *
 * On any compile error, witness failure, crash, or output divergence, prints a copy-paste repro
 * command and (unless `--no-bisect` is set) automatically invokes `scripts/bisect-fn.mjs --pass all`
 * (falling back to `--pass emi` when `all:none` still fails).
 */

import { execFile, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const MATRIX_DIR = path.join(REPO_ROOT, 'experiments', 'library-matrix');
const STANDALONE_CASES_DIR = path.join(REPO_ROOT, 'oracle', 'standalone-diff', 'cases');
const CORE_TESTS_DIR = path.join(REPO_ROOT, 'examples', 'core-tests');
const BISECT_FN_SCRIPT = path.join(SCRIPT_DIR, 'bisect-fn.mjs');
const COMPILE_CORE_SCRIPT = path.join(SCRIPT_DIR, 'compile_core.sh');
const RUN_ESM_SCRIPT = path.join(SCRIPT_DIR, 'run-esm.sh');

export const ALL_PORTS = ['chess-perft', 'fflate', 'zod', 'acorn'];
export const DEFAULT_PROFILES = ['dev', 'release-speed', 'release-size', 'release-fast'];
const KNOWN_CORPORA = ['standalone', 'core', 'ports', 'all'];
const KNOWN_PROFILES = new Set([
  'dev',
  'release-fast',
  'release-speed',
  'release-size',
  'release-speed-mir-inline',
]);

function printHelp() {
  console.log(`Usage: node scripts/emi-fuzz.mjs [options]

Runs IR-level EMI (Orion/Athena/Hermes) differential fuzzing across real ports,
standalone differential cases, and/or core tests. Builds each unmutated baseline
with MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1, then recompiles under K
MIRES_EMI_SEED seeds and asserts byte-identical output and zero witness failures.

Options:
  --corpus <standalone|core|ports|all>  Target corpus (default: all)
  --ports <csv>                         Ports subset (default: ${ALL_PORTS.join(',')})
  --profiles <csv>                      Profiles to test (default: ${DEFAULT_PROFILES.join(',')})
  --seed <N>                            Starting EMI seed (default: 1)
  --seeds <K>                           Number of EMI seeds per target (default: 3)
  --emi-rate <pct>                      Optional EMI mutation rate 1..100 (appended as ,rate=<pct>)
  --emi-mode <mode>                     Optional EMI mode: all|athena|hermes|orion
  -j, --jobs <N>                        Parallel worker slots (default: min(4, cpus))
  --auto-bisect                         Auto-bisect failures via scripts/bisect-fn.mjs (default)
  --no-bisect                           Disable automatic bisection on failures
  --only <csv>                          Filter items by exact name or substring match
  --json <path>                         Write structured JSON report to <path>
  --cargo-mires <path>                  Explicit cargo-mires binary path
  -v, --verbose                         Print per-seed progress and compiler stderr on failure
  -h, --help                            Show this help text
`);
}

function splitCsv(raw) {
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

function parseArgs(argv) {
  const opts = {
    corpus: 'all',
    ports: [...ALL_PORTS],
    profiles: [...DEFAULT_PROFILES],
    seed: 1,
    seeds: 3,
    emiRate: null,
    emiMode: null,
    jobs: Math.min(4, Math.max(1, os.cpus().length > 2 ? 4 : 1)),
    autoBisect: true,
    only: [],
    json: null,
    cargoMires: path.join(
      REPO_ROOT,
      'target',
      'release',
      process.platform === 'win32' ? 'cargo-mires.exe' : 'cargo-mires',
    ),
    verbose: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) {
        throw new Error(`missing value for ${arg}`);
      }
      return argv[++i];
    };
    const eqVal = (prefix) => (arg.startsWith(`${prefix}=`) ? arg.slice(prefix.length + 1) : null);

    if (arg === '-h' || arg === '--help') {
      opts.help = true;
    } else if (arg === '--corpus' || eqVal('--corpus') !== null) {
      opts.corpus = eqVal('--corpus') ?? next();
    } else if (arg === '--ports' || eqVal('--ports') !== null) {
      opts.ports = splitCsv(eqVal('--ports') ?? next());
    } else if (arg === '--profiles' || eqVal('--profiles') !== null) {
      opts.profiles = splitCsv(eqVal('--profiles') ?? next());
    } else if (arg === '--seed' || eqVal('--seed') !== null) {
      opts.seed = Number.parseInt(eqVal('--seed') ?? next(), 10);
    } else if (arg === '--seeds' || eqVal('--seeds') !== null) {
      opts.seeds = Number.parseInt(eqVal('--seeds') ?? next(), 10);
    } else if (arg === '--emi-rate' || eqVal('--emi-rate') !== null) {
      opts.emiRate = Number.parseInt(eqVal('--emi-rate') ?? next(), 10);
    } else if (arg === '--emi-mode' || eqVal('--emi-mode') !== null) {
      opts.emiMode = (eqVal('--emi-mode') ?? next()).trim();
    } else if (arg === '-j' || arg === '--jobs' || eqVal('--jobs') !== null) {
      opts.jobs = Number.parseInt(eqVal('--jobs') ?? next(), 10);
    } else if (arg === '--auto-bisect') {
      opts.autoBisect = true;
    } else if (arg === '--no-bisect') {
      opts.autoBisect = false;
    } else if (arg === '--only' || eqVal('--only') !== null) {
      opts.only = splitCsv(eqVal('--only') ?? next());
    } else if (arg === '--json' || eqVal('--json') !== null) {
      opts.json = path.resolve(eqVal('--json') ?? next());
    } else if (arg === '--cargo-mires' || eqVal('--cargo-mires') !== null) {
      opts.cargoMires = path.resolve(eqVal('--cargo-mires') ?? next());
    } else if (arg === '-v' || arg === '--verbose') {
      opts.verbose = true;
    } else {
      throw new Error(`unknown option: ${arg}`);
    }
  }

  if (!KNOWN_CORPORA.includes(opts.corpus)) {
    throw new Error(`invalid --corpus '${opts.corpus}'; expected one of: ${KNOWN_CORPORA.join(', ')}`);
  }
  for (const p of opts.ports) {
    if (!ALL_PORTS.includes(p)) {
      throw new Error(`unknown port '${p}'; expected one of: ${ALL_PORTS.join(', ')}`);
    }
  }
  if (opts.profiles.length === 0) {
    throw new Error('--profiles must select at least one profile');
  }
  for (const prof of opts.profiles) {
    if (!KNOWN_PROFILES.has(prof)) {
      throw new Error(`unknown profile '${prof}'; expected one of: ${[...KNOWN_PROFILES].join(', ')}`);
    }
  }
  if (!Number.isInteger(opts.seed) || opts.seed < 0) {
    throw new Error('--seed must be a non-negative integer');
  }
  if (!Number.isInteger(opts.seeds) || opts.seeds < 1) {
    throw new Error('--seeds must be a positive integer');
  }
  if (opts.emiRate !== null && (!Number.isInteger(opts.emiRate) || opts.emiRate < 1 || opts.emiRate > 100)) {
    throw new Error('--emi-rate must be an integer between 1 and 100');
  }
  if (!Number.isInteger(opts.jobs) || opts.jobs < 1) {
    throw new Error('--jobs must be a positive integer');
  }
  return opts;
}

function formatEmiSpec(seedNum, opts) {
  const parts = [seedNum === 0 ? 's0' : String(seedNum)];
  if (opts.emiRate !== null) parts.push(`rate=${opts.emiRate}`);
  if (opts.emiMode) parts.push(`mode=${opts.emiMode}`);
  return parts.join(',');
}

function matchesOnly(name, onlyList) {
  if (onlyList.length === 0) return true;
  return onlyList.some((tok) => name === tok || name.includes(tok));
}

function sha256Text(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

function makeBaseEnv(extraEnv = {}) {
  const env = {
    ...process.env,
    MIRES_DAEMON_DISABLE: '1',
    MIRES_CACHE_DISABLE: '1',
    MIRES_WITNESS_CHECK: '1',
    MIRES_WITNESS_STRICT: '1',
    CARGO_BUILD_JOBS: '2',
    ...extraEnv,
  };
  delete env.CARGO_INCREMENTAL;
  if (!('MIRES_EMI_SEED' in extraEnv)) {
    delete env.MIRES_EMI_SEED;
  }
  return env;
}

function execAsync(cmd, args, cwd, extraEnv = {}, timeoutMs = 180_000) {
  return new Promise((resolve) => {
    execFile(
      cmd,
      args,
      { cwd, env: makeBaseEnv(extraEnv), maxBuffer: 64 * 1024 * 1024, timeout: timeoutMs },
      (err, stdout, stderr) => {
        resolve({
          ok: !err,
          status: err ? (typeof err.code === 'number' ? err.code : 1) : 0,
          killed: Boolean(err && err.killed),
          stdout: stdout ?? '',
          stderr: stderr ?? '',
        });
      },
    );
  });
}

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

// ---------------------------------------------------------------------------
// Ports Staging & Execution (chess-perft, fflate, zod, acorn)
// ---------------------------------------------------------------------------

function stagePortCrate(workload, workDir) {
  const crateDir = path.join(workDir, 'ports', workload);
  const srcDir = path.join(crateDir, 'src');
  mkdirSync(srcDir, { recursive: true });
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(crateDir, 'rust-toolchain.toml'));

  if (workload === 'chess-perft') {
    const crateName = 'emi_chess_perft';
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
mires = { path = ${JSON.stringify(path.join(REPO_ROOT, 'mires'))} }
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
        return `${depName} = { path = ${JSON.stringify(path.resolve(REPO_ROOT, spec.slice(10)))} }`;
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
mires = { path = ${JSON.stringify(path.join(REPO_ROOT, 'mires'))} }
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

function hydrateAcornCorpusIfNeeded() {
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

function portCargoArgs(spec, profile, outDir, targetDir) {
  const isMirInline = profile === 'release-speed-mir-inline';
  const cargoProfile = isMirInline ? 'release-speed' : profile;
  const ecmaTarget = cargoProfile === 'release-size' ? '2018' : '2020';
  return {
    args: [
      'build',
      '--manifest-path',
      spec.manifestPath,
      '--mires-root',
      REPO_ROOT,
      '--profile',
      cargoProfile,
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
      targetDir,
    ],
    extraEnv: isMirInline ? { RUSTFLAGS: '-Zinline-mir=yes' } : {},
  };
}

function writePortEvalRunner(runnerPath, workload, mjsPath) {
  const corpusPath =
    workload === 'acorn'
      ? hydrateAcornCorpusIfNeeded()
      : workload === 'fflate' || workload === 'zod'
        ? path.join(MATRIX_DIR, 'libraries', workload, 'corpus.json')
        : null;
  const cfg = {
    workload,
    mjsUrl: pathToFileURL(mjsPath).href,
    corpusPath,
  };

  const code = `
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const cfg = ${JSON.stringify(cfg)};

function digestValue(val) {
  if (val instanceof Uint8Array) {
    return {
      kind: 'u8',
      len: val.length,
      sha256: createHash('sha256').update(val).digest('hex'),
    };
  }
  const encoded = JSON.stringify(val, (_k, v) => (typeof v === 'bigint' ? v.toString() : v));
  return {
    kind: 'json',
    len: encoded ? encoded.length : 0,
    sha256: createHash('sha256').update(encoded ?? 'undefined', 'utf8').digest('hex'),
  };
}

const mod = await import(cfg.mjsUrl);
const results = {};

if (cfg.workload === 'chess-perft') {
  const runPerft = mod.runPerft ?? mod.run_perft;
  if (typeof runPerft !== 'function') {
    throw new Error('chess-perft bundle missing runPerft / run_perft export');
  }
  for (const depth of [1, 2, 3, 4]) {
    results[\`perft(\${depth})\`] = runPerft(depth);
  }
  if (results['perft(4)'] !== 197281) {
    throw new Error(\`chess-perft perft(4) expected 197281, got \${results['perft(4)']}\`);
  }
} else {
  const runFn = mod.matrixRun ?? mod.matrix_run;
  if (typeof runFn !== 'function') {
    throw new Error(\`\${cfg.workload} bundle missing matrixRun / matrix_run export\`);
  }
  const corpus = JSON.parse(readFileSync(cfg.corpusPath, 'utf8'));
  for (const entry of corpus.cases ?? []) {
    try {
      const out = runFn(entry.input);
      results[entry.id] = { ok: true, value: digestValue(out) };
    } catch (err) {
      results[entry.id] = {
        ok: false,
        error: String(err && err.message ? err.message : err),
      };
    }
  }
}

process.stdout.write(JSON.stringify(results));
`;
  writeFileSync(runnerPath, code, 'utf8');
}

async function buildAndRunPort(spec, profile, outDir, targetDir, runnerDir, opts, emiSpec) {
  cleanLeafFingerprints(targetDir, spec.crateName);
  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });

  const { args, extraEnv } = portCargoArgs(spec, profile, outDir, targetDir);
  if (emiSpec !== null) extraEnv.MIRES_EMI_SEED = emiSpec;

  const built = await execAsync(opts.cargoMires, args, REPO_ROOT, extraEnv, 240_000);
  if (!built.ok) {
    return {
      ok: false,
      stage: 'compile',
      detail: built.stderr.trim().slice(-800),
      canonical: null,
    };
  }
  const mjsPath = path.join(outDir, `${spec.crateName}.mjs`);
  if (!existsSync(mjsPath)) {
    return {
      ok: false,
      stage: 'compile',
      detail: `missing emitted bundle ${mjsPath}`,
      canonical: null,
    };
  }
  const runnerPath = path.join(runnerDir, `eval_${spec.workload}.mjs`);
  writePortEvalRunner(runnerPath, spec.workload, mjsPath);
  const run = await execAsync(process.execPath, [runnerPath], REPO_ROOT, {}, 180_000);
  if (!run.ok) {
    return {
      ok: false,
      stage: 'runtime',
      detail: (run.stderr || run.stdout).trim().slice(-600),
      canonical: null,
    };
  }
  return {
    ok: true,
    stage: 'pass',
    detail: '',
    canonical: run.stdout,
    digest: sha256Text(run.stdout),
  };
}

// ---------------------------------------------------------------------------
// Standalone Cases (`oracle/standalone-diff/cases/*.rs`)
// ---------------------------------------------------------------------------

function parseStandaloneDirectives(code) {
  const expectAbort = /^\/\/ expect-abort\s*$/m.test(code);
  const jsExprMatch = code.match(/^\/\/ js:\s*(.+)$/m);
  const panicMatch = code.match(/^\/\/ panic:\s*([a-z0-9_-]+)(?:,([a-z0-9_-]+))?\s*$/m);
  return {
    expectAbort,
    jsExpr: jsExprMatch ? jsExprMatch[1].trim() : null,
    panicMode: panicMatch ? panicMatch[1].trim() : null,
    panicFmt: panicMatch && panicMatch[2] ? panicMatch[2].trim() : null,
  };
}

function stageStandaloneCrate(name, workDir) {
  const srcFile = path.join(STANDALONE_CASES_DIR, `${name}.rs`);
  const code = readFileSync(srcFile, 'utf8');
  const directives = parseStandaloneDirectives(code);
  const crateDir = path.join(workDir, 'standalone', name);
  const srcDir = path.join(crateDir, 'src');
  mkdirSync(srcDir, { recursive: true });
  writeFileSync(
    path.join(crateDir, 'Cargo.toml'),
    `[package]
name = "case"
version = "0.1.0"
edition = "2021"

[workspace]

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = ${JSON.stringify(path.join(REPO_ROOT, 'mires'))} }
`,
  );
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(crateDir, 'rust-toolchain.toml'));
  copyFileSync(path.join(REPO_ROOT, 'Cargo.lock'), path.join(crateDir, 'Cargo.lock'));
  writeFileSync(
    path.join(srcDir, 'lib.rs'),
    directives.jsExpr
      ? `${code}\n`
      : `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`,
  );
  return { name, crateName: 'case', crateDir, directives };
}

async function buildAndRunStandalone(staged, profile, outDir, targetDir, opts, emiSpec) {
  cleanLeafFingerprints(targetDir, staged.crateName);
  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });

  const isMirInline = profile === 'release-speed-mir-inline';
  const cargoProfile = isMirInline ? 'release-speed' : profile;
  const buildArgs = [
    'build',
    '--profile',
    cargoProfile,
    '--no-dev-esm',
    '--out-dir',
    outDir,
    '--target-dir',
    targetDir,
    '--mires-root',
    REPO_ROOT,
  ];
  if (staged.directives.panicMode) {
    buildArgs.push('--panic', staged.directives.panicMode);
    if (staged.directives.panicFmt) {
      buildArgs.push('--panic-fmt', staged.directives.panicFmt);
    } else if (staged.directives.panicMode === 'unwind') {
      buildArgs.push('--panic-fmt', 'full');
    }
  }
  const extraEnv = {};
  if (isMirInline) extraEnv.RUSTFLAGS = '-Zinline-mir=yes';
  if (emiSpec !== null) extraEnv.MIRES_EMI_SEED = emiSpec;

  const built = await execAsync(opts.cargoMires, buildArgs, staged.crateDir, extraEnv, 120_000);
  if (!built.ok) {
    return {
      ok: false,
      stage: 'compile',
      detail: built.stderr.trim().slice(-800),
      canonical: null,
    };
  }

  const modUrl = pathToFileURL(path.join(outDir, 'case.mjs')).href;
  const nodeEval = staged.directives.jsExpr
    ? `const m = await import(${JSON.stringify(modUrl)}); console.log(${staged.directives.jsExpr});`
    : `(await import(${JSON.stringify(modUrl)})).run_case()`;
  const run = await execAsync(process.execPath, ['--input-type=module', '-e', nodeEval], staged.crateDir, {}, 30_000);

  if (staged.directives.expectAbort) {
    if (run.ok) {
      return {
        ok: false,
        stage: 'runtime',
        detail: `expected abort but exited 0 (stdout=${JSON.stringify(run.stdout)})`,
        canonical: null,
      };
    }
    const canonical = JSON.stringify({ aborted: true, stdout: run.stdout });
    return { ok: true, stage: 'pass', detail: '', canonical, digest: sha256Text(canonical) };
  }

  if (!run.ok) {
    return {
      ok: false,
      stage: 'runtime',
      detail: (run.stderr || run.stdout).trim().slice(-400),
      canonical: null,
    };
  }
  const canonical = JSON.stringify({ aborted: false, stdout: run.stdout });
  return { ok: true, stage: 'pass', detail: '', canonical, digest: sha256Text(canonical) };
}

// ---------------------------------------------------------------------------
// Core Fixtures (`examples/core-tests/*.rs`)
// ---------------------------------------------------------------------------

async function prepareCoreHarness(workDir, opts) {
  const sysrootRes = await execAsync(
    opts.cargoMires,
    ['sysroot', '--profile', 'dev', '--panic', 'unwind', '--panic-fmt', 'full', '--mires-root', REPO_ROOT],
    REPO_ROOT,
    {},
    240_000,
  );
  if (!sysrootRes.ok) {
    throw new Error(`core sysroot build failed:\n${sysrootRes.stderr.slice(-500)}`);
  }

  const procMacroExt = process.platform === 'darwin' ? 'dylib' : 'so';
  const procMacroPath = path.join(REPO_ROOT, 'target', 'debug', `libmires_macro.${procMacroExt}`);
  if (!existsSync(procMacroPath)) {
    const buildMacro = await execAsync('cargo', ['build', '-p', 'mires-macro'], REPO_ROOT, {}, 180_000);
    if (!buildMacro.ok) {
      throw new Error(`building mires-macro failed:\n${buildMacro.stderr.slice(-500)}`);
    }
  }
  const coreWork = path.join(workDir, 'core-harness');
  const procMacroDir = path.join(coreWork, 'proc-macro');
  mkdirSync(procMacroDir, { recursive: true });
  const linkPath = path.join(procMacroDir, path.basename(procMacroPath));
  if (!existsSync(linkPath)) {
    symlinkSync(procMacroPath, linkPath);
  }
  const miresRlib = path.join(coreWork, 'libmires.rlib');
  const buildMires = await execAsync(
    'bash',
    [
      COMPILE_CORE_SCRIPT,
      path.join(REPO_ROOT, 'mires', 'src', 'lib.rs'),
      miresRlib,
      '--crate-type',
      'rlib',
      '--crate-name',
      'mires',
      '--extern',
      `mires_macro=${procMacroPath}`,
    ],
    REPO_ROOT,
    { JS_EXTRA_ARGS: '' },
    180_000,
  );
  if (!buildMires.ok) {
    throw new Error(`compiling libmires.rlib for core tests failed:\n${buildMires.stderr.slice(-500)}`);
  }
  return { miresRlib, procMacroDir };
}

async function buildAndRunCore(name, profile, outJs, coreHarness, emiSpec) {
  const srcPath = path.join(CORE_TESTS_DIR, `${name}.rs`);
  const expectAbort = existsSync(path.join(CORE_TESTS_DIR, `${name}.expect_abort`));
  const isMirInline = profile === 'release-speed-mir-inline';
  const jsProfile = isMirInline ? 'release-speed' : profile;
  const extraEnv = {
    JS_EXTRA_ARGS: `js-profile=${jsProfile}`,
    MIRES_PANIC: 'unwind',
    MIRES_PANIC_FMT: 'full',
  };
  if (isMirInline) extraEnv.MIRES_RUST_MIR_INLINE = 'on';
  if (emiSpec !== null) extraEnv.MIRES_EMI_SEED = emiSpec;

  const compile = await execAsync(
    'bash',
    [
      COMPILE_CORE_SCRIPT,
      srcPath,
      outJs,
      '--extern',
      `mires=${coreHarness.miresRlib}`,
      '--search',
      coreHarness.procMacroDir,
    ],
    REPO_ROOT,
    extraEnv,
    120_000,
  );
  if (!compile.ok) {
    return {
      ok: false,
      stage: 'compile',
      detail: compile.stderr.trim().slice(-800),
      canonical: null,
    };
  }

  const run = await execAsync('bash', [RUN_ESM_SCRIPT, outJs, `emi-${name}`], REPO_ROOT, {}, 30_000);
  if (expectAbort) {
    if (run.ok) {
      return {
        ok: false,
        stage: 'runtime',
        detail: `expected abort but exited 0 (stdout=${JSON.stringify(run.stdout)})`,
        canonical: null,
      };
    }
    const canonical = JSON.stringify({ aborted: true, stdout: run.stdout });
    return { ok: true, stage: 'pass', detail: '', canonical, digest: sha256Text(canonical) };
  }
  if (!run.ok) {
    return {
      ok: false,
      stage: 'runtime',
      detail: (run.stderr || run.stdout).trim().slice(-400),
      canonical: null,
    };
  }
  const canonical = JSON.stringify({ aborted: false, stdout: run.stdout });
  return { ok: true, stage: 'pass', detail: '', canonical, digest: sha256Text(canonical) };
}

// ---------------------------------------------------------------------------
// Automatic Bisection via scripts/bisect-fn.mjs
// ---------------------------------------------------------------------------

function shellQuote(value) {
  return `'${String(value).replaceAll("'", `'\\''`)}'`;
}

function buildReproCommand(task, emiSpec, opts) {
  const envPrefix = [
    'MIRES_DAEMON_DISABLE=1',
    'MIRES_CACHE_DISABLE=1',
    'MIRES_WITNESS_CHECK=1',
    'MIRES_WITNESS_STRICT=1',
    `MIRES_EMI_SEED=${shellQuote(emiSpec)}`,
  ].join(' ');
  const onlyFlag = `--only ${shellQuote(task.name)}`;
  return `${envPrefix} node scripts/emi-fuzz.mjs --corpus ${task.corpus} --profiles ${shellQuote(task.profile)} ${onlyFlag} --seed ${task.seedNum} --seeds 1 --no-bisect`;
}

function writeBisectCheckScript(checkPath, task, baselineCanonical, coreHarness, opts) {
  const payload = {
    corpus: task.corpus,
    name: task.name,
    profile: task.profile,
    baselineCanonical,
    cargoMires: opts.cargoMires,
    repoRoot: REPO_ROOT,
    compileCoreScript: COMPILE_CORE_SCRIPT,
    runEsmScript: RUN_ESM_SCRIPT,
    coreTestsDir: CORE_TESTS_DIR,
    coreHarness,
    staged: task.staged ?? null,
    portSpec: task.portSpec ?? null,
    matrixDir: MATRIX_DIR,
  };

  const script = `#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const cfg = ${JSON.stringify(payload)};
const tmp = mkdtempSync(path.join(os.tmpdir(), 'mires-emi-bisect-'));
const env = {
  ...process.env,
  MIRES_DAEMON_DISABLE: '1',
  MIRES_CACHE_DISABLE: '1',
  MIRES_WITNESS_CHECK: '1',
  MIRES_WITNESS_STRICT: '1',
  CARGO_BUILD_JOBS: '2',
};
delete env.CARGO_INCREMENTAL;

try {
  if (cfg.corpus === 'core') {
    const outJs = path.join(tmp, 'out.js');
    const isMir = cfg.profile === 'release-speed-mir-inline';
    const jsProfile = isMir ? 'release-speed' : cfg.profile;
    const cEnv = {
      ...env,
      JS_EXTRA_ARGS: \`js-profile=\${jsProfile}\`,
      MIRES_PANIC: 'unwind',
      MIRES_PANIC_FMT: 'full',
      ...(isMir ? { MIRES_RUST_MIR_INLINE: 'on' } : {}),
    };
    const comp = spawnSync(
      'bash',
      [
        cfg.compileCoreScript,
        path.join(cfg.coreTestsDir, \`\${cfg.name}.rs\`),
        outJs,
        '--extern',
        \`mires=\${cfg.coreHarness.miresRlib}\`,
        '--search',
        cfg.coreHarness.procMacroDir,
      ],
      { cwd: cfg.repoRoot, env: cEnv, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
    );
    if (comp.stderr) process.stderr.write(comp.stderr);
    if (comp.status !== 0) process.exit(1);
    const expectAbort = existsSync(path.join(cfg.coreTestsDir, \`\${cfg.name}.expect_abort\`));
    const run = spawnSync('bash', [cfg.runEsmScript, outJs, 'bisect'], {
      cwd: cfg.repoRoot,
      env,
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
    });
    if (expectAbort ? run.status === 0 : run.status !== 0) process.exit(1);
    const got = JSON.stringify({ aborted: expectAbort, stdout: run.stdout ?? '' });
    process.exit(got === cfg.baselineCanonical ? 0 : 1);
  } else if (cfg.corpus === 'standalone') {
    const outDir = path.join(tmp, 'out');
    const targetDir = path.join(tmp, 'target');
    const isMir = cfg.profile === 'release-speed-mir-inline';
    const cargoProfile = isMir ? 'release-speed' : cfg.profile;
    const args = [
      'build',
      '--profile',
      cargoProfile,
      '--no-dev-esm',
      '--out-dir',
      outDir,
      '--target-dir',
      targetDir,
      '--mires-root',
      cfg.repoRoot,
    ];
    if (cfg.staged.directives.panicMode) {
      args.push('--panic', cfg.staged.directives.panicMode);
      if (cfg.staged.directives.panicFmt) args.push('--panic-fmt', cfg.staged.directives.panicFmt);
      else if (cfg.staged.directives.panicMode === 'unwind') args.push('--panic-fmt', 'full');
    }
    const cEnv = isMir ? { ...env, RUSTFLAGS: '-Zinline-mir=yes' } : env;
    const comp = spawnSync(cfg.cargoMires, args, {
      cwd: cfg.staged.crateDir,
      env: cEnv,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024,
    });
    if (comp.stderr) process.stderr.write(comp.stderr);
    if (comp.status !== 0) process.exit(1);
    const modUrl = pathToFileURL(path.join(outDir, 'case.mjs')).href;
    const nodeEval = cfg.staged.directives.jsExpr
      ? \`const m = await import(\${JSON.stringify(modUrl)}); console.log(\${cfg.staged.directives.jsExpr});\`
      : \`(await import(\${JSON.stringify(modUrl)})).run_case()\`;
    const run = spawnSync(process.execPath, ['--input-type=module', '-e', nodeEval], {
      cwd: cfg.staged.crateDir,
      env,
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
    });
    const expectAbort = Boolean(cfg.staged.directives.expectAbort);
    if (expectAbort ? run.status === 0 : run.status !== 0) process.exit(1);
    const got = JSON.stringify({ aborted: expectAbort, stdout: run.stdout ?? '' });
    process.exit(got === cfg.baselineCanonical ? 0 : 1);
  } else {
    const outDir = path.join(tmp, 'out');
    const targetDir = path.join(tmp, 'target');
    const isMir = cfg.profile === 'release-speed-mir-inline';
    const cargoProfile = isMir ? 'release-speed' : cfg.profile;
    const ecmaTarget = cargoProfile === 'release-size' ? '2018' : '2020';
    const args = [
      'build',
      '--manifest-path',
      cfg.portSpec.manifestPath,
      '--mires-root',
      cfg.repoRoot,
      '--profile',
      cargoProfile,
      '--panic',
      cfg.portSpec.panic,
      '--ecma-target',
      ecmaTarget,
      '--runtime',
      'inline',
      '--out-dir',
      outDir,
      '--no-dts',
      '--no-source-map',
      '--target-dir',
      targetDir,
    ];
    const cEnv = isMir ? { ...env, RUSTFLAGS: '-Zinline-mir=yes' } : env;
    const comp = spawnSync(cfg.cargoMires, args, {
      cwd: cfg.repoRoot,
      env: cEnv,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024,
    });
    if (comp.stderr) process.stderr.write(comp.stderr);
    if (comp.status !== 0) process.exit(1);
    const mjsUrl = pathToFileURL(path.join(outDir, \`\${cfg.portSpec.crateName}.mjs\`)).href;
    const mod = await import(mjsUrl);
    const results = {};
    if (cfg.portSpec.workload === 'chess-perft') {
      const runPerft = mod.runPerft ?? mod.run_perft;
      for (const d of [1, 2, 3, 4]) results[\`perft(\${d})\`] = runPerft(d);
    } else {
      const runFn = mod.matrixRun ?? mod.matrix_run;
      const corpusPath = path.join(cfg.matrixDir, 'libraries', cfg.portSpec.workload, 'corpus.json');
      const corpus = JSON.parse(readFileSync(corpusPath, 'utf8'));
      const digestValue = (val) => {
        if (val instanceof Uint8Array) {
          return { kind: 'u8', len: val.length, sha256: createHash('sha256').update(val).digest('hex') };
        }
        const enc = JSON.stringify(val, (_k, v) => (typeof v === 'bigint' ? v.toString() : v));
        return { kind: 'json', len: enc ? enc.length : 0, sha256: createHash('sha256').update(enc ?? 'undefined', 'utf8').digest('hex') };
      };
      for (const entry of corpus.cases ?? []) {
        try {
          results[entry.id] = { ok: true, value: digestValue(runFn(entry.input)) };
        } catch (err) {
          results[entry.id] = { ok: false, error: String(err && err.message ? err.message : err) };
        }
      }
    }
    const got = JSON.stringify(results);
    process.exit(got === cfg.baselineCanonical ? 0 : 1);
  }
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
`;
  writeFileSync(checkPath, script, 'utf8');
}

async function runAutoBisect(workDir, task, emiSpec, baselineCanonical, coreHarness, opts) {
  const bisectDir = path.join(workDir, 'bisect', `${task.corpus}_${task.name}_${task.profile}_s${task.seedNum}`);
  mkdirSync(bisectDir, { recursive: true });
  const checkPath = path.join(bisectDir, 'check.mjs');
  writeBisectCheckScript(checkPath, task, baselineCanonical, coreHarness, opts);
  const cmd = `${shellQuote(process.execPath)} ${shellQuote(checkPath)}`;

  const runPass = async (pass) => {
    const res = await execAsync(
      process.execPath,
      [BISECT_FN_SCRIPT, '--pass', pass, '--cmd', cmd, '--json', '--quiet'],
      REPO_ROOT,
      { MIRES_EMI_SEED: emiSpec },
      600_000,
    );
    try {
      return JSON.parse(res.stdout);
    } catch {
      return {
        status: 'bisect_error',
        pass,
        stderr: (res.stderr || res.stdout).trim().slice(-400),
      };
    }
  };

  const first = await runPass('all');
  if (first.status === 'outside_pass') {
    const fallback = await runPass('emi');
    return { primary: first, fallback, active: fallback };
  }
  return { primary: first, fallback: null, active: first };
}

// ---------------------------------------------------------------------------
// Sysroot Pre-Warming & Main Driver
// ---------------------------------------------------------------------------

async function prewarmSysroots(opts, needStandaloneUnwind) {
  const combos = new Set();
  for (const prof of opts.profiles) {
    const cargoProfile = prof === 'release-speed-mir-inline' ? 'release-speed' : prof;
    combos.add(`${cargoProfile}|abort|minimal`);
    if (needStandaloneUnwind) {
      combos.add(`${cargoProfile}|unwind|full`);
    }
  }
  for (const combo of combos) {
    const [profile, panic, fmt] = combo.split('|');
    const res = await execAsync(
      opts.cargoMires,
      ['sysroot', '--profile', profile, '--panic', panic, '--panic-fmt', fmt, '--mires-root', REPO_ROOT],
      REPO_ROOT,
      {},
      240_000,
    );
    if (!res.ok) {
      throw new Error(`sysroot prewarm failed (${combo}):\n${res.stderr.slice(-500)}`);
    }
  }
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`emi-fuzz.mjs: ${err.message}`);
    process.exit(2);
  }
  if (opts.help) {
    printHelp();
    process.exit(0);
  }
  if (!existsSync(opts.cargoMires)) {
    console.error(`emi-fuzz.mjs: missing ${opts.cargoMires}; run \`bash scripts/build.sh --locked\` first.`);
    process.exit(1);
  }

  const corpora = opts.corpus === 'all' ? ['standalone', 'core', 'ports'] : [opts.corpus];
  const seedList = Array.from({ length: opts.seeds }, (_, idx) => opts.seed + idx);

  const workDir = mkdtempSync(path.join(os.tmpdir(), 'mires-emi-fuzz-'));
  const targetRoot = path.join(workDir, 'targets');
  mkdirSync(targetRoot, { recursive: true });

  const startMs = Date.now();
  const records = [];
  const failures = [];
  let totalChecks = 0;
  let passedChecks = 0;

  try {
    // Collect work items across requested corpora.
    const items = [];
    let needUnwindSysroot = false;

    if (corpora.includes('ports')) {
      for (const workload of opts.ports) {
        if (!matchesOnly(workload, opts.only)) continue;
        const portSpec = stagePortCrate(workload, workDir);
        for (const profile of opts.profiles) {
          items.push({ corpus: 'ports', name: workload, profile, portSpec });
        }
      }
    }

    if (corpora.includes('standalone')) {
      const files = readdirSync(STANDALONE_CASES_DIR)
        .filter((f) => f.endsWith('.rs'))
        .map((f) => f.slice(0, -3))
        .filter((name) => matchesOnly(name, opts.only))
        .sort();
      for (const name of files) {
        const staged = stageStandaloneCrate(name, workDir);
        if (staged.directives.panicMode === 'unwind') needUnwindSysroot = true;
        for (const profile of opts.profiles) {
          items.push({ corpus: 'standalone', name, profile, staged });
        }
      }
    }

    let coreHarness = null;
    if (corpora.includes('core')) {
      const files = readdirSync(CORE_TESTS_DIR)
        .filter((f) => f.endsWith('.rs') && f !== 'prelude.rs')
        .map((f) => f.slice(0, -3))
        .filter((name) => !existsSync(path.join(CORE_TESTS_DIR, `${name}.expect_fail`)))
        .filter((name) => matchesOnly(name, opts.only))
        .sort();
      if (files.length > 0) {
        coreHarness = await prepareCoreHarness(workDir, opts);
        for (const name of files) {
          for (const profile of opts.profiles) {
            items.push({ corpus: 'core', name, profile });
          }
        }
      }
    }

    if (items.length === 0) {
      console.error('emi-fuzz.mjs: no items matched selection');
      process.exit(1);
    }

    if (corpora.includes('ports') || corpora.includes('standalone')) {
      await prewarmSysroots(opts, needUnwindSysroot);
    }

    console.log(
      `==> EMI fuzz: corpora=[${corpora.join(',')}] items=${items.length} seeds=[${seedList.map((s) => formatEmiSpec(s, opts)).join(',')}] jobs=${opts.jobs} autoBisect=${opts.autoBisect}`,
    );

    const queue = [...items];
    const worker = async (slot) => {
      for (let item; (item = queue.shift()) !== undefined; ) {
        const itemTag = `${item.corpus}/${item.name}[${item.profile}]`;
        const itemWork = path.join(workDir, 'runs', `slot_${slot}`, `${item.corpus}_${item.name}_${item.profile}`);
        const baseOut = path.join(itemWork, 'base');
        const targetDir = path.join(targetRoot, `slot-${slot}-${item.corpus}-${item.profile}`);
        mkdirSync(itemWork, { recursive: true });

        // Step 1: Build and run unmutated baseline under strict witness checks.
        let baseline;
        if (item.corpus === 'ports') {
          baseline = await buildAndRunPort(item.portSpec, item.profile, baseOut, targetDir, itemWork, opts, null);
        } else if (item.corpus === 'standalone') {
          baseline = await buildAndRunStandalone(item.staged, item.profile, baseOut, targetDir, opts, null);
        } else {
          baseline = await buildAndRunCore(
            item.name,
            item.profile,
            path.join(itemWork, 'base.js'),
            coreHarness,
            null,
          );
        }

        if (!baseline.ok) {
          const failure = {
            corpus: item.corpus,
            name: item.name,
            profile: item.profile,
            seed: 'baseline',
            stage: baseline.stage,
            detail: baseline.detail,
            repro: null,
            bisect: null,
          };
          failures.push(failure);
          records.push({ item: itemTag, ok: false, baselineFailed: true });
          console.error(`  FAIL  ${itemTag} (baseline ${baseline.stage}): ${baseline.detail.slice(0, 200)}`);
          continue;
        }

        let itemOk = true;
        for (const seedNum of seedList) {
          totalChecks += 1;
          const emiSpec = formatEmiSpec(seedNum, opts);
          const seedOut = path.join(itemWork, `emi_${seedNum}`);
          let run;
          if (item.corpus === 'ports') {
            run = await buildAndRunPort(item.portSpec, item.profile, seedOut, targetDir, itemWork, opts, emiSpec);
          } else if (item.corpus === 'standalone') {
            run = await buildAndRunStandalone(item.staged, item.profile, seedOut, targetDir, opts, emiSpec);
          } else {
            run = await buildAndRunCore(
              item.name,
              item.profile,
              path.join(itemWork, `emi_${seedNum}.js`),
              coreHarness,
              emiSpec,
            );
          }

          const matched = run.ok && run.canonical === baseline.canonical;
          if (matched) {
            passedChecks += 1;
            if (opts.verbose) {
              console.log(`  PASS  ${itemTag} seed=${emiSpec} digest=${run.digest.slice(0, 12)}`);
            }
            continue;
          }

          itemOk = false;
          const stage = !run.ok ? run.stage : 'output_mismatch';
          const detail = !run.ok
            ? run.detail
            : `baseline=${baseline.canonical.slice(0, 180)} vs emi=${run.canonical.slice(0, 180)}`;
          const taskInfo = { ...item, seedNum };
          const repro = buildReproCommand(taskInfo, emiSpec, opts);

          console.error(`  FAIL  ${itemTag} MIRES_EMI_SEED=${emiSpec} (${stage}): ${detail}`);
          console.error(`        repro: ${repro}`);

          let bisect = null;
          if (opts.autoBisect) {
            console.error(`        bisecting ${itemTag} (MIRES_EMI_SEED=${emiSpec})...`);
            bisect = await runAutoBisect(workDir, taskInfo, emiSpec, baseline.canonical, coreHarness, opts);
            const active = bisect.active;
            if (active && active.status === 'pinpointed') {
              console.error(
                `        pinpointed [${active.pass}]: fn=${active.culprit} (confirmed=${active.confirmed}, probes=${active.probes})`,
              );
              if (active.isolateCommand) {
                console.error(`        isolate: MIRES_EMI_SEED=${shellQuote(emiSpec)} ${active.isolateCommand}`);
              }
            } else {
              console.error(`        bisect status: ${active?.status ?? 'unknown'} (pass=${active?.pass ?? '?'})`);
            }
          }

          failures.push({
            corpus: item.corpus,
            name: item.name,
            profile: item.profile,
            seed: emiSpec,
            stage,
            detail,
            repro,
            bisect,
          });
        }

        records.push({
          item: itemTag,
          ok: itemOk,
          baselineDigest: baseline.digest,
          seedsChecked: seedList.length,
        });
        if (itemOk) {
          console.log(
            `  PASS  ${itemTag} (${seedList.length}/${seedList.length} EMI seeds matched ${baseline.digest.slice(0, 12)})`,
          );
        }
      }
    };

    await Promise.all(Array.from({ length: opts.jobs }, (_, slot) => worker(slot)));

    const elapsedSec = Number(((Date.now() - startMs) / 1000).toFixed(2));
    const report = {
      schema: 1,
      timestamp: new Date().toISOString(),
      corpora,
      profiles: opts.profiles,
      seeds: seedList.map((s) => formatEmiSpec(s, opts)),
      totalItems: items.length,
      totalSeedChecks: totalChecks,
      passedSeedChecks: passedChecks,
      failedCount: failures.length,
      elapsedSec,
      passed: failures.length === 0,
      failures,
      records,
    };

    if (opts.json) {
      mkdirSync(path.dirname(opts.json), { recursive: true });
      writeFileSync(opts.json, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
    }

    console.log('\n================================================================');
    console.log(
      `emi-fuzz (${elapsedSec}s): ${passedChecks}/${totalChecks} EMI seed checks passed across ${items.length} target(s), ${failures.length} failure(s)`,
    );
    console.log('================================================================');
    if (failures.length > 0) {
      process.exitCode = 1;
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  main().catch((err) => {
    console.error(`emi-fuzz.mjs: ${err.stack || err.message}`);
    process.exit(1);
  });
}
