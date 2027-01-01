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

import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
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
const BENCH_DIR = path.join(REPO_ROOT, 'oracle', 'bench');
const FINGERPRINTJS_DIR = path.join(REPO_ROOT, 'experiments', 'fingerprintjs-rust');
const MATRIX_CANONICAL_PATH = path.join(MATRIX_DIR, 'tools', 'lib', 'canonical.mjs');
const MATRIX_REACT_VIEWS_DIR = path.join(MATRIX_DIR, 'node_modules', 'react-dom', 'matrix');
const MATRIX_REACT_ENTRY_PATH = path.join(MATRIX_DIR, 'node_modules', 'react-dom', 'matrix-entry.mjs');
const STANDALONE_CASES_DIR = path.join(REPO_ROOT, 'oracle', 'standalone-diff', 'cases');
const CORE_TESTS_DIR = path.join(REPO_ROOT, 'examples', 'core-tests');
const BISECT_FN_SCRIPT = path.join(SCRIPT_DIR, 'bisect-fn.mjs');
const COMPILE_CORE_SCRIPT = path.join(SCRIPT_DIR, 'compile_core.sh');
const RUN_ESM_SCRIPT = path.join(SCRIPT_DIR, 'run-esm.sh');

export const FAST_PORTS = ['chess-perft', 'fflate', 'zod', 'acorn'];
export const EXTRA_PORTS = ['chess-perft', 'dioxus', 'leptos', 'fingerprintjs'];
export const MATRIX_SCOPES = ['fast', 'node', 'all'];
export const DEFAULT_PROFILES = ['dev', 'release-speed', 'release-size', 'release-fast'];
const KNOWN_CORPORA = ['standalone', 'core', 'ports', 'all'];
const KNOWN_PROFILES = new Set([
  'dev',
  'release-fast',
  'release-speed',
  'release-size',
  'release-speed-mir-inline',
]);

let cachedMatrixCatalog = null;

export function loadMatrixCatalog() {
  if (cachedMatrixCatalog) return cachedMatrixCatalog;
  const manifestPath = path.join(MATRIX_DIR, 'matrix.json');
  const raw = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const libraries = raw.libraries ?? {};
  const ports = raw.ports ?? {};
  const rustLibs = Object.keys(libraries).filter(
    (id) => Array.isArray(ports[id]) && ports[id].includes('rust'),
  );
  const nodeLibs = rustLibs.filter(
    (id) => Array.isArray(libraries[id]?.environments) && libraries[id].environments.includes('node'),
  );
  const browserLibs = rustLibs.filter((id) => !nodeLibs.includes(id));
  const runtimeGlobals = raw.languages?.rust?.runtimeGlobals ?? [];
  cachedMatrixCatalog = {
    libraries,
    rustLibs,
    nodeLibs,
    browserLibs,
    runtimeGlobals,
  };
  return cachedMatrixCatalog;
}

export function resolveMatrixScope(scope = 'fast') {
  const catalog = loadMatrixCatalog();
  if (scope === 'fast') {
    return [...FAST_PORTS];
  }
  if (scope === 'node') {
    return [...catalog.nodeLibs, ...EXTRA_PORTS];
  }
  if (scope === 'all') {
    return [...catalog.rustLibs, ...EXTRA_PORTS];
  }
  throw new Error(`invalid --matrix-scope '${scope}'; expected one of: ${MATRIX_SCOPES.join(', ')}`);
}

export const ALL_PORTS = resolveMatrixScope('all');

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function deterministicSamplePorts(ports, maxPorts, seed) {
  if (maxPorts === null || maxPorts === undefined || maxPorts >= ports.length) {
    return [...ports];
  }
  const copy = [...ports];
  const rng = mulberry32(((seed >>> 0) ^ 0x9e3779b9) >>> 0);
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, maxPorts);
}

function printHelp() {
  console.log(`Usage: node scripts/emi-fuzz.mjs [options]

Runs IR-level EMI (Orion/Athena/Hermes) differential fuzzing across real ports,
standalone differential cases, and/or core tests. Builds each unmutated baseline
with MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1, then recompiles under K
MIRES_EMI_SEED seeds and asserts byte-identical output and zero witness failures.

Options:
  --corpus <standalone|core|ports|all>  Target corpus (default: all)
  --matrix-scope <fast|node|all>        Ports scope when --ports is omitted (default: fast=${FAST_PORTS.join(',')};
                                        node=all 26 Node-eligible matrix ports + chess-perft,dioxus,leptos,fingerprintjs;
                                        all=all 37 matrix ports + chess-perft,dioxus,leptos,fingerprintjs)
  --max-ports <M>                       Deterministically shuffle & sample M ports using --seed
  --ports <csv>                         Explicit ports subset (accepts any of the ${ALL_PORTS.length} ports)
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
    matrixScope: 'fast',
    matrixScopeExplicit: false,
    maxPorts: null,
    ports: [...FAST_PORTS],
    portsExplicit: false,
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
    } else if (arg === '--matrix-scope' || eqVal('--matrix-scope') !== null) {
      opts.matrixScope = eqVal('--matrix-scope') ?? next();
      opts.matrixScopeExplicit = true;
    } else if (arg === '--max-ports' || eqVal('--max-ports') !== null) {
      opts.maxPorts = Number.parseInt(eqVal('--max-ports') ?? next(), 10);
    } else if (arg === '--ports' || eqVal('--ports') !== null) {
      opts.ports = splitCsv(eqVal('--ports') ?? next());
      opts.portsExplicit = true;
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
  if (!MATRIX_SCOPES.includes(opts.matrixScope)) {
    throw new Error(`invalid --matrix-scope '${opts.matrixScope}'; expected one of: ${MATRIX_SCOPES.join(', ')}`);
  }
  if (opts.maxPorts !== null && (!Number.isInteger(opts.maxPorts) || opts.maxPorts < 1)) {
    throw new Error('--max-ports must be a positive integer');
  }
  const knownPorts = new Set(ALL_PORTS);
  if (opts.portsExplicit) {
    if (opts.ports.length === 0) {
      throw new Error('--ports must select at least one port');
    }
    for (const p of opts.ports) {
      if (!knownPorts.has(p)) {
        throw new Error(`unknown port '${p}'; expected one of: ${ALL_PORTS.join(', ')}`);
      }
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

export function selectPorts(opts) {
  let pool;
  if (opts.portsExplicit) {
    pool = [...opts.ports];
  } else if (opts.matrixScopeExplicit) {
    pool = resolveMatrixScope(opts.matrixScope);
  } else if ((opts.only ?? []).length > 0) {
    pool = resolveMatrixScope('all');
  } else {
    pool = [...FAST_PORTS];
  }
  const filtered = pool.filter((w) => matchesOnly(w, opts.only ?? []));
  return deterministicSamplePorts(filtered, opts.maxPorts ?? null, opts.seed ?? 1);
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

function summarizeCompileStderr(stderr, maxLen = 1200) {
  const trimmed = stderr.trim();
  if (trimmed.length <= maxLen) return trimmed;
  const lines = trimmed.split('\n');
  const interesting = lines.filter((line) =>
    /error:|RecordedWitnessError|\[witness\]|panicked at|cannot lower/i.test(line),
  );
  if (interesting.length > 0) {
    const joined = interesting.slice(-8).join('\n');
    if (joined.length <= maxLen) return joined;
    return joined.slice(-maxLen);
  }
  return trimmed.slice(-maxLen);
}

function describeCanonicalDiff(baselineStr, actualStr) {
  try {
    const left = JSON.parse(baselineStr);
    const right = JSON.parse(actualStr);
    if (
      left &&
      right &&
      typeof left === 'object' &&
      typeof right === 'object' &&
      !Array.isArray(left) &&
      !Array.isArray(right)
    ) {
      const keys = [...new Set([...Object.keys(left), ...Object.keys(right)])];
      const diffs = [];
      for (const key of keys) {
        const l = JSON.stringify(left[key]);
        const r = JSON.stringify(right[key]);
        if (l !== r) {
          diffs.push({ key, l, r });
        }
      }
      if (diffs.length > 0) {
        const first = diffs[0];
        return `${diffs.length} key(s) differed (first=${first.key}: baseline=${String(first.l).slice(0, 140)} vs emi=${String(first.r).slice(0, 140)})`;
      }
    }
  } catch {
    // Fall through to raw string diff.
  }
  let idx = 0;
  const limit = Math.min(baselineStr.length, actualStr.length);
  while (idx < limit && baselineStr.charCodeAt(idx) === actualStr.charCodeAt(idx)) idx += 1;
  const from = Math.max(0, idx - 40);
  return `diff@${idx}: baseline=${baselineStr.slice(from, idx + 120)} vs emi=${actualStr.slice(from, idx + 120)}`;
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

function killProcessGroup(pid, signal) {
  if (!pid) return;
  try {
    if (process.platform !== 'win32') {
      process.kill(-pid, signal);
    } else {
      process.kill(pid, signal);
    }
  } catch {
    // Process already exited.
  }
}

function execAsync(cmd, args, cwd, extraEnv = {}, timeoutMs = 180_000) {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd,
      env: makeBaseEnv(extraEnv),
      detached: process.platform !== 'win32',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const maxBytes = 64 * 1024 * 1024;
    const outChunks = [];
    const errChunks = [];
    let outLen = 0;
    let errLen = 0;
    let timedOut = false;
    let settled = false;
    let killTimer = null;

    const finish = (ok, status, killed, extraErr = '') => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (killTimer) clearTimeout(killTimer);
      const stdout = Buffer.concat(outChunks).toString('utf8');
      const stderr = Buffer.concat(errChunks).toString('utf8') + extraErr;
      resolve({ ok, status, killed, stdout, stderr });
    };

    child.stdout?.on('data', (chunk) => {
      if (outLen < maxBytes) {
        outChunks.push(chunk);
        outLen += chunk.length;
      }
    });
    child.stderr?.on('data', (chunk) => {
      if (errLen < maxBytes) {
        errChunks.push(chunk);
        errLen += chunk.length;
      }
    });
    child.on('error', (err) => {
      finish(false, typeof err?.code === 'number' ? err.code : 1, false, `\n${err.message}`);
    });
    child.on('close', (code, signal) => {
      const ok = !timedOut && code === 0 && !signal;
      const suffix = timedOut ? `\n[emi-fuzz] timed out after ${timeoutMs}ms (killed process group)` : '';
      finish(ok, typeof code === 'number' ? code : 1, timedOut || Boolean(signal), suffix);
    });

    const timer = setTimeout(() => {
      timedOut = true;
      killProcessGroup(child.pid, 'SIGTERM');
      killTimer = setTimeout(() => {
        killProcessGroup(child.pid, 'SIGKILL');
      }, 2_000);
    }, timeoutMs);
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
// Ports Staging & Execution (37 matrix ports + chess-perft, dioxus, leptos, fingerprintjs)
// ---------------------------------------------------------------------------

function resolveAcornModulePath() {
  const candidates = [
    path.join(REPO_ROOT, 'node_modules', 'acorn', 'dist', 'acorn.mjs'),
    path.join(MATRIX_DIR, 'node_modules', 'acorn', 'dist', 'acorn.mjs'),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) return realpathSync(candidate);
  }
  return null;
}

function hydrateLibraryIfNeeded(workload) {
  if (workload === 'acorn') {
    const acornLibDir = path.join(MATRIX_DIR, 'libraries', 'acorn');
    const corpusPath = path.join(acornLibDir, 'corpus.json');
    const restrictedPath = path.join(acornLibDir, 'restricted', 'acorn.mjs');
    const makeScript = path.join(acornLibDir, 'corpus', 'make.mjs');
    const prepareScript = path.join(acornLibDir, 'prepare.mjs');
    if (!existsSync(corpusPath) && existsSync(makeScript)) {
      const res = spawnSync(process.execPath, [makeScript], { cwd: acornLibDir, encoding: 'utf8' });
      if (res.status !== 0 && !existsSync(corpusPath)) {
        throw new Error(`acorn corpus/make.mjs failed:\n${res.stderr}`);
      }
    }
    if (!existsSync(restrictedPath) && existsSync(prepareScript)) {
      const res = spawnSync(process.execPath, [prepareScript], { cwd: acornLibDir, encoding: 'utf8' });
      if (res.status !== 0 && !existsSync(corpusPath)) {
        throw new Error(`acorn prepare.mjs failed:\n${res.stderr}`);
      }
    }
  } else if (workload === 'excalidraw') {
    const exDir = path.join(MATRIX_DIR, 'libraries', 'excalidraw');
    const upstreamPath = path.join(exDir, 'upstream.mjs');
    const prepareScript = path.join(exDir, 'prepare.mjs');
    if (!existsSync(upstreamPath) && existsSync(prepareScript)) {
      const res = spawnSync(process.execPath, [prepareScript], { cwd: exDir, encoding: 'utf8' });
      if (res.status !== 0 && !existsSync(upstreamPath)) {
        throw new Error(`excalidraw prepare.mjs failed:\n${res.stderr}`);
      }
    }
  }
}

function stagePortCrate(workload, workDir, catalog = loadMatrixCatalog()) {
  if (workload === 'dioxus' || workload === 'leptos') {
    const pkg = workload === 'dioxus' ? 'bench_dioxus' : 'bench_leptos';
    return {
      workload,
      kind: 'bench',
      pkg,
      crateName: pkg,
      manifestPath: path.join(BENCH_DIR, 'Cargo.toml'),
      panic: 'abort',
      react: false,
      networkGuard: 'blocked',
      allowedGlobals: catalog.runtimeGlobals,
    };
  }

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
      kind: 'chess-perft',
      pkg: null,
      crateName,
      manifestPath: path.join(crateDir, 'Cargo.toml'),
      panic: 'abort',
      react: false,
      networkGuard: 'blocked',
      allowedGlobals: catalog.runtimeGlobals,
    };
  }

  if (workload === 'fingerprintjs') {
    const crateName = 'fingerprintjs_rust_boundary';
    const entryPath = path.join(FINGERPRINTJS_DIR, 'src', 'entry.rs');
    const frozenPath = path.join(FINGERPRINTJS_DIR, 'oracle', 'frozen.json');
    const frozen = JSON.parse(readFileSync(frozenPath, 'utf8'));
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
fingerprintjs-rust-experiment = { path = ${JSON.stringify(FINGERPRINTJS_DIR)} }
`,
    );
    return {
      workload,
      kind: 'fingerprintjs',
      pkg: null,
      crateName,
      manifestPath: path.join(crateDir, 'Cargo.toml'),
      panic: 'abort',
      react: false,
      networkGuard: 'blocked',
      allowedGlobals: catalog.runtimeGlobals,
      frozenSources: frozen.sources,
    };
  }

  const libMeta = catalog.libraries[workload];
  if (!libMeta) {
    throw new Error(`unknown port '${workload}'`);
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

  const isNode = Array.isArray(libMeta.environments) && libMeta.environments.includes('node');
  const react = Boolean(portJson.react);
  const networkGuard = libMeta.runtimeGuard?.network === 'allowed' ? 'allowed' : 'blocked';

  if (isNode) {
    hydrateLibraryIfNeeded(workload);
  } else if (react && !existsSync(MATRIX_REACT_VIEWS_DIR)) {
    throw new Error(
      `missing React matrix views for port '${workload}' (${MATRIX_REACT_VIEWS_DIR}); run \`npm ci --ignore-scripts && npm ci --prefix experiments/library-matrix --ignore-scripts && node experiments/library-matrix/tools/prepare-references.mjs\` first.`,
    );
  }

  const corpusPath = isNode ? path.resolve(MATRIX_DIR, libMeta.corpus) : null;
  if (corpusPath && !existsSync(corpusPath)) {
    throw new Error(
      `missing corpus for port '${workload}': ${corpusPath}; run \`npm ci --prefix experiments/library-matrix --ignore-scripts && node experiments/library-matrix/tools/prepare-references.mjs\` first.`,
    );
  }
  const normalisationPath =
    isNode && libMeta.normalisation?.module ? path.resolve(MATRIX_DIR, libMeta.normalisation.module) : null;

  return {
    workload,
    kind: isNode ? 'matrix-node' : 'matrix-browser',
    pkg: null,
    crateName,
    manifestPath: path.join(crateDir, 'Cargo.toml'),
    panic: 'abort',
    react,
    reactViewsDir: react ? realpathSync(MATRIX_REACT_VIEWS_DIR) : null,
    reactEntryPath: react ? realpathSync(MATRIX_REACT_ENTRY_PATH) : null,
    networkGuard,
    allowedGlobals: catalog.runtimeGlobals,
    corpusPath: corpusPath ? realpathSync(corpusPath) : null,
    normalisationPath: normalisationPath ? realpathSync(normalisationPath) : null,
    output: libMeta.output ?? { form: 'json', async: false },
  };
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
      ...(spec.pkg ? ['-p', spec.pkg] : []),
      '--mires-root',
      REPO_ROOT,
      '--profile',
      cargoProfile,
      '--no-dev-esm',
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

function buildPortEvalRunnerCode(spec, mjsPath) {
  const realMjs = realpathSync(mjsPath);
  const cfg = {
    workload: spec.workload,
    kind: spec.kind,
    mjsPath: realMjs,
    portUrl: pathToFileURL(realMjs).href,
    acornModulePath: resolveAcornModulePath(),
    canonicalPath: spec.kind === 'matrix-node' ? realpathSync(MATRIX_CANONICAL_PATH) : null,
    corpusPath: spec.corpusPath ?? null,
    normalisationPath: spec.normalisationPath ?? null,
    output: spec.output ?? { form: 'json', async: false },
    react: Boolean(spec.react),
    reactViewsDir: spec.reactViewsDir ?? null,
    reactEntryPath: spec.reactEntryPath ?? null,
    networkGuard: spec.networkGuard ?? 'blocked',
    allowedGlobals: spec.allowedGlobals ?? [],
    frozenSources: spec.frozenSources ?? null,
  };

  return `
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const cfg = ${JSON.stringify(cfg)};

function sha256Text(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

// 1. ES module syntax & static/dynamic import validation via acorn.
const sourceCode = readFileSync(cfg.mjsPath, 'utf8');
if (cfg.acornModulePath) {
  const { parse } = await import(pathToFileURL(cfg.acornModulePath).href);
  const tree = parse(sourceCode, { sourceType: 'module', ecmaVersion: 'latest' });
  const imports = [];
  const walk = (node) => {
    if (!node || typeof node.type !== 'string') return;
    if (node.type === 'ImportExpression') imports.push('import()');
    for (const value of Object.values(node)) {
      if (Array.isArray(value)) value.forEach(walk);
      else if (value && typeof value === 'object' && typeof value.type === 'string') walk(value);
    }
  };
  for (const node of tree.body) {
    if (node.type === 'ImportDeclaration') imports.push(node.source.value);
    if ((node.type === 'ExportNamedDeclaration' || node.type === 'ExportAllDeclaration') && node.source) {
      imports.push(node.source.value);
    }
  }
  walk(tree);
  const badImports = cfg.react
    ? imports.filter((spec) => spec === 'import()' || !/^react(-dom)?(\\/|$)/.test(spec))
    : imports;
  if (badImports.length > 0) {
    throw new Error(\`\${cfg.workload}: disallowed ES module imports: [\${badImports.join(', ')}]\`);
  }
}

// Preload canonical helpers & corpus before activating runtime guard.
const canonicalMod = cfg.canonicalPath ? await import(pathToFileURL(cfg.canonicalPath).href) : null;
const normalise = cfg.normalisationPath
  ? (await import(pathToFileURL(cfg.normalisationPath).href)).apply
  : (v) => v;
const corpus = cfg.corpusPath ? JSON.parse(readFileSync(cfg.corpusPath, 'utf8')) : null;

// 2. Runtime guard (matching library-matrix check-cell.mjs).
let portPhase = false;
const moduleLoads = [];
const networkViolations = [];
const unhandled = [];
const GUARD = 'mires runtime guard';

const reactViewsDir = cfg.reactViewsDir ?? null;
const reactViewPrefix = reactViewsDir ? pathToFileURL(reactViewsDir + path.sep).href : null;
const reactEntryUrl = cfg.reactEntryPath ? pathToFileURL(cfg.reactEntryPath).href : null;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (portPhase && cfg.react && reactViewsDir && /^react(-dom)?(\\/|$)/.test(specifier)) {
      const target = path.join(reactViewsDir, \`\${specifier.replace('/', '--')}.mjs\`);
      return { url: pathToFileURL(target).href, shortCircuit: true };
    }
    const resolved = nextResolve(specifier, context);
    if (portPhase) {
      const allowedReact =
        cfg.react &&
        ((reactEntryUrl && resolved.url === reactEntryUrl) ||
          (reactViewPrefix && resolved.url.startsWith(reactViewPrefix)));
      if (resolved.url !== cfg.portUrl && !allowedReact) {
        moduleLoads.push(\`\${specifier.slice(0, 120)} (resolved \${resolved.url})\`);
        throw new Error(\`\${GUARD}: disallowed module load '\${specifier}'\`);
      }
    }
    return resolved;
  },
});

const internals = ['getBuiltinModule', 'binding', '_linkedBinding', 'dlopen'];
const originalInternals = Object.fromEntries(internals.map((name) => [name, process[name]]));
function stubInternals(active) {
  for (const name of internals) {
    if (typeof originalInternals[name] !== 'function') continue;
    process[name] = active
      ? (arg) => {
          const rec = \`process.\${name}(\${String(arg?.id ?? arg).slice(0, 80)})\`;
          moduleLoads.push(rec);
          throw new Error(\`\${GUARD}: \${rec}\`);
        }
      : originalInternals[name];
  }
}

process.on('unhandledRejection', (reason) => {
  unhandled.push(String(reason?.message ?? reason).slice(0, 300));
});
process.on('uncaughtException', (err) => {
  unhandled.push(String(err?.message ?? err).slice(0, 300));
});

const HOST_INTERNAL = /^@@(?:undici|nodejs)\\./;
function globalNames() {
  return new Set([
    ...Object.getOwnPropertyNames(globalThis),
    ...Object.getOwnPropertySymbols(globalThis).map((sym) => \`@@\${sym.description ?? ''}\`),
  ]);
}

function guardNetwork() {
  if (cfg.networkGuard === 'allowed') return () => {};
  const restores = [];
  const blocked = (name) =>
    function () {
      networkViolations.push(name);
      throw new Error(\`\${GUARD}: \${name} called\`);
    };
  const replace = (owner, key, name) => {
    if (!owner || typeof owner[key] !== 'function') return;
    const own = Object.prototype.hasOwnProperty.call(owner, key);
    const orig = owner[key];
    owner[key] = blocked(name);
    restores.push(() => {
      if (own) owner[key] = orig;
      else delete owner[key];
    });
  };
  replace(globalThis, 'fetch', 'fetch');
  replace(globalThis, 'XMLHttpRequest', 'XMLHttpRequest');
  replace(globalThis, 'WebSocket', 'WebSocket');
  replace(globalThis, 'EventSource', 'EventSource');
  if (globalThis.navigator) replace(globalThis.navigator, 'sendBeacon', 'navigator.sendBeacon');
  return () => {
    for (const restore of restores.reverse()) restore();
  };
}

let restoreNetwork = () => {};
let results = {};

try {
  if (cfg.kind === 'fingerprintjs') {
    const ssrGlobals = ['window', 'document', 'navigator', 'screen', 'location', 'self'];
    const savedDescriptors = new Map();
    for (const name of ssrGlobals) {
      savedDescriptors.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
      Object.defineProperty(globalThis, name, {
        configurable: true,
        get() {
          throw new Error(\`fingerprintjs touched browser global during import: \${name}\`);
        },
      });
    }
    let mod;
    try {
      portPhase = true;
      stubInternals(true);
      mod = await import(cfg.portUrl);
    } finally {
      portPhase = false;
      stubInternals(false);
      for (const name of ssrGlobals) {
        const desc = savedDescriptors.get(name);
        if (desc) Object.defineProperty(globalThis, name, desc);
        else delete globalThis[name];
      }
    }

    const murmur = mod.fpMurmurX64Hash128 ?? mod.fp_murmur_x64_hash128;
    const hashComp = mod.fpHashComponents ?? mod.fp_hash_components;
    const debugStr = mod.fpComponentsToDebugString ?? mod.fp_components_to_debug_string;
    const transformSrc = mod.fpTransformSource ?? mod.fp_transform_source;
    const fpSources = mod.fpSources ?? mod.fp_sources;
    for (const [k, fn] of [
      ['fpMurmurX64Hash128', murmur],
      ['fpHashComponents', hashComp],
      ['fpComponentsToDebugString', debugStr],
      ['fpTransformSource', transformSrc],
      ['fpSources', fpSources],
    ]) {
      if (typeof fn !== 'function') {
        throw new Error(\`fingerprintjs bundle missing \${k} export\`);
      }
    }

    const nonAscii = [...'Hello, world, hi']
      .map((ch) => String.fromCodePoint(ch.codePointAt(0) + 256))
      .join('');
    const goldenMurmur = [
      ['Hello, world, hi', 0, '9a66b4567d520770dc8eaf9a508ecf1b'],
      ['Hello, world, h', 0, '4552c6409e0a7bd3b0f9eb318bb35f05'],
      ['Hello, world, hi!', 0, 'dce3e02d43da4d2374e84e484c566492'],
      ['Hello, world, hi, Hello, world, hi', 0, 'd49c261c833b671870b471c42df4dbf0'],
      ['hello', 0, 'cbd8a7b341bd9b025b1e906a48ae1d19'],
      [nonAscii, 0, '460892d2cab76edff07f62a97e106f6b'],
    ];
    const murmurResults = {};
    for (const [input, seed, want] of goldenMurmur) {
      const got = murmur(input, seed);
      if (got !== want) {
        throw new Error(\`fingerprintjs murmur mismatch for \${JSON.stringify(input)}: got \${got}, expected \${want}\`);
      }
      murmurResults[input] = got;
    }
    murmurResults.empty_0 = murmur('', 0);
    murmurResults.seeded_31 = murmur('mires-fingerprint-kernel', 31);
    murmurResults.seeded_max = murmur('mires-fingerprint-kernel', 0xffffffff);
    murmurResults.surrogate = murmur('a\\ud800b', 0);
    if (murmurResults.surrogate !== murmur('a\\ufffdb', 0)) {
      throw new Error('fingerprintjs unpaired surrogate mismatch');
    }

    const canonComp = {
      z: { value: undefined },
      'b|c:d\\\\e': { value: [1, true] },
      a: { error: new Error('boom') },
    };
    const canonHash = hashComp(canonComp);
    const canonDirect = murmur('a:error|b\\\\|c\\\\:d\\\\\\\\e:[1,true]|z:undefined', 0);
    if (canonHash !== canonDirect) {
      throw new Error(\`fingerprintjs canonical hash mismatch: \${canonHash} !== \${canonDirect}\`);
    }

    const utf16Comp = { '\\ue000': { value: 1 }, '\\u{10000}': { value: 2 } };
    const utf16Hash = hashComp(utf16Comp);
    const utf16Direct = murmur('\\u{10000}:2|\\ue000:1', 0);
    if (utf16Hash !== utf16Direct) {
      throw new Error(\`fingerprintjs UTF-16 key sort hash mismatch: \${utf16Hash} !== \${utf16Direct}\`);
    }

    const err = new Error('deterministic failure');
    err.name = 'KernelError';
    err.stack = 'KernelError: deterministic failure\\n    at kernel:1:1';
    err.code = 42;
    const richComponents = {
      platform: { value: 'MacIntel', duration: 1 },
      languages: { value: [['en-US'], ['en']], duration: 2 },
      failed: { error: err, duration: 3 },
      'k:v|x\\\\y': { value: { nested: [1, 2, null, false, 'ok'] }, duration: 4 },
    };
    const richHash = hashComp(richComponents);
    const debugOutput = debugStr(richComponents);

    const transformedVal = transformSrc(
      () => 21,
      (v) => v * 2,
    )();
    if (transformedVal !== 42) {
      throw new Error(\`fingerprintjs transformSource mismatch: got \${transformedVal}, expected 42\`);
    }

    const sourceKeys = Object.keys(fpSources());
    if (cfg.frozenSources && JSON.stringify(sourceKeys) !== JSON.stringify(cfg.frozenSources)) {
      throw new Error(
        \`fingerprintjs sources mismatch: got \${sourceKeys.length} keys, expected \${cfg.frozenSources.length}\`,
      );
    }

    results = {
      murmurResults,
      canonHash,
      utf16Hash,
      richHash,
      debugOutput,
      transformedVal,
      sourceKeys,
    };
  } else {
    restoreNetwork = guardNetwork();
    const globalsBefore = globalNames();
    portPhase = true;
    stubInternals(true);

    const mod = await import(cfg.portUrl);

    if (cfg.kind === 'chess-perft') {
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
    } else if (cfg.kind === 'bench') {
      const benchChecksum = mod.bench_checksum ?? mod.benchChecksum;
      const benchRun = mod.bench_run ?? mod.benchRun;
      if (typeof benchChecksum !== 'function' || typeof benchRun !== 'function') {
        throw new Error(\`\${cfg.workload} bundle missing bench_checksum / bench_run exports\`);
      }
      results = {
        checksum: benchChecksum() >>> 0,
        batch5: benchRun(5) >>> 0,
      };
    } else if (cfg.kind === 'matrix-browser') {
      const runFn = mod.matrixRun ?? mod.matrix_run;
      if (typeof runFn !== 'function') {
        throw new Error(\`\${cfg.workload} bundle missing matrixRun / matrix_run export\`);
      }
      results = {
        kind: 'browser-guard',
        exports: Object.keys(mod).sort(),
        syntaxOk: true,
        guardOk: true,
      };
    } else if (cfg.kind === 'matrix-node') {
      const runFn = mod.matrixRun ?? mod.matrix_run;
      if (typeof runFn !== 'function') {
        throw new Error(\`\${cfg.workload} bundle missing matrixRun / matrix_run export\`);
      }
      const { canonicalText, inputState, isThenable } = canonicalMod;
      for (const entry of corpus.cases ?? []) {
        const input = structuredClone(entry.input);
        let value;
        let threw = false;
        let errorChannel = null;
        let thrownErr = null;
        try {
          value = runFn(input);
        } catch (err) {
          threw = true;
          errorChannel = 'sync';
          thrownErr = err;
        }
        if (!threw) {
          const thenable = isThenable(value);
          if (thenable !== Boolean(cfg.output.async)) {
            if (thenable) Promise.resolve(value).catch(() => {});
            throw new Error(
              \`\${cfg.workload} \${entry.id}: async contract mismatch (expected async=\${Boolean(cfg.output.async)}, got thenable=\${thenable})\`,
            );
          }
          if (thenable) {
            try {
              value = await value;
            } catch (err) {
              threw = true;
              errorChannel = 'async';
              thrownErr = err;
            }
          }
        }
        const inputSha256 = sha256Text(inputState(input));
        if (threw) {
          results[entry.id] = {
            ok: false,
            errorChannel,
            error: String(thrownErr && thrownErr.message ? thrownErr.message : thrownErr),
            inputSha256,
          };
        } else {
          const text = canonicalText(normalise(value), cfg.output.form);
          results[entry.id] = {
            ok: true,
            len: text.length,
            sha256: sha256Text(text),
            inputSha256,
          };
        }
      }
    } else {
      throw new Error(\`unknown port kind: \${cfg.kind}\`);
    }

    portPhase = false;
    stubInternals(false);
    restoreNetwork();
    restoreNetwork = () => {};

    const allowed = new Set(cfg.allowedGlobals ?? []);
    const newGlobals = [...globalNames()].filter(
      (name) => !globalsBefore.has(name) && !allowed.has(name) && !HOST_INTERNAL.test(name),
    );
    if (newGlobals.length > 0) {
      throw new Error(\`\${cfg.workload}: runtime guard leaked globals: [\${newGlobals.join(', ')}]\`);
    }
  }
} finally {
  portPhase = false;
  stubInternals(false);
  restoreNetwork();
}

await new Promise((r) => setTimeout(r, 50));
if (moduleLoads.length > 0) {
  throw new Error(\`\${cfg.workload}: runtime guard module load violations: \${moduleLoads.join('; ')}\`);
}
if (networkViolations.length > 0) {
  throw new Error(\`\${cfg.workload}: runtime guard network violations: \${networkViolations.join('; ')}\`);
}
if (unhandled.length > 0) {
  throw new Error(\`\${cfg.workload}: unhandled async errors: \${unhandled.join('; ')}\`);
}

process.stdout.write(JSON.stringify(results));
`;
}

function writePortEvalRunner(runnerPath, spec, mjsPath) {
  writeFileSync(runnerPath, buildPortEvalRunnerCode(spec, mjsPath), 'utf8');
}

async function buildAndRunPort(spec, profile, outDir, targetDir, runnerDir, opts, emiSpec) {
  cleanLeafFingerprints(targetDir, spec.crateName);
  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });

  const { args, extraEnv } = portCargoArgs(spec, profile, outDir, targetDir);
  if (emiSpec !== null) extraEnv.MIRES_EMI_SEED = emiSpec;

  const built = await execAsync(opts.cargoMires, args, REPO_ROOT, extraEnv, 300_000);
  if (!built.ok) {
    return {
      ok: false,
      stage: 'compile',
      detail: summarizeCompileStderr(built.stderr),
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
  writePortEvalRunner(runnerPath, spec, mjsPath);
  const run = await execAsync(process.execPath, [runnerPath], REPO_ROOT, {}, 180_000);
  if (!run.ok) {
    const errText = (run.stderr || run.stdout).trim();
    const isGuard = /runtime guard|disallowed ES module imports|touched browser global/i.test(errText);
    return {
      ok: false,
      stage: isGuard ? 'runtime_guard' : 'runtime',
      detail: errText.slice(-600),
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
  const targetFlag =
    task.corpus === 'ports'
      ? `--ports ${shellQuote(task.name)}`
      : `--only ${shellQuote(task.name)}`;
  return `${envPrefix} node scripts/emi-fuzz.mjs --corpus ${task.corpus} --profiles ${shellQuote(task.profile)} ${targetFlag} --seed ${task.seedNum} --seeds 1 --no-bisect`;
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
    acornModulePath: resolveAcornModulePath(),
    canonicalPath: task.portSpec?.kind === 'matrix-node' ? realpathSync(MATRIX_CANONICAL_PATH) : null,
  };

  const script = `#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const cfg = ${JSON.stringify(payload)};
const tmp = realpathSync(mkdtempSync(path.join(os.tmpdir(), 'mires-emi-bisect-')));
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
    mkdirSync(outDir, { recursive: true });
    const isMir = cfg.profile === 'release-speed-mir-inline';
    const cargoProfile = isMir ? 'release-speed' : cfg.profile;
    const ecmaTarget = cargoProfile === 'release-size' ? '2018' : '2020';
    const args = [
      'build',
      '--manifest-path',
      cfg.portSpec.manifestPath,
      ...(cfg.portSpec.pkg ? ['-p', cfg.portSpec.pkg] : []),
      '--mires-root',
      cfg.repoRoot,
      '--profile',
      cargoProfile,
      '--no-dev-esm',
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
    const mjsPath = path.join(outDir, \`\${cfg.portSpec.crateName}.mjs\`);
    if (!existsSync(mjsPath)) process.exit(1);
    const runnerPath = path.join(tmp, 'eval.mjs');
    const evalTemplate = ${JSON.stringify(
      task.portSpec
        ? buildPortEvalRunnerCode(task.portSpec, path.join(REPO_ROOT, 'scripts', 'emi-fuzz.mjs'))
        : '',
    )};
    const realMjs = realpathSync(mjsPath);
    const patched = evalTemplate.replace(
      /const cfg = \\{[^\\n]*\\};/,
      () => 'const cfg = ' + JSON.stringify({
        workload: cfg.portSpec.workload,
        kind: cfg.portSpec.kind,
        mjsPath: realMjs,
        portUrl: pathToFileURL(realMjs).href,
        acornModulePath: cfg.acornModulePath,
        canonicalPath: cfg.canonicalPath,
        corpusPath: cfg.portSpec.corpusPath ?? null,
        normalisationPath: cfg.portSpec.normalisationPath ?? null,
        output: cfg.portSpec.output ?? { form: 'json', async: false },
        react: Boolean(cfg.portSpec.react),
        reactViewsDir: cfg.portSpec.reactViewsDir ?? null,
        reactEntryPath: cfg.portSpec.reactEntryPath ?? null,
        networkGuard: cfg.portSpec.networkGuard ?? 'blocked',
        allowedGlobals: cfg.portSpec.allowedGlobals ?? [],
        frozenSources: cfg.portSpec.frozenSources ?? null,
      }) + ';',
    );
    writeFileSync(runnerPath, patched, 'utf8');
    const run = spawnSync(process.execPath, [runnerPath], {
      cwd: cfg.repoRoot,
      env,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024,
    });
    if (run.stderr) process.stderr.write(run.stderr);
    if (run.status !== 0) process.exit(1);
    process.exit((run.stdout ?? '') === cfg.baselineCanonical ? 0 : 1);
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
    const defaultFmt = cargoProfile === 'dev' ? 'full' : 'minimal';
    combos.add(`${cargoProfile}|abort|${defaultFmt}`);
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

  const catalog = loadMatrixCatalog();
  const corpora = opts.corpus === 'all' ? ['standalone', 'core', 'ports'] : [opts.corpus];
  const seedList = Array.from({ length: opts.seeds }, (_, idx) => opts.seed + idx);

  const workDir = realpathSync(mkdtempSync(path.join(os.tmpdir(), 'mires-emi-fuzz-')));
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
    const selectedPorts = corpora.includes('ports') ? selectPorts(opts) : [];

    if (corpora.includes('ports')) {
      for (const workload of selectedPorts) {
        const portSpec = stagePortCrate(workload, workDir, catalog);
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
          console.error(`  FAIL  ${itemTag} (baseline ${baseline.stage}): ${baseline.detail}`);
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
            : describeCanonicalDiff(baseline.canonical, run.canonical);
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
      matrixScope: opts.portsExplicit ? 'explicit' : opts.matrixScope,
      maxPorts: opts.maxPorts,
      selectedPorts,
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
