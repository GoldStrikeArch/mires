#!/usr/bin/env node
/**
 * Deterministic Mulberry32 swarm tester across randomized valid mires-link
 * pass/tier/profile combinations (`MIRES_DISABLE_PASSES`, `MIRES_JIR_PASSES`,
 * all 12 tier kill-switches, and all 4 profiles).
 *
 * Examples:
 *   node scripts/swarm-test.mjs --corpus standalone --seed 42 --configs 4 --fast
 *   node scripts/swarm-test.mjs --corpus core --seed 7 --configs 6 --only 11_fmt,21_vec -j 4
 *   node scripts/swarm-test.mjs --corpus matrix --seed 3 --configs 3 --only chess-perft,fflate
 *   node scripts/swarm-test.mjs --corpus all --full --seed 1 --configs 8 --json build/swarm.json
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
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const STANDALONE_DIR = path.join(REPO_ROOT, 'oracle', 'standalone-diff', 'cases');
const CORE_DIR = path.join(REPO_ROOT, 'examples', 'core-tests');
const MATRIX_DIR = path.join(REPO_ROOT, 'experiments', 'library-matrix');
const BENCH_DIR = path.join(REPO_ROOT, 'oracle', 'bench');
const FINGERPRINTJS_DIR = path.join(REPO_ROOT, 'experiments', 'fingerprintjs-rust');
const MATRIX_CANONICAL_PATH = path.join(MATRIX_DIR, 'tools', 'lib', 'canonical.mjs');
const MATRIX_REACT_VIEWS_DIR = path.join(MATRIX_DIR, 'node_modules', 'react-dom', 'matrix');
const MATRIX_REACT_ENTRY_PATH = path.join(MATRIX_DIR, 'node_modules', 'react-dom', 'matrix-entry.mjs');
const CARGO_MIRES = path.join(
  REPO_ROOT,
  'target',
  'release',
  process.platform === 'win32' ? 'cargo-mires.exe' : 'cargo-mires',
);
const MIRES_LINK = path.join(
  REPO_ROOT,
  'target',
  'release',
  process.platform === 'win32' ? 'mires-link.exe' : 'mires-link',
);

export const FAST_MATRIX_WORKLOADS = ['chess-perft', 'fflate', 'zod', 'acorn'];
export const EXTRA_MATRIX_WORKLOADS = ['chess-perft', 'dioxus', 'leptos', 'fingerprintjs'];
export const MATRIX_SCOPES = ['fast', 'node', 'all'];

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

export function resolveMatrixWorkloads(scope = 'fast') {
  const catalog = loadMatrixCatalog();
  if (scope === 'fast') {
    return [...FAST_MATRIX_WORKLOADS];
  }
  if (scope === 'node') {
    return [...catalog.nodeLibs, ...EXTRA_MATRIX_WORKLOADS];
  }
  if (scope === 'all') {
    return [...catalog.rustLibs, ...EXTRA_MATRIX_WORKLOADS];
  }
  throw new Error(`invalid --matrix-scope '${scope}'; expected fast, node, or all`);
}

export const MATRIX_WORKLOADS = resolveMatrixWorkloads('all');

export const ALL_PASS_GROUPS = [
  'loop_opt',
  'post_opt',
  'sroa',
  'fn_opt',
  'enum_repr',
  'soa_vec',
  'pod_flat',
  'i64_pair',
  'bstr_opt',
  'hoist_consts',
  'abi_flat',
];

export const ALL_JIR_PASSES = [
  'constprop',
  'pea',
  'dce',
  'slice-iter',
  'range',
  'inline',
  'devirt',
  'host-args',
];

export const ALL_PROFILES = ['dev', 'release-fast', 'release-speed', 'release-size'];

export const TIER_KILL_SWITCHES = [
  'MIRES_THIN_LTO',
  'MIRES_STR_PROVENANCE',
  'MIRES_FAT_STR_REGION',
  'MIRES_UTF16_STR',
  'MIRES_HOST_STR',
  'MIRES_NATIVE_RC',
  'MIRES_DISABLE_RC_CELL',
  'MIRES_WORLD2_RAW',
  'MIRES_FAST_DEV',
  'MIRES_NATIVE_VEC',
  'MIRES_NATIVE_STRING',
  'MIRES_UNBOXED_BOX',
];

const FAST_STANDALONE_NAMES = [
  'a3_title_case',
  'a7_own_enum',
  'b1_cell_vec',
  'c2_vec_of_rc',
  'c4_rc_dyn_weak',
  'c8_btree_map_reassigned',
  'c9_utf16_index',
  'd2_retain_structs',
  'd4_box_field',
  'd5_rc_array_make_mut',
  'f1_rc_cyclic_zst_arrays',
  'g01_option_slice_and_str_licm',
  'g04_hostbox_refcell_string_utf8',
  'g09_map_take_after_len',
  'h01_generic_trait_vtable_dispatch',
  'h05_rc_strong_weak_detach',
  'h09_hashmap_custom_eq_and_slice_ptr_keys',
  'h13_btreeset_unit_collections_and_zst_drop',
  'i01_rc_make_mut_weak_tier_pin',
  'i05_soa_vec_active_tier_pin',
  'i07_tier1_map_active_tier_pin',
  'i12_world2_active_tier_pin',
  'i13_unwind_rc_make_mut_clone_panic',
  'i24_union_inplace_write_and_pun',
];

const FAST_CORE_NAMES = [
  '01_option',
  '05_slice_index',
  '08_dyn',
  '09_closure',
  '11_fmt',
  '12_slice_iter',
  '14_str',
  '20_alloc_box',
  '21_vec',
  '22_string',
  '24_enum_repr',
  '29_rc',
  '30_hashmap',
  '37_native_vec',
  '38_native_string',
  '52_sroa',
  '65_flat_abi_spill',
  '81_bounds_range',
  '101_btree_map_nodes',
  '105_slice_iterator_cursor',
  '310_i64_pair_arith',
  '366_byte_views_wider_scalars',
  '413_bstr_chars_bytes_cursor',
  '419_native_vec_typed_array',
];

/**
 * Deterministic Mulberry32 PRNG returning floats in `[0, 1)`.
 */
export function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(rng, arr) {
  return arr[Math.floor(rng() * arr.length)];
}

function sampleSubset(rng, items, maxDropOrPick, prob) {
  const chosen = [];
  for (const item of items) {
    if (rng() < prob && chosen.length < maxDropOrPick) {
      chosen.push(item);
    }
  }
  return chosen;
}

/**
 * Generates one deterministic, semantically valid randomized compiler configuration.
 *
 * Uses strictly sound kill-switch values (`MIRES_STR_PROVENANCE` in `auto|fat`,
 * `MIRES_WORLD2_RAW` in `auto|pod|1`, and positive/negative boolean kill-switches for
 * optional optimization tiers) so every mismatch signals a genuine compiler bug.
 */
export function generateSwarmConfig(rng, index, { witness = true } = {}) {
  const profile = pick(rng, ALL_PROFILES);
  const env = {};

  // Randomized tier kill-switches.
  env.MIRES_THIN_LTO = rng() < 0.5 ? '1' : '0';
  env.MIRES_STR_PROVENANCE = rng() < 0.25 ? 'fat' : 'auto';
  env.MIRES_FAT_STR_REGION = rng() < 0.35 ? '0' : '1';
  env.MIRES_UTF16_STR = rng() < 0.3 ? '0' : '1';
  env.MIRES_HOST_STR = rng() < 0.3 ? '0' : '1';
  env.MIRES_NATIVE_RC = rng() < 0.3 ? '0' : '1';
  env.MIRES_DISABLE_RC_CELL = rng() < 0.3 ? '1' : '0';
  const w2Roll = rng();
  env.MIRES_WORLD2_RAW = w2Roll < 0.65 ? 'auto' : w2Roll < 0.85 ? 'pod' : '1';
  env.MIRES_FAST_DEV = rng() < 0.5 ? '1' : '0';
  env.MIRES_NATIVE_VEC = rng() < 0.3 ? '0' : '1';
  env.MIRES_NATIVE_STRING = rng() < 0.3 ? '0' : '1';
  env.MIRES_UNBOXED_BOX = rng() < 0.3 ? '0' : '1';

  // Randomized `MIRES_DISABLE_PASSES` subset across all 11 PassGroups.
  if (profile !== 'dev' && rng() < 0.8) {
    const disabled = sampleSubset(rng, ALL_PASS_GROUPS, 4, 0.22);
    if (disabled.length > 0) {
      env.MIRES_DISABLE_PASSES = disabled.join(',');
    }
  }

  // Randomized `MIRES_JIR_PASSES` subset across all 8 selectable JIR passes.
  if (profile !== 'dev' && rng() < 0.6) {
    const kept = ALL_JIR_PASSES.filter(() => rng() >= 0.22);
    env.MIRES_JIR_PASSES = kept.join(',');
  }

  // Witness checking: keep enabled unless `--no-witness` or exercising shipped `dev` + `fast_dev`
  // (where witness replay deliberately disables `fast_dev`).
  const exerciseFastDev = profile === 'dev' && env.MIRES_FAST_DEV === '1';
  const useWitness = witness && !exerciseFastDev;
  if (useWitness) {
    env.MIRES_WITNESS_CHECK = '1';
    env.MIRES_WITNESS_STRICT = '1';
  } else {
    env.MIRES_WITNESS_CHECK = '0';
  }

  return {
    index,
    profile,
    env,
  };
}

function printHelp() {
  console.log(`Usage: node scripts/swarm-test.mjs [options]

Deterministic Mulberry32 swarm tester across randomized valid combinations of
MIRES_DISABLE_PASSES, MIRES_JIR_PASSES, all 12 tier kill-switches, and profiles.

Options:
  --corpus <standalone|core|both|matrix|all>
                                   Fixture corpus to test (default: both; all=standalone+core+matrix)
  --matrix-scope <fast|node|all>   Matrix workload scope (default: fast=chess-perft,fflate,zod,acorn;
                                   node=all 26 Node-eligible matrix ports + chess-perft,dioxus,leptos,fingerprintjs;
                                   all=all 37 matrix ports + chess-perft,dioxus,leptos,fingerprintjs)
  --max-ports <M>                  Deterministically shuffle & sample M matrix ports using --seed
  --seed <N>                       Mulberry32 seed (default: 1)
  --configs <N>                    Random compiler configs per fixture (default: 3 fast, 8 full)
  --fast                           Use curated high-signal fixture subset (default)
  --full                           Run every fixture in the selected corpus
  --only <csv>                     Filter fixtures by exact name or substring
  -j, --jobs <N>                   Parallel workers (default: min(4, cpus))
  --no-witness                     Disable MIRES_WITNESS_CHECK=1 / MIRES_WITNESS_STRICT=1
  --json <path>                    Write structured JSON report to <path> ('-' for stdout)
  --keep-tmp                       Keep temporary work directory on exit
  -h, --help                       Show this help text
`);
}

function parseArgs(argv) {
  const defaultJobs = Math.min(4, Math.max(1, os.cpus().length > 2 ? 4 : 1));
  const opts = {
    corpus: 'both',
    matrixScope: 'fast',
    matrixScopeExplicit: false,
    maxPorts: null,
    seed: 1,
    configs: null,
    full: false,
    only: [],
    jobs: defaultJobs,
    witness: true,
    jsonPath: null,
    keepTmp: false,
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
    } else if (arg === '--corpus') {
      opts.corpus = next();
    } else if (arg.startsWith('--corpus=')) {
      opts.corpus = arg.slice('--corpus='.length);
    } else if (arg === '--matrix-scope') {
      opts.matrixScope = next();
      opts.matrixScopeExplicit = true;
    } else if (arg.startsWith('--matrix-scope=')) {
      opts.matrixScope = arg.slice('--matrix-scope='.length);
      opts.matrixScopeExplicit = true;
    } else if (arg === '--max-ports') {
      opts.maxPorts = Number.parseInt(next(), 10);
    } else if (arg.startsWith('--max-ports=')) {
      opts.maxPorts = Number.parseInt(arg.slice('--max-ports='.length), 10);
    } else if (arg === '--seed') {
      opts.seed = Number.parseInt(next(), 10);
    } else if (arg.startsWith('--seed=')) {
      opts.seed = Number.parseInt(arg.slice('--seed='.length), 10);
    } else if (arg === '--configs') {
      opts.configs = Number.parseInt(next(), 10);
    } else if (arg.startsWith('--configs=')) {
      opts.configs = Number.parseInt(arg.slice('--configs='.length), 10);
    } else if (arg === '--fast') {
      opts.full = false;
    } else if (arg === '--full') {
      opts.full = true;
    } else if (arg === '--only') {
      opts.only = next().split(',').map((s) => s.trim()).filter(Boolean);
    } else if (arg.startsWith('--only=')) {
      opts.only = arg.slice('--only='.length).split(',').map((s) => s.trim()).filter(Boolean);
    } else if (arg === '-j' || arg === '--jobs') {
      opts.jobs = Number.parseInt(next(), 10);
    } else if (arg.startsWith('--jobs=')) {
      opts.jobs = Number.parseInt(arg.slice('--jobs='.length), 10);
    } else if (arg === '--no-witness') {
      opts.witness = false;
    } else if (arg === '--json') {
      opts.jsonPath = next();
    } else if (arg.startsWith('--json=')) {
      opts.jsonPath = arg.slice('--json='.length);
    } else if (arg === '--keep-tmp') {
      opts.keepTmp = true;
    } else {
      throw new Error(`unknown option: ${arg}`);
    }
  }

  if (!['standalone', 'core', 'both', 'matrix', 'all'].includes(opts.corpus)) {
    throw new Error(
      `invalid --corpus '${opts.corpus}'; expected standalone, core, both, matrix, or all`,
    );
  }
  if (!MATRIX_SCOPES.includes(opts.matrixScope)) {
    throw new Error(
      `invalid --matrix-scope '${opts.matrixScope}'; expected ${MATRIX_SCOPES.join(', ')}`,
    );
  }
  if (opts.maxPorts !== null && (!Number.isInteger(opts.maxPorts) || opts.maxPorts < 1)) {
    throw new Error('--max-ports must be a positive integer');
  }
  if (!Number.isInteger(opts.seed)) {
    throw new Error('--seed must be an integer');
  }
  if (opts.configs === null) {
    opts.configs = opts.full ? 8 : 3;
  }
  if (!Number.isInteger(opts.configs) || opts.configs < 1) {
    throw new Error('--configs must be a positive integer');
  }
  if (!Number.isInteger(opts.jobs) || opts.jobs < 1) {
    throw new Error('--jobs must be a positive integer');
  }
  return opts;
}

function cleanBaseEnv(extra = {}) {
  const env = {
    ...process.env,
    MIRES_DAEMON_DISABLE: '1',
    MIRES_CACHE_DISABLE: '1',
    CARGO_BUILD_JOBS: '2',
    ...extra,
  };
  delete env.CARGO_INCREMENTAL;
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

function execAsync(cmd, args, cwd, extraEnv, timeoutMs = 120_000) {
  const env = cleanBaseEnv(extraEnv);
  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd,
      env,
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

    const finish = (ok, code, extraErr = '') => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (killTimer) clearTimeout(killTimer);
      const stdout = Buffer.concat(outChunks).toString('utf8');
      const stderr = Buffer.concat(errChunks).toString('utf8') + extraErr;
      resolve({ ok, code, stdout, stderr });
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
      finish(false, err?.code ?? 1, `\n${err.message}`);
    });
    child.on('close', (code, signal) => {
      const ok = !timedOut && code === 0 && !signal;
      const suffix = timedOut ? `\n[swarm-test] timed out after ${timeoutMs}ms (killed process group)` : '';
      finish(ok, code ?? (signal ? 1 : 0), suffix);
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

function shellQuote(val) {
  if (/^[A-Za-z0-9_.,:/=@+-]+$/.test(val)) {
    return val;
  }
  return `'${String(val).replaceAll("'", "'\\''")}'`;
}

function formatEnvPrefix(envObj) {
  const entries = [
    ['MIRES_DAEMON_DISABLE', '1'],
    ['MIRES_CACHE_DISABLE', '1'],
    ...Object.entries(envObj).sort(([a], [b]) => a.localeCompare(b)),
  ];
  return entries.map(([k, v]) => `${k}=${shellQuote(v)}`).join(' ');
}

function parseStandaloneDirectives(code) {
  const expectMatch = code.match(/^\/\/ expect:\s*(.+)$/m);
  const expectAbort = /^\/\/ expect-abort\s*$/m.test(code);
  const jsExprMatch = code.match(/^\/\/ js:\s*(.+)$/m);
  const panicMatch = code.match(/^\/\/ panic:\s*([a-z0-9_-]+)(?:,([a-z0-9_-]+))?\s*$/m);
  return {
    expect: expectMatch ? expectMatch[1].trim() : null,
    expectAbort,
    jsExpr: jsExprMatch ? jsExprMatch[1].trim() : null,
    panicMode: panicMatch ? panicMatch[1].trim() : null,
    panicFmt: panicMatch && panicMatch[2] ? panicMatch[2].trim() : null,
  };
}

function matchesOnly(name, filters) {
  if (filters.length === 0) return true;
  return filters.some((f) => name === f || name.includes(f));
}

function discoverStandaloneCases(opts) {
  if (!['standalone', 'both', 'all'].includes(opts.corpus)) return [];
  let names = readdirSync(STANDALONE_DIR)
    .filter((f) => f.endsWith('.rs'))
    .map((f) => f.slice(0, -3))
    .sort();
  if (opts.only.length > 0) {
    names = names.filter((n) => matchesOnly(n, opts.only));
  } else if (!opts.full) {
    const fastSet = new Set(FAST_STANDALONE_NAMES);
    names = names.filter((n) => fastSet.has(n));
  }
  return names;
}

function discoverCoreCases(opts) {
  if (!['core', 'both', 'all'].includes(opts.corpus)) return [];
  const panicAbort = process.env.MIRES_PANIC === 'abort';
  let names = readdirSync(CORE_DIR)
    .filter((f) => f.endsWith('.rs') && f !== 'prelude.rs')
    .map((f) => f.slice(0, -3))
    .filter((name) => {
      if (existsSync(path.join(CORE_DIR, `${name}.expect_fail`))) return false;
      if (!existsSync(path.join(CORE_DIR, `${name}.expected`))) return false;
      if (panicAbort && existsSync(path.join(CORE_DIR, `${name}.unwind_only`))) return false;
      return true;
    })
    .sort();
  if (opts.only.length > 0) {
    names = names.filter((n) => matchesOnly(n, opts.only));
  } else if (!opts.full) {
    const fastSet = new Set(FAST_CORE_NAMES);
    names = names.filter((n) => fastSet.has(n));
  }
  return names;
}

function deterministicSamplePorts(ports, maxPorts, seed) {
  if (maxPorts === null || maxPorts === undefined || maxPorts >= ports.length) {
    return [...ports];
  }
  const copy = [...ports];
  const rng = mulberry32(((seed >>> 0) ^ 0x9e3779b9) >>> 0);
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, maxPorts);
}

export function discoverMatrixCases(opts) {
  if (!['matrix', 'all'].includes(opts.corpus)) return [];
  const only = opts.only ?? [];
  const effectiveScope = opts.matrixScopeExplicit
    ? opts.matrixScope
    : only.length > 0
      ? 'all'
      : opts.matrixScope ?? 'fast';
  let names = resolveMatrixWorkloads(effectiveScope);
  if (only.length > 0) {
    names = names.filter((n) => matchesOnly(n, only));
  }
  return deterministicSamplePorts(names, opts.maxPorts ?? null, opts.seed ?? 1);
}

function sha256Text(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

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
    if ((!existsSync(corpusPath) || !existsSync(restrictedPath)) && existsSync(prepareScript)) {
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

function stageMatrixCrate(workload, runDir, catalog = loadMatrixCatalog()) {
  if (workload === 'dioxus' || workload === 'leptos') {
    mkdirSync(runDir, { recursive: true });
    const pkg = workload === 'dioxus' ? 'bench_dioxus' : 'bench_leptos';
    return {
      workload,
      kind: 'bench',
      pkg,
      crateName: pkg,
      manifestPath: path.join(BENCH_DIR, 'Cargo.toml'),
      react: false,
    };
  }

  const srcDir = path.join(runDir, 'src');
  mkdirSync(srcDir, { recursive: true });
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(runDir, 'rust-toolchain.toml'));

  if (workload === 'chess-perft') {
    const crateName = 'gate_chess_perft';
    writeFileSync(
      path.join(runDir, 'Cargo.toml'),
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
      manifestPath: path.join(runDir, 'Cargo.toml'),
      react: false,
    };
  }

  if (workload === 'fingerprintjs') {
    const crateName = 'fingerprintjs_rust_boundary';
    const entryPath = path.join(FINGERPRINTJS_DIR, 'src', 'entry.rs');
    writeFileSync(
      path.join(runDir, 'Cargo.toml'),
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
      manifestPath: path.join(runDir, 'Cargo.toml'),
      react: false,
    };
  }

  const libMeta = catalog.libraries[workload];
  if (!libMeta) {
    throw new Error(`unknown matrix workload: ${workload}`);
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
    path.join(runDir, 'Cargo.toml'),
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
  return {
    workload,
    kind: isNode ? 'matrix-node' : 'matrix-browser',
    pkg: null,
    crateName,
    manifestPath: path.join(runDir, 'Cargo.toml'),
    react: Boolean(portJson.react),
  };
}

async function buildNativeBenchOracle(workload, tmpRoot) {
  const pkg = workload === 'dioxus' ? 'bench_dioxus' : 'bench_leptos';
  const dir = path.join(tmpRoot, 'native-bench', workload);
  const srcDir = path.join(dir, 'src');
  mkdirSync(srcDir, { recursive: true });
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(dir, 'rust-toolchain.toml'));
  const benchLock = path.join(BENCH_DIR, 'Cargo.lock');
  if (existsSync(benchLock)) {
    copyFileSync(benchLock, path.join(dir, 'Cargo.lock'));
  }
  writeFileSync(
    path.join(dir, 'Cargo.toml'),
    `[package]
name = "native_oracle_${workload}"
version = "0.1.0"
edition = "2021"
publish = false

[workspace]

[dependencies]
${pkg} = { path = ${JSON.stringify(path.join(BENCH_DIR, pkg))} }
`,
  );
  writeFileSync(
    path.join(srcDir, 'main.rs'),
    `fn main() {
    let checksum = ${pkg}::run_once();
    let batch5 = ${pkg}::run_iters(5);
    println!("{{\\"checksum\\":{checksum},\\"batch5\\":{batch5}}}");
}
`,
  );
  const targetDir = path.join(tmpRoot, 'native-bench-target');
  const res = await execAsync(
    'cargo',
    ['run', '--release', '--quiet', '--target-dir', targetDir],
    dir,
    {},
    300_000,
  );
  if (!res.ok) {
    throw new Error(`native ${workload} oracle failed:\n${res.stderr}`);
  }
  const lines = res.stdout.trim().split('\n').filter(Boolean);
  return JSON.parse(lines[lines.length - 1]);
}

async function prepareMatrixOracle(workload, opts, tmpRoot, verifierPath, catalog = loadMatrixCatalog()) {
  const oracleDir = path.join(tmpRoot, 'matrix-oracles');
  mkdirSync(oracleDir, { recursive: true });
  const oraclePath = path.join(oracleDir, `${workload}.json`);
  const acornModulePath = resolveAcornModulePath();

  if (workload === 'chess-perft') {
    writeFileSync(
      oraclePath,
      JSON.stringify({
        workload: 'chess-perft',
        kind: 'chess-perft',
        acornModulePath,
        allowedGlobals: catalog.runtimeGlobals,
        expected: { '1': 20, '2': 400, '3': 8902, '4': 197281 },
      }),
      'utf8',
    );
    return { workload, kind: 'chess-perft', oraclePath, caseCount: 4 };
  }

  if (workload === 'dioxus' || workload === 'leptos') {
    const expected = await buildNativeBenchOracle(workload, tmpRoot);
    writeFileSync(
      oraclePath,
      JSON.stringify({
        workload,
        kind: 'bench',
        acornModulePath,
        allowedGlobals: catalog.runtimeGlobals,
        expected,
      }),
      'utf8',
    );
    return { workload, kind: 'bench', oraclePath, caseCount: 2 };
  }

  if (workload === 'fingerprintjs') {
    const frozenPath = path.join(FINGERPRINTJS_DIR, 'oracle', 'frozen.json');
    const frozen = JSON.parse(readFileSync(frozenPath, 'utf8'));
    const baseDir = path.join(tmpRoot, 'fp-baseline');
    const baseOut = path.join(baseDir, 'out');
    const spec = stageMatrixCrate('fingerprintjs', baseDir, catalog);
    const buildArgs = [
      'build',
      '--manifest-path',
      spec.manifestPath,
      '--mires-root',
      REPO_ROOT,
      '--profile',
      'release-speed',
      '--no-dev-esm',
      '--panic',
      'abort',
      '--ecma-target',
      '2020',
      '--runtime',
      'inline',
      '--out-dir',
      baseOut,
      '--no-dts',
      '--no-source-map',
      '--target-dir',
      path.join(tmpRoot, 'fp-baseline-target'),
    ];
    const baseEnv = opts.witness ? { MIRES_WITNESS_CHECK: '1', MIRES_WITNESS_STRICT: '1' } : {};
    const built = await execAsync(CARGO_MIRES, buildArgs, REPO_ROOT, baseEnv, 300_000);
    if (!built.ok) {
      throw new Error(`fingerprintjs baseline build failed:\n${built.stderr.slice(-800)}`);
    }
    const baseMjs = path.join(baseOut, `${spec.crateName}.mjs`);
    const probeOraclePath = path.join(oracleDir, 'fingerprintjs.probe.json');
    writeFileSync(
      probeOraclePath,
      JSON.stringify({
        workload: 'fingerprintjs',
        kind: 'fingerprintjs',
        acornModulePath,
        allowedGlobals: catalog.runtimeGlobals,
        frozenSources: frozen.sources,
        expectedKernelJson: null,
      }),
      'utf8',
    );
    const probe = await execAsync(process.execPath, [verifierPath, baseMjs, probeOraclePath, '--emit-json'], baseDir, {}, 120_000);
    if (!probe.ok) {
      throw new Error(`fingerprintjs baseline kernel verification failed:\n${(probe.stderr || probe.stdout).slice(-800)}`);
    }
    const expectedKernelJson = probe.stdout.trim();
    writeFileSync(
      oraclePath,
      JSON.stringify({
        workload: 'fingerprintjs',
        kind: 'fingerprintjs',
        acornModulePath,
        allowedGlobals: catalog.runtimeGlobals,
        frozenSources: frozen.sources,
        expectedKernelJson,
      }),
      'utf8',
    );
    return { workload: 'fingerprintjs', kind: 'fingerprintjs', oraclePath, caseCount: 1 };
  }

  const libMeta = catalog.libraries[workload];
  if (!libMeta) {
    throw new Error(`unknown matrix workload: ${workload}`);
  }
  const portDir = path.join(MATRIX_DIR, 'ports', workload, 'rust');
  const portJson = JSON.parse(readFileSync(path.join(portDir, 'port.json'), 'utf8'));
  const isNode = Array.isArray(libMeta.environments) && libMeta.environments.includes('node');
  const networkGuard = libMeta.runtimeGuard?.network === 'allowed' ? 'allowed' : 'blocked';

  if (!isNode) {
    const react = Boolean(portJson.react);
    if (react && !existsSync(MATRIX_REACT_VIEWS_DIR)) {
      throw new Error(
        `missing React matrix views for matrix/${workload} (${MATRIX_REACT_VIEWS_DIR}); run \`npm ci --ignore-scripts && npm ci --prefix experiments/library-matrix --ignore-scripts && node experiments/library-matrix/tools/prepare-references.mjs\` first.`,
      );
    }
    writeFileSync(
      oraclePath,
      JSON.stringify({
        workload,
        kind: 'matrix-browser',
        acornModulePath,
        react,
        reactViewsDir: react ? realpathSync(MATRIX_REACT_VIEWS_DIR) : null,
        reactEntryPath: react ? realpathSync(MATRIX_REACT_ENTRY_PATH) : null,
        networkGuard,
        allowedGlobals: catalog.runtimeGlobals,
      }),
      'utf8',
    );
    return { workload, kind: 'matrix-browser', oraclePath, caseCount: 1 };
  }

  hydrateLibraryIfNeeded(workload);
  const corpusPath = path.resolve(MATRIX_DIR, libMeta.corpus);
  if (!existsSync(corpusPath)) {
    throw new Error(
      `missing corpus for matrix/${workload}: ${corpusPath}; run \`npm ci --prefix experiments/library-matrix --ignore-scripts && node experiments/library-matrix/tools/prepare-references.mjs\` first.`,
    );
  }
  const refPath = path.resolve(MATRIX_DIR, libMeta.reference);
  if (!existsSync(refPath)) {
    throw new Error(`missing reference.mjs for matrix/${workload}: ${refPath}`);
  }
  const normalisationPath = libMeta.normalisation?.module
    ? path.resolve(MATRIX_DIR, libMeta.normalisation.module)
    : null;

  const { canonicalText, inputState, isThenable } = await import(pathToFileURL(MATRIX_CANONICAL_PATH).href);
  let refRun;
  try {
    refRun = (await import(pathToFileURL(refPath).href)).run;
  } catch (err) {
    throw new Error(
      `failed to load matrix/${workload} reference.mjs (${err.message}); run \`npm ci --ignore-scripts && npm ci --prefix experiments/library-matrix --ignore-scripts && node experiments/library-matrix/tools/prepare-references.mjs\` first.`,
    );
  }
  if (typeof refRun !== 'function') {
    throw new Error(`matrix/${workload} reference.mjs missing run() export`);
  }
  const normalise = normalisationPath ? (await import(pathToFileURL(normalisationPath).href)).apply : (v) => v;
  const corpus = JSON.parse(readFileSync(corpusPath, 'utf8'));
  const output = libMeta.output ?? { form: 'json', async: false };
  const cases = [];

  for (const entry of corpus.cases ?? []) {
    const input = structuredClone(entry.input);
    let value;
    let threw = false;
    let errorChannel = null;
    try {
      value = refRun(input);
    } catch {
      threw = true;
      errorChannel = 'sync';
    }
    if (!threw) {
      const thenable = isThenable(value);
      if (thenable !== Boolean(output.async)) {
        throw new Error(
          `matrix/${workload} reference.mjs ${entry.id}: async contract mismatch (expected async=${Boolean(output.async)}, got thenable=${thenable})`,
        );
      }
      if (thenable) {
        try {
          value = await value;
        } catch {
          threw = true;
          errorChannel = 'async';
        }
      }
    }
    const inputSha256 = sha256Text(inputState(input));
    if (threw) {
      cases.push({
        id: entry.id,
        expectThrow: true,
        errorChannel,
        inputSha256,
      });
    } else {
      const text = canonicalText(normalise(value), output.form);
      cases.push({
        id: entry.id,
        expectThrow: false,
        len: text.length,
        sha256: sha256Text(text),
        preview: text.slice(0, 200),
        inputSha256,
      });
    }
  }

  writeFileSync(
    oraclePath,
    JSON.stringify({
      workload,
      kind: 'matrix-node',
      acornModulePath,
      canonicalPath: realpathSync(MATRIX_CANONICAL_PATH),
      corpusPath: realpathSync(corpusPath),
      normalisationPath: normalisationPath ? realpathSync(normalisationPath) : null,
      output,
      networkGuard,
      allowedGlobals: catalog.runtimeGlobals,
      cases,
    }),
    'utf8',
  );
  return { workload, kind: 'matrix-node', oraclePath, caseCount: cases.length };
}

function writeMatrixVerifierScript(tmpRoot) {
  const verifierPath = path.join(tmpRoot, 'matrix-verify.mjs');
  writeFileSync(
    verifierPath,
    `import { createHash } from 'node:crypto';
import { readFileSync, realpathSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [rawMjsPath, oraclePath, ...flags] = process.argv.slice(2);
const emitJson = flags.includes('--emit-json');
if (!rawMjsPath || !oraclePath) {
  console.error('usage: matrix-verify.mjs <bundle.mjs> <oracle.json> [--emit-json]');
  process.exit(2);
}

const mjsPath = realpathSync(rawMjsPath);
const portUrl = pathToFileURL(mjsPath).href;
const oracle = JSON.parse(readFileSync(oraclePath, 'utf8'));

function sha256Text(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

// 1. Validate ES module syntax, static/dynamic imports, and exports via acorn.
const sourceCode = readFileSync(mjsPath, 'utf8');
if (oracle.acornModulePath) {
  const { parse } = await import(pathToFileURL(oracle.acornModulePath).href);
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
  const badImports = oracle.react
    ? imports.filter((spec) => spec === 'import()' || !/^react(-dom)?(\\/|$)/.test(spec))
    : imports;
  if (badImports.length > 0) {
    throw new Error(\`\${oracle.workload}: disallowed ES module imports: [\${badImports.join(', ')}]\`);
  }
}

// Preload canonical helpers / corpus before activating runtime guard.
const canonicalMod = oracle.canonicalPath ? await import(pathToFileURL(oracle.canonicalPath).href) : null;
const normalise = oracle.normalisationPath
  ? (await import(pathToFileURL(oracle.normalisationPath).href)).apply
  : (v) => v;
const corpus = oracle.corpusPath ? JSON.parse(readFileSync(oracle.corpusPath, 'utf8')) : null;

// 2. Install runtime guard (matching experiments/library-matrix/tools/check-cell.mjs).
let portPhase = false;
const moduleLoads = [];
const networkViolations = [];
const unhandled = [];
const GUARD = 'mires runtime guard';

const reactViewsDir = oracle.reactViewsDir ?? null;
const reactViewPrefix = reactViewsDir ? pathToFileURL(reactViewsDir + path.sep).href : null;
const reactEntryUrl = oracle.reactEntryPath ? pathToFileURL(oracle.reactEntryPath).href : null;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (portPhase && oracle.react && reactViewsDir && /^react(-dom)?(\\/|$)/.test(specifier)) {
      const target = path.join(reactViewsDir, \`\${specifier.replace('/', '--')}.mjs\`);
      return { url: pathToFileURL(target).href, shortCircuit: true };
    }
    const resolved = nextResolve(specifier, context);
    if (portPhase) {
      const allowedReact =
        oracle.react &&
        ((reactEntryUrl && resolved.url === reactEntryUrl) ||
          (reactViewPrefix && resolved.url.startsWith(reactViewPrefix)));
      if (resolved.url !== portUrl && !allowedReact) {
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
  if (oracle.networkGuard === 'allowed') return () => {};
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
let globalsBefore;
let mod;
let kernelJsonOut = null;

try {
  if (oracle.kind === 'fingerprintjs') {
    // Poison browser globals during import to verify SSR safety (matches tools/check-ssr.mjs).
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
    try {
      portPhase = true;
      stubInternals(true);
      mod = await import(portUrl);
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

    const transformed = transformSrc(
      () => 21,
      (v) => v * 2,
    );
    const transformedVal = transformed();
    if (transformedVal !== 42) {
      throw new Error(\`fingerprintjs transformSource mismatch: got \${transformedVal}, expected 42\`);
    }

    const sourceKeys = Object.keys(fpSources());
    if (JSON.stringify(sourceKeys) !== JSON.stringify(oracle.frozenSources)) {
      throw new Error(
        \`fingerprintjs sources mismatch: got \${sourceKeys.length} keys, expected \${oracle.frozenSources.length}\`,
      );
    }

    const kernelOutput = {
      murmurResults,
      canonHash,
      utf16Hash,
      richHash,
      debugOutput,
      transformedVal,
      sourceKeys,
    };
    kernelJsonOut = JSON.stringify(kernelOutput);
    if (oracle.expectedKernelJson !== null && kernelJsonOut !== oracle.expectedKernelJson) {
      throw new Error(
        \`fingerprintjs kernel mismatch: got \${kernelJsonOut.slice(0, 200)}, expected \${oracle.expectedKernelJson.slice(0, 200)}\`,
      );
    }
  } else {
    restoreNetwork = guardNetwork();
    globalsBefore = globalNames();
    portPhase = true;
    stubInternals(true);

    mod = await import(portUrl);

    if (oracle.kind === 'chess-perft') {
      const runPerft = mod.runPerft ?? mod.run_perft;
      if (typeof runPerft !== 'function') {
        throw new Error('chess-perft bundle missing runPerft / run_perft export');
      }
      for (const [depthStr, want] of Object.entries(oracle.expected)) {
        const depth = Number(depthStr);
        const got = runPerft(depth);
        if (got !== want) {
          throw new Error(\`chess-perft perft(\${depth}) mismatch: got \${got}, expected \${want}\`);
        }
      }
    } else if (oracle.kind === 'bench') {
      const benchChecksum = mod.bench_checksum ?? mod.benchChecksum;
      const benchRun = mod.bench_run ?? mod.benchRun;
      if (typeof benchChecksum !== 'function' || typeof benchRun !== 'function') {
        throw new Error(\`\${oracle.workload} bundle missing bench_checksum / bench_run exports\`);
      }
      const checksum = benchChecksum() >>> 0;
      const batch5 = benchRun(5) >>> 0;
      if (checksum !== oracle.expected.checksum) {
        throw new Error(
          \`\${oracle.workload} bench_checksum() mismatch: got \${checksum}, expected \${oracle.expected.checksum}\`,
        );
      }
      if (batch5 !== oracle.expected.batch5) {
        throw new Error(
          \`\${oracle.workload} bench_run(5) mismatch: got \${batch5}, expected \${oracle.expected.batch5}\`,
        );
      }
    } else if (oracle.kind === 'matrix-browser') {
      const runFn = mod.matrixRun ?? mod.matrix_run;
      if (typeof runFn !== 'function') {
        throw new Error(\`\${oracle.workload} bundle missing matrixRun / matrix_run export\`);
      }
    } else if (oracle.kind === 'matrix-node') {
      const runFn = mod.matrixRun ?? mod.matrix_run;
      if (typeof runFn !== 'function') {
        throw new Error(\`\${oracle.workload} bundle missing matrixRun / matrix_run export\`);
      }
      const { canonicalText, inputState, isThenable } = canonicalMod;
      const byId = new Map((corpus.cases ?? []).map((c) => [c.id, c]));
      for (const expected of oracle.cases) {
        const entry = byId.get(expected.id);
        if (!entry) {
          throw new Error(\`\${oracle.workload} corpus missing case \${expected.id}\`);
        }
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
          if (thenable !== Boolean(oracle.output.async)) {
            if (thenable) Promise.resolve(value).catch(() => {});
            throw new Error(
              \`\${oracle.workload} \${expected.id}: async contract mismatch (expected async=\${Boolean(oracle.output.async)}, got thenable=\${thenable})\`,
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
        if (expected.expectThrow) {
          if (!threw) {
            throw new Error(
              \`\${oracle.workload} \${expected.id}: expected throw matching reference.mjs, but returned normally\`,
            );
          }
          if (errorChannel !== expected.errorChannel) {
            throw new Error(
              \`\${oracle.workload} \${expected.id}: throw channel mismatch (got \${errorChannel}, expected \${expected.errorChannel})\`,
            );
          }
        } else {
          if (threw) {
            throw new Error(
              \`\${oracle.workload} \${expected.id}: unexpected \${errorChannel} throw: \${thrownErr?.message ?? thrownErr}\`,
            );
          }
          const text = canonicalText(normalise(value), oracle.output.form);
          const actualHash = sha256Text(text);
          if (text.length !== expected.len || actualHash !== expected.sha256) {
            throw new Error(
              \`\${oracle.workload} \${expected.id}: canonical mismatch (got len=\${text.length} sha256=\${actualHash} preview=\${text.slice(0, 140)}, expected len=\${expected.len} sha256=\${expected.sha256} preview=\${expected.preview.slice(0, 140)})\`,
            );
          }
        }
        const actualInputSha = sha256Text(inputState(input));
        if (actualInputSha !== expected.inputSha256) {
          throw new Error(
            \`\${oracle.workload} \${expected.id}: input state mutation mismatch after call\`,
          );
        }
      }
    } else {
      throw new Error(\`unknown oracle kind: \${oracle.kind}\`);
    }

    portPhase = false;
    stubInternals(false);
    restoreNetwork();
    restoreNetwork = () => {};

    const allowed = new Set(oracle.allowedGlobals ?? []);
    const newGlobals = [...globalNames()].filter(
      (name) => !globalsBefore.has(name) && !allowed.has(name) && !HOST_INTERNAL.test(name),
    );
    if (newGlobals.length > 0) {
      throw new Error(\`\${oracle.workload}: runtime guard leaked globals: [\${newGlobals.join(', ')}]\`);
    }
  }
} finally {
  portPhase = false;
  stubInternals(false);
  restoreNetwork();
}

// Surface any pending unhandled rejections before exiting.
await new Promise((r) => setTimeout(r, 50));
if (moduleLoads.length > 0) {
  throw new Error(\`\${oracle.workload}: runtime guard module load violations: \${moduleLoads.join('; ')}\`);
}
if (networkViolations.length > 0) {
  throw new Error(\`\${oracle.workload}: runtime guard network violations: \${networkViolations.join('; ')}\`);
}
if (unhandled.length > 0) {
  throw new Error(\`\${oracle.workload}: unhandled async errors: \${unhandled.join('; ')}\`);
}

if (emitJson && kernelJsonOut !== null) {
  process.stdout.write(kernelJsonOut);
}
`,
    'utf8',
  );
  return verifierPath;
}

async function buildNativeStandaloneOracle(name, tmpRoot) {
  const code = readFileSync(path.join(STANDALONE_DIR, `${name}.rs`), 'utf8');
  const directives = parseStandaloneDirectives(code);
  if (directives.expect !== null) {
    return { stdout: directives.expect, expectAbort: directives.expectAbort, directives, code };
  }
  const dir = path.join(tmpRoot, 'native', name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, 'native.rs'), `${code}\nfn main() { show(); }\n`);
  const bin = path.join(dir, process.platform === 'win32' ? 'native.exe' : 'native');
  const build = await execAsync('rustc', ['--edition=2021', '-O', '-Awarnings', '-o', bin, 'native.rs'], dir);
  if (!build.ok) {
    throw new Error(`native rustc -O failed for standalone/${name}:\n${build.stderr}`);
  }
  const run = await execAsync(bin, [], dir);
  if (directives.expectAbort && run.ok) {
    throw new Error(`native binary unexpectedly succeeded for expect-abort case standalone/${name}`);
  }
  if (!directives.expectAbort && !run.ok) {
    throw new Error(`native binary failed for standalone/${name}:\n${run.stderr}`);
  }
  return { stdout: run.stdout.trim(), expectAbort: directives.expectAbort, directives, code };
}

function prepareCoreRuntimeAndExterns(tmpRoot) {
  const esmDir = path.join(tmpRoot, 'core-esm');
  mkdirSync(esmDir, { recursive: true });
  writeFileSync(path.join(esmDir, 'package.json'), '{ "type": "module" }\n');
  const shimOut = path.join(esmDir, 'shim.js');
  const emitShim = spawnSync(
    MIRES_LINK,
    ['--emit-runtime', '--module', '--full', '--source', path.join(REPO_ROOT, 'runtime', 'shim.js'), shimOut],
    { cwd: REPO_ROOT, env: cleanBaseEnv(), encoding: 'utf8' },
  );
  if (emitShim.status !== 0) {
    throw new Error(`failed to emit ESM runtime shim:\n${emitShim.stderr}`);
  }

  // Reuse prebuilt core `libmires.rlib` and `proc-macro` if present from `scripts/test.sh`.
  const coreExterns = [];
  const miresRlib = path.join(REPO_ROOT, 'build', 'core', 'libmires.rlib');
  const procMacroDir = path.join(REPO_ROOT, 'build', 'core', 'proc-macro');
  if (existsSync(miresRlib) && existsSync(procMacroDir)) {
    coreExterns.push('--extern', `mires=${miresRlib}`, '--search', procMacroDir);
  }
  return { esmDir, coreExterns };
}

async function runStandaloneTask(task, oracle, tmpRoot, slot) {
  const { name, config } = task;
  const { directives, code, stdout: wantStdout, expectAbort } = oracle;
  const runDir = path.join(tmpRoot, 'standalone', `${name}_c${config.index}`);
  const srcDir = path.join(runDir, 'src');
  const outDir = path.join(runDir, 'out');
  mkdirSync(srcDir, { recursive: true });

  writeFileSync(
    path.join(runDir, 'Cargo.toml'),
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
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(runDir, 'rust-toolchain.toml'));
  copyFileSync(path.join(REPO_ROOT, 'Cargo.lock'), path.join(runDir, 'Cargo.lock'));
  writeFileSync(
    path.join(srcDir, 'lib.rs'),
    directives.jsExpr
      ? `${code}\n`
      : `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`,
  );

  const buildArgs = [
    'build',
    '--profile',
    config.profile,
    '--no-dev-esm',
    '--out-dir',
    outDir,
    '--target-dir',
    path.join(tmpRoot, `target-slot-${slot}`),
    '--mires-root',
    REPO_ROOT,
  ];
  if (directives.panicMode) {
    buildArgs.push('--panic', directives.panicMode);
    buildArgs.push('--panic-fmt', directives.panicFmt ?? (directives.panicMode === 'unwind' ? 'full' : 'minimal'));
  }

  const built = await execAsync(CARGO_MIRES, buildArgs, runDir, config.env);
  const envPrefix = formatEnvPrefix(config.env);
  const reproCmd = `${envPrefix} node oracle/run-standalone-diff.mjs --profiles ${config.profile} --filter ${name}`;
  const bisectCmd = `${envPrefix} node scripts/bisect-fn.mjs --pass all --cmd ${shellQuote(`node oracle/run-standalone-diff.mjs --profiles ${config.profile} --filter ${name}`)}`;

  if (!built.ok) {
    return {
      ok: false,
      corpus: 'standalone',
      name,
      config,
      stage: 'compile',
      detail: built.stderr.trim().slice(-600),
      reproCmd,
      bisectCmd,
    };
  }

  const modUrl = pathToFileURL(path.join(outDir, 'case.mjs')).href;
  const nodeEval = directives.jsExpr
    ? `const m = await import(${JSON.stringify(modUrl)}); console.log(${directives.jsExpr});`
    : `(await import(${JSON.stringify(modUrl)})).run_case()`;
  const run = await execAsync(process.execPath, ['--input-type=module', '-e', nodeEval], runDir);
  const actualStdout = run.stdout.trim();

  if (expectAbort) {
    if (run.ok) {
      return {
        ok: false,
        corpus: 'standalone',
        name,
        config,
        stage: 'expected_abort',
        detail: `expected abort but exited 0; stdout=${JSON.stringify(actualStdout)}`,
        reproCmd,
        bisectCmd,
      };
    }
    if (actualStdout !== wantStdout) {
      return {
        ok: false,
        corpus: 'standalone',
        name,
        config,
        stage: 'stdout_mismatch',
        detail: `pre-abort stdout mismatch: expected=${JSON.stringify(wantStdout)} actual=${JSON.stringify(actualStdout)}`,
        reproCmd,
        bisectCmd,
      };
    }
    return { ok: true, corpus: 'standalone', name, config };
  }

  if (!run.ok) {
    return {
      ok: false,
      corpus: 'standalone',
      name,
      config,
      stage: 'runtime',
      detail: run.stderr.trim().slice(-600),
      reproCmd,
      bisectCmd,
    };
  }
  if (actualStdout !== wantStdout) {
    return {
      ok: false,
      corpus: 'standalone',
      name,
      config,
      stage: 'stdout_mismatch',
      detail: `stdout mismatch: expected=${JSON.stringify(wantStdout)} actual=${JSON.stringify(actualStdout)}`,
      reproCmd,
      bisectCmd,
    };
  }
  return { ok: true, corpus: 'standalone', name, config };
}

async function runCoreTask(task, coreEnv, tmpRoot) {
  const { name, config } = task;
  const srcPath = path.join(CORE_DIR, `${name}.rs`);
  const expectedPath = path.join(CORE_DIR, `${name}.expected`);
  const expectAbort = existsSync(path.join(CORE_DIR, `${name}.expect_abort`));
  const expectedStdout = readFileSync(expectedPath, 'utf8');

  const tag = `core_${name}_c${config.index}`;
  const outJs = path.join(coreEnv.esmDir, `${tag}.js`);
  const compileEnv = {
    ...config.env,
    JS_EXTRA_ARGS: `js-profile=${config.profile}`,
  };
  const compileArgs = [path.join(SCRIPT_DIR, 'compile_core.sh'), srcPath, outJs, ...coreEnv.coreExterns];

  const envPrefix = formatEnvPrefix(config.env);
  const relSrc = path.relative(REPO_ROOT, srcPath);
  const reproCmd = `${envPrefix} JS_EXTRA_ARGS="js-profile=${config.profile}" scripts/compile_core.sh ${relSrc} /tmp/${name}.js && scripts/run-esm.sh /tmp/${name}.js ${name}`;
  const bisectCmd = `${envPrefix} node scripts/bisect-fn.mjs --file ${relSrc} --profile ${config.profile} --pass all`;

  const compiled = await execAsync('bash', compileArgs, REPO_ROOT, compileEnv);
  if (!compiled.ok) {
    return {
      ok: false,
      corpus: 'core',
      name,
      config,
      stage: 'compile',
      detail: compiled.stderr.trim().slice(-600),
      reproCmd,
      bisectCmd,
    };
  }

  const mainJs = path.join(coreEnv.esmDir, `${tag}.main.js`);
  writeFileSync(mainJs, `import { rust_entry } from "./${tag}.js";\nrust_entry();\n`);
  const run = await execAsync(process.execPath, [mainJs], coreEnv.esmDir);

  if (expectAbort) {
    if (run.ok) {
      return {
        ok: false,
        corpus: 'core',
        name,
        config,
        stage: 'expected_abort',
        detail: `expected abort but exited 0`,
        reproCmd,
        bisectCmd,
      };
    }
  } else if (!run.ok) {
    return {
      ok: false,
      corpus: 'core',
      name,
      config,
      stage: 'runtime',
      detail: run.stderr.trim().slice(-600),
      reproCmd,
      bisectCmd,
    };
  }

  if (run.stdout !== expectedStdout) {
    return {
      ok: false,
      corpus: 'core',
      name,
      config,
      stage: 'stdout_mismatch',
      detail: `stdout mismatch (${run.stdout.length} bytes vs expected ${expectedStdout.length} bytes)`,
      reproCmd,
      bisectCmd,
    };
  }
  return { ok: true, corpus: 'core', name, config };
}

async function runMatrixTask(task, oracle, verifierPath, tmpRoot, slot, opts, catalog) {
  const { name, config } = task;
  const runDir = path.join(tmpRoot, 'matrix', `${name}_c${config.index}`);
  const outDir = path.join(runDir, 'out');
  const spec = stageMatrixCrate(name, runDir, catalog);
  const ecmaTarget = config.profile === 'release-size' ? '2018' : '2020';
  const targetDir = path.join(tmpRoot, `matrix-target-slot-${slot}-${config.profile}`);
  cleanLeafFingerprints(targetDir, spec.crateName);

  const buildArgs = [
    'build',
    '--manifest-path',
    spec.manifestPath,
    ...(spec.pkg ? ['-p', spec.pkg] : []),
    '--mires-root',
    REPO_ROOT,
    '--profile',
    config.profile,
    '--no-dev-esm',
    '--panic',
    'abort',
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

  const envPrefix = formatEnvPrefix(config.env);
  const scopePart = opts.matrixScopeExplicit ? ` --matrix-scope ${opts.matrixScope}` : ' --matrix-scope all';
  const maxPortsPart = opts.maxPorts !== null ? ` --max-ports ${opts.maxPorts}` : '';
  const swarmReproCmd = `node scripts/swarm-test.mjs --corpus matrix${scopePart}${maxPortsPart} --only ${name} --seed ${opts.seed} --configs ${opts.configs}${opts.full ? ' --full' : ''}${opts.witness ? '' : ' --no-witness'}`;
  let compileReproCmd;
  let verifyReproCmd;
  let bisectCmd;
  if (FAST_MATRIX_WORKLOADS.includes(name)) {
    const gateCmd = `node scripts/arch-perf-gate.mjs --only ${name} --profile ${config.profile} --warmup 0 --samples 1`;
    compileReproCmd = `${envPrefix} ${gateCmd}`;
    verifyReproCmd = name === 'chess-perft' ? compileReproCmd : swarmReproCmd;
    bisectCmd = `${envPrefix} node scripts/bisect-fn.mjs --pass all --cmd ${shellQuote(gateCmd)}`;
  } else if (spec.kind === 'bench') {
    const benchCmd = `node oracle/run-bench.mjs --only ${name} --profiles ${config.profile} --no-wasm --samples 1 --warmup 0`;
    compileReproCmd = `${envPrefix} ${benchCmd}`;
    verifyReproCmd = `${envPrefix} ${benchCmd}`;
    bisectCmd = `${envPrefix} node scripts/bisect-fn.mjs --pass all --cmd ${shellQuote(benchCmd)}`;
  } else {
    compileReproCmd = swarmReproCmd;
    verifyReproCmd = swarmReproCmd;
    bisectCmd = `${envPrefix} node scripts/bisect-fn.mjs --pass all --cmd ${shellQuote(swarmReproCmd)}`;
  }

  const built = await execAsync(CARGO_MIRES, buildArgs, REPO_ROOT, config.env, 300_000);
  if (!built.ok) {
    return {
      ok: false,
      corpus: 'matrix',
      name,
      config,
      stage: 'compile',
      detail: built.stderr.trim().slice(-600),
      reproCmd: compileReproCmd,
      bisectCmd,
    };
  }

  const mjsPath = path.join(outDir, `${spec.crateName}.mjs`);
  if (!existsSync(mjsPath)) {
    return {
      ok: false,
      corpus: 'matrix',
      name,
      config,
      stage: 'missing_output',
      detail: `missing emitted bundle: ${mjsPath}`,
      reproCmd: compileReproCmd,
      bisectCmd,
    };
  }

  const run = await execAsync(
    process.execPath,
    [verifierPath, mjsPath, oracle.oraclePath],
    runDir,
    {},
    180_000,
  );
  if (!run.ok) {
    const errText = (run.stderr || run.stdout).trim();
    const isGuard = /runtime guard|disallowed ES module imports|touched browser global/i.test(errText);
    const isMismatch = /mismatch|expected throw|expected Uint8Array/i.test(errText);
    return {
      ok: false,
      corpus: 'matrix',
      name,
      config,
      stage: isGuard ? 'runtime_guard' : isMismatch ? 'output_mismatch' : 'runtime',
      detail: errText.slice(-600),
      reproCmd: verifyReproCmd,
      bisectCmd,
    };
  }

  return { ok: true, corpus: 'matrix', name, config };
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`swarm-test.mjs: ${err.message}`);
    process.exit(2);
  }
  if (opts.help) {
    printHelp();
    process.exit(0);
  }

  if (!existsSync(CARGO_MIRES) || !existsSync(MIRES_LINK)) {
    console.error('swarm-test.mjs: missing compiler binaries; run `bash scripts/build.sh --locked` first.');
    process.exit(1);
  }

  const catalog = loadMatrixCatalog();
  const standaloneNames = discoverStandaloneCases(opts);
  const coreNames = discoverCoreCases(opts);
  const matrixNames = discoverMatrixCases(opts);
  if (standaloneNames.length === 0 && coreNames.length === 0 && matrixNames.length === 0) {
    console.error('swarm-test.mjs: no fixtures matched selection');
    process.exit(2);
  }

  const rng = mulberry32(opts.seed);
  const tasks = [];
  for (const name of standaloneNames) {
    for (let c = 0; c < opts.configs; c++) {
      tasks.push({ corpus: 'standalone', name, config: generateSwarmConfig(rng, c, { witness: opts.witness }) });
    }
  }
  for (const name of coreNames) {
    for (let c = 0; c < opts.configs; c++) {
      tasks.push({ corpus: 'core', name, config: generateSwarmConfig(rng, c, { witness: opts.witness }) });
    }
  }
  for (const name of matrixNames) {
    for (let c = 0; c < opts.configs; c++) {
      tasks.push({ corpus: 'matrix', name, config: generateSwarmConfig(rng, c, { witness: opts.witness }) });
    }
  }

  const effectiveMatrixScope = opts.matrixScopeExplicit
    ? opts.matrixScope
    : opts.only.length > 0
      ? 'all'
      : opts.matrixScope;
  const scopeInfo = matrixNames.length > 0
    ? `, matrixScope=${effectiveMatrixScope}${opts.maxPorts !== null ? `, maxPorts=${opts.maxPorts}` : ''}, matrixPorts=${matrixNames.length}`
    : '';
  console.error(
    `==> Mires Swarm Test (seed=${opts.seed}, corpus=${opts.corpus}${scopeInfo}, mode=${opts.full ? 'full' : 'fast'}, configs=${opts.configs}, jobs=${opts.jobs}, total=${tasks.length} runs)`,
  );

  const tmpRoot = realpathSync(mkdtempSync(path.join(os.tmpdir(), 'mires-swarm-')));
  const startedMs = Date.now();
  try {
    const standaloneOracles = new Map();
    if (standaloneNames.length > 0) {
      const queue = [...standaloneNames];
      await Promise.all(
        Array.from({ length: opts.jobs }, async () => {
          for (let name; (name = queue.shift()); ) {
            standaloneOracles.set(name, await buildNativeStandaloneOracle(name, tmpRoot));
          }
        }),
      );
    }

    const coreEnv = coreNames.length > 0 ? prepareCoreRuntimeAndExterns(tmpRoot) : null;

    const matrixOracles = new Map();
    const matrixVerifierPath = matrixNames.length > 0 ? writeMatrixVerifierScript(tmpRoot) : null;
    for (const name of matrixNames) {
      matrixOracles.set(name, await prepareMatrixOracle(name, opts, tmpRoot, matrixVerifierPath, catalog));
    }

    const results = new Array(tasks.length);
    let nextIdx = 0;
    let completed = 0;
    let failedCount = 0;

    await Promise.all(
      Array.from({ length: opts.jobs }, async (_, slot) => {
        while (true) {
          const idx = nextIdx++;
          if (idx >= tasks.length) break;
          const task = tasks[idx];
          const res =
            task.corpus === 'standalone'
              ? await runStandaloneTask(task, standaloneOracles.get(task.name), tmpRoot, slot)
              : task.corpus === 'core'
                ? await runCoreTask(task, coreEnv, tmpRoot)
                : await runMatrixTask(
                    task,
                    matrixOracles.get(task.name),
                    matrixVerifierPath,
                    tmpRoot,
                    slot,
                    opts,
                    catalog,
                  );
          results[idx] = res;
          completed++;
          if (!res.ok) {
            failedCount++;
            console.error(
              `FAIL [${completed}/${tasks.length}] ${res.corpus}/${res.name} (cfg#${res.config.index}, profile=${res.config.profile}, stage=${res.stage})`,
            );
            console.error(`  detail: ${res.detail}`);
            console.error(`  repro : ${res.reproCmd}`);
            console.error(`  bisect: ${res.bisectCmd}`);
          } else if (completed % 25 === 0 || completed === tasks.length) {
            console.error(`  progress: ${completed}/${tasks.length} (${failedCount} failed)`);
          }
        }
      }),
    );

    const elapsedMs = Date.now() - startedMs;
    const failures = results.filter((r) => !r.ok);
    const report = {
      schema: 1,
      timestamp: new Date().toISOString(),
      seed: opts.seed,
      corpus: opts.corpus,
      matrixScope: effectiveMatrixScope,
      maxPorts: opts.maxPorts,
      matrixWorkloads: matrixNames,
      mode: opts.full ? 'full' : 'fast',
      configsPerFixture: opts.configs,
      witness: opts.witness,
      totalRuns: results.length,
      passed: results.length - failures.length,
      failed: failures.length,
      elapsedMs,
      failures,
    };

    if (opts.jsonPath) {
      const text = `${JSON.stringify(report, null, 2)}\n`;
      if (opts.jsonPath === '-') {
        process.stdout.write(text);
      } else {
        const outPath = path.resolve(opts.jsonPath);
        mkdirSync(path.dirname(outPath), { recursive: true });
        writeFileSync(outPath, text, 'utf8');
      }
    }

    console.log(
      `swarm-test: ${report.passed}/${report.totalRuns} PASSED (${report.failed} failed) in ${(elapsedMs / 1000).toFixed(1)}s [seed=${opts.seed}]`,
    );
    process.exitCode = failures.length === 0 ? 0 : 1;
  } finally {
    if (!opts.keepTmp) {
      rmSync(tmpRoot, { recursive: true, force: true });
    }
  }
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  await main();
}
