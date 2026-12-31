#!/usr/bin/env node
/**
 * Deterministic Mulberry32 swarm tester across randomized valid mires-link
 * pass/tier/profile combinations (`MIRES_DISABLE_PASSES`, `MIRES_JIR_PASSES`,
 * all 12 tier kill-switches, and all 4 profiles).
 *
 * Examples:
 *   node scripts/swarm-test.mjs --corpus standalone --seed 42 --configs 4 --fast
 *   node scripts/swarm-test.mjs --corpus core --seed 7 --configs 6 --only 11_fmt,21_vec -j 4
 *   node scripts/swarm-test.mjs --corpus both --full --seed 1 --configs 8 --json build/swarm.json
 */

import { execFile, spawnSync } from 'node:child_process';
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

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const STANDALONE_DIR = path.join(REPO_ROOT, 'oracle', 'standalone-diff', 'cases');
const CORE_DIR = path.join(REPO_ROOT, 'examples', 'core-tests');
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
  --corpus <standalone|core|both>  Fixture corpus to test (default: both)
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

  if (!['standalone', 'core', 'both'].includes(opts.corpus)) {
    throw new Error(`invalid --corpus '${opts.corpus}'; expected standalone, core, or both`);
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

function execAsync(cmd, args, cwd, extraEnv, timeoutMs = 120_000) {
  const env = cleanBaseEnv(extraEnv);
  return new Promise((resolve) => {
    execFile(cmd, args, { cwd, env, maxBuffer: 64 * 1024 * 1024, timeout: timeoutMs }, (err, stdout, stderr) => {
      resolve({
        ok: !err,
        code: err?.code ?? 0,
        stdout: stdout ?? '',
        stderr: stderr ?? '',
      });
    });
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
  if (opts.corpus === 'core') return [];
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
  if (opts.corpus === 'standalone') return [];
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

  const standaloneNames = discoverStandaloneCases(opts);
  const coreNames = discoverCoreCases(opts);
  if (standaloneNames.length === 0 && coreNames.length === 0) {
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

  console.error(
    `==> Mires Swarm Test (seed=${opts.seed}, corpus=${opts.corpus}, mode=${opts.full ? 'full' : 'fast'}, configs=${opts.configs}, jobs=${opts.jobs}, total=${tasks.length} runs)`,
  );

  const tmpRoot = mkdtempSync(path.join(os.tmpdir(), 'mires-swarm-'));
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
              : await runCoreTask(task, coreEnv, tmpRoot);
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
