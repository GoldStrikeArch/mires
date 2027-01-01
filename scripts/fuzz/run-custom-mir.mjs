#!/usr/bin/env node
/**
 * Rustlantis-style `#![feature(custom_mir)]` MIR differential fuzzer runner.
 *
 * For each seed, generates a UB-free custom-MIR Rust crate via `scripts/fuzz/gen-custom-mir.mjs`,
 * runs the dual native oracle (`rustc -O` == `rustc debug`, plus optional `cargo miri` under
 * `--miri`), compares against all requested `cargo-mires` profiles with strict witness checking
 * (`MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`), auto-shrinks mismatches via
 * `scripts/fuzz/shrink.mjs`, and prints a ready-to-run `scripts/bisect-fn.mjs` repro command.
 *
 * Usage:
 *   node scripts/fuzz/run-custom-mir.mjs [<count>] [options]
 *
 * Options:
 *   --seed <N>            Starting seed (default: 0)
 *   --dialect <mode>      Generator dialect: mixed|runtime|built (default: mixed)
 *   --family <name>       Program family: all|core|rc|aliasing|unsize|traits (default: all)
 *   --profiles <csv>      Profiles to check (default: dev,release-fast,release-speed,release-size,release-speed-mir-inline)
 *   --miri                Also run `cargo miri run` oracle when miri component is installed
 *   --emi-seed <spec>     Forward MIRES_EMI_SEED=<spec> into cargo-mires builds (compose MIR + EMI)
 *   -j, --jobs <N>        Parallel worker slots (default: min(4, cpus))
 *   --no-shrink           Disable auto-shrinking on mismatch
 *   --shrink-budget <N>   Max shrinker evaluations (default: 80)
 *   --save-cases          Copy shrunk repros into oracle/standalone-diff/cases/custom_mir_s<seed>.rs
 *   --keep                Keep build/fuzz-custom-mir/s<seed>/ even for passing seeds
 *   -h, --help            Show this help text
 */

import { execFile, spawnSync } from 'node:child_process';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');
const GEN_SCRIPT = path.join(HERE, 'gen-custom-mir.mjs');
const SHRINK_SCRIPT = path.join(HERE, 'shrink.mjs');
const CASES_DIR = path.join(REPO_ROOT, 'oracle', 'standalone-diff', 'cases');
const CARGO_MIRES = path.join(
  REPO_ROOT,
  'target',
  'release',
  process.platform === 'win32' ? 'cargo-mires.exe' : 'cargo-mires',
);

const VALID_FAMILIES = ['all', 'core', 'rc', 'aliasing', 'unsize', 'traits'];

const DEFAULT_PROFILES = [
  'dev',
  'release-fast',
  'release-speed',
  'release-size',
  'release-speed-mir-inline',
];

function readToolchainChannel() {
  try {
    const raw = readFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), 'utf8');
    const m = raw.match(/^\s*channel\s*=\s*"([^"]+)"/m);
    if (m) return m[1];
  } catch {
    // Fallback below.
  }
  return 'nightly';
}

const TOOLCHAIN_CHANNEL = readToolchainChannel();

function printHelp() {
  console.log(`Usage: node scripts/fuzz/run-custom-mir.mjs [<count>] [options]

Rustlantis-style #![feature(custom_mir)] MIR differential fuzzer runner.

Options:
  --seed <N>            Starting seed (default: 0)
  --dialect <mode>      Generator dialect: mixed|runtime|built (default: mixed)
  --family <name>       Program family: all|core|rc|aliasing|unsize|traits (default: all)
  --profiles <csv>      Profiles (default: ${DEFAULT_PROFILES.join(',')})
  --miri                Also validate generated MIR under \`cargo miri run\` if installed
  --emi-seed <spec>     Forward MIRES_EMI_SEED=<spec> into cargo-mires builds
  -j, --jobs <N>        Parallel worker slots (default: min(4, cpus))
  --no-shrink           Disable auto-shrinking on mismatch
  --shrink-budget <N>   Max shrinker evaluations (default: 80)
  --save-cases          Save shrunk repros into oracle/standalone-diff/cases/custom_mir_s<seed>.rs
  --keep                Keep build/fuzz-custom-mir/s<seed>/ for passing seeds
  -h, --help            Show this help text
`);
}

function parseArgs(argv) {
  const opts = {
    count: 20,
    startSeed: 0,
    dialect: 'mixed',
    family: 'all',
    profiles: [...DEFAULT_PROFILES],
    miri: false,
    emiSeed: null,
    jobs: Math.min(4, Math.max(1, os.cpus().length > 2 ? 4 : 1)),
    doShrink: true,
    shrinkBudget: 80,
    saveCases: false,
    keep: false,
    help: false,
  };

  let positionalConsumed = false;
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`missing value for ${a}`);
      return argv[++i];
    };
    const eqVal = (prefix) => (a.startsWith(`${prefix}=`) ? a.slice(prefix.length + 1) : null);

    if (a === '-h' || a === '--help') {
      opts.help = true;
    } else if (!positionalConsumed && /^\d+$/.test(a)) {
      opts.count = Number.parseInt(a, 10);
      positionalConsumed = true;
    } else if (a === '--seed' || eqVal('--seed') !== null) {
      opts.startSeed = Number.parseInt(eqVal('--seed') ?? next(), 10);
    } else if (a === '--dialect' || eqVal('--dialect') !== null) {
      opts.dialect = (eqVal('--dialect') ?? next()).trim();
    } else if (a === '--family' || eqVal('--family') !== null) {
      opts.family = (eqVal('--family') ?? next()).trim();
    } else if (a === '--profiles' || eqVal('--profiles') !== null) {
      opts.profiles = (eqVal('--profiles') ?? next())
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    } else if (a === '--miri') {
      opts.miri = true;
    } else if (a === '--emi-seed' || eqVal('--emi-seed') !== null) {
      const raw = (eqVal('--emi-seed') ?? next()).trim();
      opts.emiSeed = raw === '0' ? 's0' : raw;
    } else if (a === '-j' || a === '--jobs' || eqVal('--jobs') !== null) {
      opts.jobs = Number.parseInt(eqVal('--jobs') ?? next(), 10);
    } else if (a === '--no-shrink') {
      opts.doShrink = false;
    } else if (a === '--shrink-budget' || eqVal('--shrink-budget') !== null) {
      opts.shrinkBudget = Number.parseInt(eqVal('--shrink-budget') ?? next(), 10);
    } else if (a === '--save-cases') {
      opts.saveCases = true;
    } else if (a === '--keep') {
      opts.keep = true;
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }

  if (!Number.isInteger(opts.count) || opts.count < 1) {
    throw new Error('count must be a positive integer');
  }
  if (!Number.isInteger(opts.startSeed) || opts.startSeed < 0) {
    throw new Error('--seed must be a non-negative integer');
  }
  if (!['mixed', 'runtime', 'built'].includes(opts.dialect)) {
    throw new Error(`invalid --dialect '${opts.dialect}'; expected mixed|runtime|built`);
  }
  if (!VALID_FAMILIES.includes(opts.family)) {
    throw new Error(`invalid --family '${opts.family}'; expected ${VALID_FAMILIES.join('|')}`);
  }
  if (opts.profiles.length === 0) {
    throw new Error('--profiles must select at least one profile');
  }
  if (!Number.isInteger(opts.jobs) || opts.jobs < 1) {
    throw new Error('--jobs must be a positive integer');
  }
  if (!Number.isInteger(opts.shrinkBudget) || opts.shrinkBudget < 1) {
    throw new Error('--shrink-budget must be a positive integer');
  }
  return opts;
}

const BASE_ENV = {
  ...process.env,
  MIRES_DAEMON_DISABLE: '1',
  MIRES_CACHE_DISABLE: '1',
  MIRES_WITNESS_CHECK: '1',
  MIRES_WITNESS_STRICT: '1',
  CARGO_BUILD_JOBS: '2',
};
delete BASE_ENV.CARGO_INCREMENTAL;

function execAsync(cmd, args, cwd, extraEnv, timeoutMs = 60_000) {
  const mergedEnv = extraEnv ? { ...BASE_ENV, ...extraEnv } : BASE_ENV;
  return new Promise((resolve) => {
    execFile(
      cmd,
      args,
      { cwd, env: mergedEnv, maxBuffer: 64 * 1024 * 1024, timeout: timeoutMs },
      (err, stdout, stderr) => {
        resolve({
          ok: !err,
          killed: Boolean(err && err.killed),
          stdout: (stdout || '').trim(),
          stderr: stderr || '',
        });
      },
    );
  });
}

function checkMiriInstalled() {
  const res = spawnSync('cargo', [`+${TOOLCHAIN_CHANNEL}`, 'miri', '--version'], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    timeout: 15_000,
  });
  return res.status === 0;
}

function profileSpec(prof) {
  switch (prof) {
    case 'dev':
      return { cargoProfile: 'dev', mirInline: false, targetTag: 'dev' };
    case 'release-fast':
      return { cargoProfile: 'release-fast', mirInline: false, targetTag: 'release-fast' };
    case 'release-size':
      return { cargoProfile: 'release-size', mirInline: false, targetTag: 'release-size' };
    case 'release-speed':
      return { cargoProfile: 'release-speed', mirInline: false, targetTag: 'release-speed' };
    case 'release-speed-mir-inline':
      return { cargoProfile: 'release-speed', mirInline: true, targetTag: 'rs-mir-inline' };
    default:
      throw new Error(`unknown profile: ${prof}`);
  }
}

async function runDualNative(code, dir, useMiri, miriTargetDir) {
  mkdirSync(dir, { recursive: true });
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(dir, 'rust-toolchain.toml'));
  writeFileSync(path.join(dir, 'native.rs'), `${code}\nfn main() { show(); }\n`);

  const optBin = path.join(dir, process.platform === 'win32' ? 'native-opt.exe' : 'native-opt');
  const dbgBin = path.join(dir, process.platform === 'win32' ? 'native-dbg.exe' : 'native-dbg');
  const [optBuild, dbgBuild] = await Promise.all([
    execAsync(
      'rustc',
      [`+${TOOLCHAIN_CHANNEL}`, '--edition=2021', '-O', '-Awarnings', '-o', optBin, 'native.rs'],
      dir,
    ),
    execAsync(
      'rustc',
      [`+${TOOLCHAIN_CHANNEL}`, '--edition=2021', '-Awarnings', '-o', dbgBin, 'native.rs'],
      dir,
    ),
  ]);
  if (!optBuild.ok) {
    return { status: 'compile-error', detail: `rustc -O failed:\n${optBuild.stderr.slice(-500)}` };
  }
  if (!dbgBuild.ok) {
    return { status: 'compile-error', detail: `rustc debug failed:\n${dbgBuild.stderr.slice(-500)}` };
  }
  const [optRun, dbgRun] = await Promise.all([execAsync(optBin, [], dir), execAsync(dbgBin, [], dir)]);
  if (!optRun.ok || !dbgRun.ok) {
    return {
      status: 'oracle-error',
      detail: `native failed (opt.ok=${optRun.ok}, dbg.ok=${dbgRun.ok}): ${(optRun.stderr || dbgRun.stderr).slice(-300)}`,
    };
  }
  if (optRun.stdout !== dbgRun.stdout) {
    return {
      status: 'oracle-diverge',
      detail: `native -O (${JSON.stringify(optRun.stdout)}) != native debug (${JSON.stringify(dbgRun.stdout)})`,
    };
  }

  if (useMiri) {
    const miriDir = path.join(dir, 'miri-pkg');
    mkdirSync(path.join(miriDir, 'src'), { recursive: true });
    copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(miriDir, 'rust-toolchain.toml'));
    writeFileSync(
      path.join(miriDir, 'Cargo.toml'),
      `[package]
name = "miri_case"
version = "0.1.0"
edition = "2021"

[workspace]
`,
    );
    writeFileSync(path.join(miriDir, 'src', 'main.rs'), `${code}\nfn main() { show(); }\n`);
    const miriRun = await execAsync(
      'cargo',
      [`+${TOOLCHAIN_CHANNEL}`, 'miri', 'run', '--quiet', '--target-dir', miriTargetDir],
      miriDir,
      {},
      120_000,
    );
    if (!miriRun.ok) {
      return { status: 'miri-ub', detail: `cargo miri failed:\n${miriRun.stderr.slice(-600)}` };
    }
    if (miriRun.stdout !== optRun.stdout) {
      return {
        status: 'oracle-diverge',
        detail: `miri (${JSON.stringify(miriRun.stdout)}) != native -O (${JSON.stringify(optRun.stdout)})`,
      };
    }
  }

  return { status: 'ok', stdout: optRun.stdout };
}

async function runMiresProfile(code, prof, dir, targetRoot, slot, emiSeed) {
  const spec = profileSpec(prof);
  const srcDir = path.join(dir, 'src');
  const outDir = path.join(dir, 'out');
  mkdirSync(srcDir, { recursive: true });
  writeFileSync(
    path.join(dir, 'Cargo.toml'),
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
  copyFileSync(path.join(REPO_ROOT, 'rust-toolchain.toml'), path.join(dir, 'rust-toolchain.toml'));
  copyFileSync(path.join(REPO_ROOT, 'Cargo.lock'), path.join(dir, 'Cargo.lock'));
  writeFileSync(
    path.join(srcDir, 'lib.rs'),
    `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`,
  );

  const buildArgs = [
    'build',
    '--profile',
    spec.cargoProfile,
    '--no-dev-esm',
    '--out-dir',
    outDir,
    '--target-dir',
    path.join(targetRoot, `slot-${slot}-${spec.targetTag}`),
    '--mires-root',
    REPO_ROOT,
  ];
  const extraEnv = {};
  if (spec.mirInline) extraEnv.RUSTFLAGS = '-Zinline-mir=yes';
  if (emiSeed) extraEnv.MIRES_EMI_SEED = emiSeed;

  const built = await execAsync(
    CARGO_MIRES,
    buildArgs,
    dir,
    Object.keys(extraEnv).length > 0 ? extraEnv : undefined,
    120_000,
  );
  if (!built.ok) {
    return { status: 'compile-error', detail: built.stderr.trim().slice(-600) };
  }

  const modUrl = pathToFileURL(path.join(outDir, 'case.mjs')).href;
  const js = await execAsync(
    process.execPath,
    ['--input-type=module', '-e', `(await import(${JSON.stringify(modUrl)})).run_case()`],
    dir,
    {},
    30_000,
  );
  if (!js.ok) {
    const errLine =
      (js.stderr.match(/^.*Error.*$/m) ?? [js.stderr.trim().split('\n').pop() ?? 'crash'])[0];
    return { status: 'crash', detail: errLine.slice(0, 240) };
  }
  return { status: 'ok', stdout: js.stdout };
}

function writeShrinkPredicate(predScript, failingProf, targetRoot, slot, emiSeed) {
  writeFileSync(
    predScript,
    `#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [mode, file] = process.argv.slice(2);
const code = readFileSync(file, 'utf8');
const tmp = mkdtempSync(path.join(os.tmpdir(), 'mires-cmir-shrink-'));
const env = {
  ...process.env,
  MIRES_DAEMON_DISABLE: '1',
  MIRES_CACHE_DISABLE: '1',
  MIRES_WITNESS_CHECK: '1',
  MIRES_WITNESS_STRICT: '1',
  CARGO_BUILD_JOBS: '2',
};
delete env.CARGO_INCREMENTAL;
const cargoMires = ${JSON.stringify(CARGO_MIRES)};
const repoRoot = ${JSON.stringify(REPO_ROOT)};
const targetRoot = ${JSON.stringify(targetRoot)};
const channel = ${JSON.stringify(TOOLCHAIN_CHANNEL)};
const slot = ${slot};
const failingProf = ${JSON.stringify(failingProf)};
const emiSeed = ${JSON.stringify(emiSeed)};

function runMires(prof) {
  const dir = path.join(tmp, prof);
  mkdirSync(path.join(dir, 'src'), { recursive: true });
  writeFileSync(
    path.join(dir, 'Cargo.toml'),
    \`[package]\\nname = "case"\\nversion = "0.1.0"\\nedition = "2021"\\n[workspace]\\n[lib]\\ncrate-type = ["cdylib", "rlib"]\\n[dependencies]\\nmires = { path = \${JSON.stringify(path.join(repoRoot, 'mires'))} }\\n\`,
  );
  copyFileSync(path.join(repoRoot, 'rust-toolchain.toml'), path.join(dir, 'rust-toolchain.toml'));
  copyFileSync(path.join(repoRoot, 'Cargo.lock'), path.join(dir, 'Cargo.lock'));
  writeFileSync(
    path.join(dir, 'src', 'lib.rs'),
    code + '\\n#[mires::js_export(name = "run_case")]\\npub fn run_case() { show(); }\\n',
  );
  const isMir = prof === 'release-speed-mir-inline';
  const cProf = isMir ? 'release-speed' : prof;
  const args = [
    'build',
    '--profile',
    cProf,
    '--no-dev-esm',
    '--out-dir',
    path.join(dir, 'out'),
    '--target-dir',
    path.join(targetRoot, 'shrink-' + slot + '-' + prof),
    '--mires-root',
    repoRoot,
  ];
  const e = { ...env };
  if (isMir) e.RUSTFLAGS = '-Zinline-mir=yes';
  if (emiSeed) e.MIRES_EMI_SEED = emiSeed;
  try {
    execFileSync(cargoMires, args, { cwd: dir, env: e, stdio: 'pipe', timeout: 90_000 });
  } catch {
    return { kind: 'compile-err' };
  }
  const modUrl = pathToFileURL(path.join(dir, 'out', 'case.mjs')).href;
  try {
    const out = execFileSync(
      process.execPath,
      ['--input-type=module', '-e', \`(await import(\${JSON.stringify(modUrl)})).run_case()\`],
      { cwd: dir, env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 20_000 },
    );
    return { kind: 'ok', out: out.trim() };
  } catch {
    return { kind: 'crash' };
  }
}

function runNative() {
  const dir = path.join(tmp, 'native');
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, 'native.rs'), code + '\\nfn main() { show(); }\\n');
  try {
    execFileSync('rustc', ['+' + channel, '--edition=2021', '-O', '-Awarnings', '-o', path.join(dir, 'opt'), 'native.rs'], {
      cwd: dir,
      stdio: 'pipe',
      timeout: 30_000,
    });
    execFileSync('rustc', ['+' + channel, '--edition=2021', '-Awarnings', '-o', path.join(dir, 'dbg'), 'native.rs'], {
      cwd: dir,
      stdio: 'pipe',
      timeout: 30_000,
    });
    const o1 = execFileSync(path.join(dir, 'opt'), [], { cwd: dir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 15_000 }).trim();
    const o2 = execFileSync(path.join(dir, 'dbg'), [], { cwd: dir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 15_000 }).trim();
    if (o1 !== o2) return { kind: 'compile-err' };
    return { kind: 'ok', out: o1 };
  } catch {
    return { kind: 'compile-err' };
  }
}

try {
  const ref = mode === 'fast' ? runMires('dev') : runNative();
  if (ref.kind !== 'ok') process.exit(2);
  const got = runMires(failingProf);
  if (got.kind === 'compile-err') process.exit(2);
  const diverges = got.kind !== 'ok' || got.out !== ref.out;
  process.exit(diverges ? 0 : 1);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
`,
  );
}

async function shrinkMismatch(seedDir, origPath, failingProf, devAgreed, targetRoot, slot, opts) {
  const shrunkPath = path.join(seedDir, 'shrunk.rs');
  const predScript = path.join(seedDir, 'pred.mjs');
  writeShrinkPredicate(predScript, failingProf, targetRoot, slot, opts.emiSeed);

  const shrinkArgs = [
    SHRINK_SCRIPT,
    origPath,
    shrunkPath,
    '--budget',
    String(opts.shrinkBudget),
    '--quiet',
  ];
  if (devAgreed && failingProf !== 'dev') {
    shrinkArgs.push(
      '--fast-cmd',
      `${JSON.stringify(process.execPath)} ${JSON.stringify(predScript)} fast {file}`,
      '--verify-cmd',
      `${JSON.stringify(process.execPath)} ${JSON.stringify(predScript)} verify {file}`,
    );
  } else {
    shrinkArgs.push(
      '--cmd',
      `${JSON.stringify(process.execPath)} ${JSON.stringify(predScript)} verify {file}`,
    );
  }
  const res = await execAsync(process.execPath, shrinkArgs, seedDir, undefined, 240_000);
  if (existsSync(shrunkPath)) {
    return { shrunkPath, predScript, summary: res.stdout || 'shrunk' };
  }
  return { shrunkPath: origPath, predScript, summary: `shrink skipped (${res.stderr.slice(0, 120)})` };
}

function formatReproCmd(seed, opts, failingProf) {
  const parts = [
    'node scripts/fuzz/run-custom-mir.mjs 1',
    `--seed ${seed}`,
    `--dialect ${opts.dialect}`,
    `--family ${opts.family}`,
    `--profiles ${failingProf}`,
  ];
  if (opts.emiSeed) parts.push(`--emi-seed ${JSON.stringify(opts.emiSeed)}`);
  parts.push('--no-shrink --keep');
  return parts.join(' ');
}

function formatBisectRepro(casePath, failingProf, emiSeed) {
  const envPrefix = emiSeed ? `MIRES_EMI_SEED=${JSON.stringify(emiSeed)} ` : '';
  const prof = failingProf === 'release-speed-mir-inline' ? 'release-speed' : failingProf;
  const extraFlag = failingProf === 'release-speed-mir-inline' ? ' MIRES_RUST_MIR_INLINE=on' : '';
  return `${envPrefix}${extraFlag ? `${extraFlag.trim()} ` : ''}node scripts/bisect-fn.mjs --pass all --profile ${prof} --file ${JSON.stringify(path.relative(REPO_ROOT, casePath))}`;
}

async function prewarmSysroots(profiles) {
  const seen = new Set();
  for (const prof of profiles) {
    const spec = profileSpec(prof);
    if (seen.has(spec.cargoProfile)) continue;
    seen.add(spec.cargoProfile);
    const args = [
      'sysroot',
      '--profile',
      spec.cargoProfile,
      '--panic',
      'abort',
      '--panic-fmt',
      'minimal',
      '--mires-root',
      REPO_ROOT,
    ];
    const res = await execAsync(CARGO_MIRES, args, REPO_ROOT, undefined, 240_000);
    if (!res.ok) {
      throw new Error(`sysroot prewarm failed (${spec.cargoProfile}):\n${res.stderr.slice(-500)}`);
    }
  }
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`run-custom-mir.mjs: ${err.message}`);
    process.exit(2);
  }
  if (opts.help) {
    printHelp();
    process.exit(0);
  }
  if (!existsSync(CARGO_MIRES)) {
    console.error(
      `run-custom-mir.mjs: missing ${CARGO_MIRES}; build the toolchain first (bash scripts/build.sh --locked)`,
    );
    process.exit(1);
  }

  let useMiri = false;
  if (opts.miri) {
    if (checkMiriInstalled()) {
      useMiri = true;
    } else {
      console.warn(
        `run-custom-mir.mjs: --miri requested, but miri component is not installed on +${TOOLCHAIN_CHANNEL}; falling back to dual native oracle (rustc -O == rustc debug).`,
      );
    }
  }

  const workRoot = path.join(REPO_ROOT, 'build', 'fuzz-custom-mir');
  mkdirSync(workRoot, { recursive: true });
  const targetRoot = mkdtempSync(path.join(os.tmpdir(), 'mires-fuzz-custom-mir-target-'));

  let agreed = 0;
  let mismatched = 0;
  let rejected = 0;
  const failures = [];
  const startMs = Date.now();

  try {
    await prewarmSysroots(opts.profiles);
    console.log(
      `==> custom-mir fuzz: seeds ${opts.startSeed}..${opts.startSeed + opts.count - 1} (${opts.count} seeds), dialect=${opts.dialect}, family=${opts.family}, profiles=[${opts.profiles.join(',')}], miri=${useMiri}, emiSeed=${opts.emiSeed ?? 'off'}, jobs=${opts.jobs}`,
    );

    const queue = Array.from({ length: opts.count }, (_, idx) => opts.startSeed + idx);

    async function worker(slot) {
      const miriTargetDir = path.join(targetRoot, `miri-slot-${slot}`);
      for (let seed; (seed = queue.shift()) !== undefined; ) {
        const seedDir = path.join(workRoot, `s${seed}`);
        rmSync(seedDir, { recursive: true, force: true });
        mkdirSync(seedDir, { recursive: true });

        const gen = await execAsync(
          process.execPath,
          [GEN_SCRIPT, String(seed), '--dialect', opts.dialect, '--family', opts.family],
          REPO_ROOT,
        );
        if (!gen.ok) {
          rejected += 1;
          failures.push(`seed ${seed} (family=${opts.family}): generator error: ${gen.stderr}`);
          console.error(`  REJECT   s${seed} (family=${opts.family}) generator error`);
          continue;
        }
        const code = gen.stdout;
        const origPath = path.join(seedDir, 'prog.rs');
        writeFileSync(origPath, code);
        const axesLine = (code.match(/^\/\/ Axes:\s*(.+)$/m) ?? ['', '?'])[1];

        const native = await runDualNative(code, path.join(seedDir, 'native'), useMiri, miriTargetDir);
        if (native.status !== 'ok') {
          rejected += 1;
          const reproCmd = formatReproCmd(seed, opts, opts.profiles[0]);
          failures.push(
            `seed ${seed} (${axesLine}): ${native.status}: ${native.detail}\n    repro: ${reproCmd}`,
          );
          console.error(`  REJECT   s${seed} (${axesLine}) ${native.status}`);
          continue;
        }

        let devAgreed = false;
        let firstMismatch = null;
        let compileErr = null;
        for (const prof of opts.profiles) {
          const res = await runMiresProfile(
            code,
            prof,
            path.join(seedDir, prof),
            targetRoot,
            slot,
            opts.emiSeed,
          );
          if (res.status === 'compile-error') {
            compileErr = { prof, detail: res.detail };
            break;
          }
          if (res.status !== 'ok' || res.stdout !== native.stdout) {
            if (!firstMismatch) {
              firstMismatch = {
                prof,
                detail:
                  res.status === 'ok'
                    ? `native=${JSON.stringify(native.stdout)} mires=${JSON.stringify(res.stdout)}`
                    : `${res.status}: ${res.detail}`,
              };
            }
          } else if (prof === 'dev') {
            devAgreed = true;
          }
        }

        if (compileErr) {
          rejected += 1;
          const reproCmd = formatReproCmd(seed, opts, compileErr.prof);
          const bisectCmd = formatBisectRepro(origPath, compileErr.prof, opts.emiSeed);
          const msg = `seed ${seed} (${axesLine}) [${compileErr.prof}] compile error: ${compileErr.detail}\n    repro: ${reproCmd}\n    bisect: ${bisectCmd}`;
          failures.push(msg);
          console.error(`  REJECT   ${msg}`);
        } else if (firstMismatch) {
          mismatched += 1;
          let finalCasePath = origPath;
          let shrunkNote = '';
          if (opts.doShrink) {
            const shrunk = await shrinkMismatch(
              seedDir,
              origPath,
              firstMismatch.prof,
              devAgreed,
              targetRoot,
              slot,
              opts,
            );
            finalCasePath = shrunk.shrunkPath;
            shrunkNote = ` [${shrunk.summary}]`;
            if (opts.saveCases && existsSync(shrunk.shrunkPath)) {
              const dest = path.join(CASES_DIR, `custom_mir_s${seed}.rs`);
              copyFileSync(shrunk.shrunkPath, dest);
              finalCasePath = dest;
              shrunkNote += ` -> saved ${path.relative(REPO_ROOT, dest)}`;
            }
          }
          const reproCmd = formatReproCmd(seed, opts, firstMismatch.prof);
          const bisectCmd = formatBisectRepro(finalCasePath, firstMismatch.prof, opts.emiSeed);
          const msg = `seed ${seed} (${axesLine}) [${firstMismatch.prof}]: ${firstMismatch.detail}${shrunkNote}\n    repro: ${reproCmd}\n    bisect: ${bisectCmd}`;
          failures.push(msg);
          console.error(`  MISMATCH ${msg}`);
        } else {
          agreed += 1;
          console.log(`  PASS     s${String(seed).padStart(4, '0')}  (${axesLine})`);
          if (!opts.keep) rmSync(seedDir, { recursive: true, force: true });
        }
      }
    }

    await Promise.all(Array.from({ length: opts.jobs }, (_, slot) => worker(slot)));

    const secs = ((Date.now() - startMs) / 1000).toFixed(1);
    console.log('\n================================================================');
    console.log(
      `custom-mir fuzz seeds ${opts.startSeed}..${opts.startSeed + opts.count - 1} (family=${opts.family}, dialect=${opts.dialect}, ${secs}s): ${agreed} agreed, ${mismatched} mismatched, ${rejected} rejected`,
    );
    console.log('================================================================');
    if (failures.length > 0) {
      console.error('\nFailures:');
      for (const f of failures) console.error(`  - ${f}`);
    }
    if (mismatched > 0 || rejected > 0) {
      process.exitCode = 1;
    }
  } finally {
    rmSync(targetRoot, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  main().catch((err) => {
    console.error(`run-custom-mir.mjs: ${err.stack || err.message}`);
    process.exit(1);
  });
}
