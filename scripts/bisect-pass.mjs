#!/usr/bin/env node
/**
 * Pass-ablation bisector for `jsc-link` (`JSC_DISABLE_PASSES`).
 *
 * Given a failing Rust reproducer where `dev` passes and `release-speed` (or `release-size`)
 * fails — or an arbitrary shell test command (`--cmd`) — automatically toggles the 10
 * `JSC_DISABLE_PASSES` optimization groups via single-pass ablation and memoized delta-debugging
 * (`ddmin`) to pinpoint the minimal culprit pass set.
 *
 * Usage:
 *   node scripts/bisect-pass.mjs --file examples/core-tests/11_fmt.rs
 *   node scripts/bisect-pass.mjs --file repro.rs --profile release-size
 *   node scripts/bisect-pass.mjs --cmd "JS_EXTRA_ARGS='js-profile=release-speed' SKIP_BUILD=1 scripts/test.sh 11_fmt"
 */

import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const DEFAULT_PASSES = [
  'loop_opt',
  'post_opt',
  'sroa',
  'fn_opt',
  'enum_repr',
  'soa_vec',
  'i64_pair',
  'bstr_opt',
  'hoist_consts',
  'abi_flat',
];

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');

function printHelp() {
  console.log(`Usage: node scripts/bisect-pass.mjs [options]

Pinpoints which jsc-link optimization pass group(s) cause a failure by toggling
JSC_DISABLE_PASSES via single-pass ablation and memoized delta-debugging (ddmin).

Modes (supply one of --file or --cmd):
  --file <path.rs>          Rust source file where dev passes and --profile fails
  --cmd <shell command>     Shell command that exits 0 on PASS and non-zero on FAIL
                            (receives JSC_DISABLE_PASSES in its environment)

Options:
  --profile <name>          Target profile to bisect (default: release-speed)
                            Common values: release-speed, release-size
  --mode <auto|core|no-core>
                            Compiler script for --file (default: auto-detect #![no_core])
  --expected <path>         Expected stdout file for --file (auto-detects <stem>.expected)
  --extra-args <args>       Extra JS_EXTRA_ARGS appended after js-profile=<profile>
  --extern <NAME=PATH>      Repeatable --extern forwarded to compile_core.sh
  --passes <a,b,c>          Comma-separated pass subset to search
                            (default: ${DEFAULT_PASSES.join(',')})
  --out-dir <dir>           Directory for temporary build outputs (default: system tmpdir)
  --keep-tmp                Keep temporary build directory after exit
  --no-witness              Do not force RCGJS_WITNESS_CHECK=1 during bisect runs
  --json                    Print final report as JSON to stdout
  -q, --quiet               Suppress per-probe progress logs on stderr
  -h, --help                Show this help text
`);
}

function parseArgs(argv) {
  const opts = {
    file: null,
    cmd: null,
    profile: 'release-speed',
    mode: 'auto',
    expected: null,
    extraArgs: '',
    externs: [],
    passes: [...DEFAULT_PASSES],
    outDir: null,
    keepTmp: false,
    witness: true,
    json: false,
    quiet: false,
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
    switch (arg) {
      case '-h':
      case '--help':
        opts.help = true;
        break;
      case '--file':
        opts.file = next();
        break;
      case '--cmd':
        opts.cmd = next();
        break;
      case '--profile':
        opts.profile = next();
        break;
      case '--mode':
        opts.mode = next();
        if (!['auto', 'core', 'no-core'].includes(opts.mode)) {
          throw new Error(`invalid --mode: ${opts.mode} (expected auto, core, or no-core)`);
        }
        break;
      case '--expected':
        opts.expected = next();
        break;
      case '--extra-args':
        opts.extraArgs = next();
        break;
      case '--extern':
        opts.externs.push(next());
        break;
      case '--passes':
        opts.passes = next()
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        if (opts.passes.length === 0) {
          throw new Error('--passes must name at least one pass');
        }
        break;
      case '--out-dir':
        opts.outDir = next();
        break;
      case '--keep-tmp':
        opts.keepTmp = true;
        break;
      case '--no-witness':
        opts.witness = false;
        break;
      case '--json':
        opts.json = true;
        break;
      case '-q':
      case '--quiet':
        opts.quiet = true;
        break;
      default:
        if (!arg.startsWith('-') && !opts.file && !opts.cmd) {
          opts.file = arg;
        } else {
          throw new Error(`unknown option: ${arg}`);
        }
    }
  }
  return opts;
}

function detectCompileMode(srcPath, requestedMode) {
  if (requestedMode !== 'auto') {
    return requestedMode;
  }
  const src = readFileSync(srcPath, 'utf8');
  return /^\s*#!\[no_core\]/m.test(src) ? 'no-core' : 'core';
}

function compileAndRunRustFile({
  srcPath,
  mode,
  profile,
  extraArgs,
  externs,
  disabledPasses,
  witness,
  workDir,
  tag,
}) {
  const outJs = path.join(workDir, `${tag}.js`);
  const jsExtra = [`js-profile=${profile}`, extraArgs].filter(Boolean).join(' ');
  const env = {
    ...process.env,
    JS_EXTRA_ARGS: jsExtra,
    JSC_DISABLE_PASSES: disabledPasses.join(','),
  };
  if (witness) {
    env.RCGJS_WITNESS_CHECK = '1';
  }

  const compileScript = path.join(
    SCRIPT_DIR,
    mode === 'no-core' ? 'compile.sh' : 'compile_core.sh',
  );
  const compileArgs = [srcPath, outJs];
  if (mode === 'core') {
    for (const ext of externs) {
      compileArgs.push('--extern', ext);
    }
  }

  const compiled = spawnSync('bash', [compileScript, ...compileArgs], {
    cwd: REPO_ROOT,
    env,
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
  });
  if (compiled.status !== 0) {
    return {
      ok: false,
      stage: 'compile',
      status: compiled.status ?? 1,
      stdout: compiled.stdout ?? '',
      stderr: compiled.stderr ?? '',
    };
  }

  const isEsm = /\bjs-modules=esm\b/.test(jsExtra);
  let run;
  if (isEsm) {
    run = spawnSync('bash', [path.join(SCRIPT_DIR, 'run-esm.sh'), outJs, tag], {
      cwd: REPO_ROOT,
      env,
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
    });
  } else {
    const shim = readFileSync(path.join(REPO_ROOT, 'runtime/shim.js'), 'utf8');
    const prog = readFileSync(outJs, 'utf8');
    const entry = readFileSync(path.join(SCRIPT_DIR, 'entry.js'), 'utf8');
    run = spawnSync(process.execPath, ['-'], {
      cwd: REPO_ROOT,
      input: `${shim}\n${prog}\n${entry}\n`,
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
    });
  }

  return {
    ok: run.status === 0,
    stage: run.status === 0 ? 'pass' : 'runtime',
    status: run.status ?? 1,
    stdout: run.stdout ?? '',
    stderr: run.stderr ?? '',
  };
}

function runCustomCmd(cmd, disabledPasses, witness) {
  const env = {
    ...process.env,
    JSC_DISABLE_PASSES: disabledPasses.join(','),
  };
  if (witness) {
    env.RCGJS_WITNESS_CHECK = '1';
  }
  const res = spawnSync('sh', ['-c', cmd], {
    cwd: process.cwd(),
    env,
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
  });
  return {
    ok: res.status === 0,
    stage: res.status === 0 ? 'pass' : 'cmd',
    status: res.status ?? 1,
    stdout: res.stdout ?? '',
    stderr: res.stderr ?? '',
  };
}

/**
 * Memoized ddmin delta-debugging over pass names.
 * Finds a 1-minimal subset `S ⊆ passes` such that `testPasses(S) === true`,
 * where `testPasses(S)` returns true when disabling `S` fixes the failure.
 */
export function ddmin(passes, testPasses) {
  let candidate = [...passes];
  let n = 2;

  while (candidate.length >= 2) {
    const chunkSize = Math.ceil(candidate.length / n);
    let reduced = false;

    // 1. Try each individual chunk first (fast jump to small subsets).
    for (let start = 0; start < candidate.length; start += chunkSize) {
      const chunk = candidate.slice(start, start + chunkSize);
      if (chunk.length < candidate.length && testPasses(chunk)) {
        candidate = chunk;
        n = 2;
        reduced = true;
        break;
      }
    }
    if (reduced) {
      continue;
    }

    // 2. Try complements (removing one chunk at a time).
    for (let start = 0; start < candidate.length; start += chunkSize) {
      const complement = [
        ...candidate.slice(0, start),
        ...candidate.slice(start + chunkSize),
      ];
      if (complement.length > 0 && complement.length < candidate.length && testPasses(complement)) {
        candidate = complement;
        n = Math.max(n - 1, 2);
        reduced = true;
        break;
      }
    }
    if (reduced) {
      continue;
    }

    if (n >= candidate.length) {
      break;
    }
    n = Math.min(candidate.length, n * 2);
  }

  return candidate;
}

/**
 * Runs single-pass ablation followed by ddmin if multiple passes interact.
 */
export function bisectPasses(passes, runProbe, log = () => {}) {
  const cache = new Map();
  let probes = 0;

  const keyOf = (list) => [...list].sort().join(',');
  const testPasses = (list) => {
    const key = keyOf(list);
    if (cache.has(key)) {
      return cache.get(key);
    }
    probes++;
    const label = list.length === 0 ? '<none>' : list.join(',');
    const result = runProbe(list, probes);
    log(`  [probe #${probes}] JSC_DISABLE_PASSES=${label} -> ${result.ok ? 'PASS' : `FAIL (${result.stage})`}`);
    cache.set(key, result.ok);
    return result.ok;
  };

  // Step 1: Confirm baseline (nothing disabled) fails.
  if (testPasses([])) {
    return {
      status: 'already_passes',
      culprits: [],
      probes,
    };
  }

  // Step 2: Confirm disabling all passes fixes the failure.
  if (!testPasses(passes)) {
    return {
      status: 'outside_pass_set',
      culprits: [],
      probes,
    };
  }

  // Step 3: Single-pass ablation (fast path for single-pass regressions).
  for (const pass of passes) {
    if (testPasses([pass])) {
      return {
        status: 'pinpointed',
        strategy: 'single_ablation',
        culprits: [pass],
        probes,
      };
    }
  }

  // Step 4: Multi-pass interaction — shrink to a 1-minimal disabling subset with ddmin.
  log('No single pass fixed the failure; running ddmin delta-debugging for pass interactions...');
  const culprits = ddmin(passes, testPasses);
  return {
    status: 'pinpointed',
    strategy: 'ddmin',
    culprits,
    probes,
  };
}

function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`bisect-pass.mjs: ${err.message}`);
    process.exit(2);
  }

  if (opts.help) {
    printHelp();
    process.exit(0);
  }
  if ((opts.file ? 1 : 0) + (opts.cmd ? 1 : 0) !== 1) {
    console.error('bisect-pass.mjs: specify exactly one of --file <path.rs> or --cmd <command>');
    process.exit(2);
  }

  const log = opts.quiet ? () => {} : (msg) => console.error(msg);
  let workDir = null;
  let ownsTmp = false;

  try {
    let runProbe;
    let reproHint;

    if (opts.cmd) {
      log(`Bisecting custom command across ${opts.passes.length} pass groups...`);
      runProbe = (disabled) => runCustomCmd(opts.cmd, disabled, opts.witness);
      reproHint = (culprits) => `JSC_DISABLE_PASSES=${culprits.join(',')} ${opts.cmd}`;
    } else {
      const srcPath = path.resolve(opts.file);
      if (!existsSync(srcPath)) {
        console.error(`bisect-pass.mjs: source file not found: ${srcPath}`);
        process.exit(2);
      }
      const mode = detectCompileMode(srcPath, opts.mode);
      workDir = opts.outDir
        ? path.resolve(opts.outDir)
        : mkdtempSync(path.join(tmpdir(), 'mires-bisect-'));
      ownsTmp = !opts.outDir;

      let expectedStdout = null;
      const autoExpected = srcPath.replace(/\.rs$/, '.expected');
      if (opts.expected) {
        expectedStdout = readFileSync(path.resolve(opts.expected), 'utf8');
      } else if (existsSync(autoExpected)) {
        expectedStdout = readFileSync(autoExpected, 'utf8');
      }

      log(`Checking baseline dev profile (${mode}) for ${opts.file}...`);
      const devRun = compileAndRunRustFile({
        srcPath,
        mode,
        profile: 'dev',
        extraArgs: opts.extraArgs,
        externs: opts.externs,
        disabledPasses: [],
        witness: opts.witness,
        workDir,
        tag: 'dev',
      });
      if (!devRun.ok) {
        console.error(`bisect-pass.mjs: dev profile failed (${devRun.stage}):\n${devRun.stderr}`);
        process.exit(2);
      }
      if (expectedStdout !== null && devRun.stdout !== expectedStdout) {
        console.error('bisect-pass.mjs: dev profile stdout did not match expected output');
        process.exit(2);
      }
      const oracleStdout = expectedStdout ?? devRun.stdout;
      log(`dev profile PASSED (${oracleStdout.length} bytes stdout). Bisecting ${opts.profile}...`);

      runProbe = (disabled, probeId) => {
        const res = compileAndRunRustFile({
          srcPath,
          mode,
          profile: opts.profile,
          extraArgs: opts.extraArgs,
          externs: opts.externs,
          disabledPasses: disabled,
          witness: opts.witness,
          workDir,
          tag: `probe_${probeId}`,
        });
        if (!res.ok) {
          return res;
        }
        if (res.stdout !== oracleStdout) {
          return {
            ...res,
            ok: false,
            stage: 'stdout_mismatch',
          };
        }
        return res;
      };
      const scriptName = mode === 'no-core' ? 'scripts/compile.sh' : 'scripts/compile_core.sh';
      reproHint = (culprits) =>
        `JSC_DISABLE_PASSES=${culprits.join(',')} JS_EXTRA_ARGS="js-profile=${opts.profile}${opts.extraArgs ? ` ${opts.extraArgs}` : ''}" ${scriptName} ${opts.file} /tmp/out.js`;
    }

    const result = bisectPasses(opts.passes, runProbe, log);
    const payload = {
      ...result,
      profile: opts.cmd ? null : opts.profile,
      disableEnv: result.culprits.join(','),
      reproCommand: result.culprits.length > 0 ? reproHint(result.culprits) : null,
    };

    if (opts.json) {
      console.log(JSON.stringify(payload, null, 2));
    } else if (result.status === 'already_passes') {
      console.log(`Target already passes with JSC_DISABLE_PASSES="" (${result.probes} probe).`);
    } else if (result.status === 'outside_pass_set') {
      console.log(
        `Failure persists even with all ${opts.passes.length} JSC_DISABLE_PASSES disabled (${result.probes} probes).`,
      );
      console.log(
        'Culprit is outside JSC_DISABLE_PASSES (check baseline lowering, JIR passes, js-str=bytes, or js-ecma-target=2018).',
      );
    } else {
      console.log(
        `Pinpointed culprit pass(es) via ${result.strategy} in ${result.probes} probes: ${result.culprits.join(', ')}`,
      );
      console.log(`Fix / ablation command:\n  ${payload.reproCommand}`);
    }

    process.exitCode = result.status === 'outside_pass_set' ? 1 : 0;
  } finally {
    if (ownsTmp && workDir && !opts.keepTmp) {
      rmSync(workDir, { recursive: true, force: true });
    }
  }
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  main();
}
