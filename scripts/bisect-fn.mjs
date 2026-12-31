#!/usr/bin/env node
/**
 * Binary-search the exact culprit function(s) for a mires-link pass regression
 * using MIRES_BISECT hash-bit bisection (GOSSAHASH-style).
 *
 * Examples:
 *   node scripts/bisect-fn.mjs --file examples/core-tests/11_fmt.rs --pass inline
 *   node scripts/bisect-fn.mjs --file repro.rs --profile release-speed --pass range
 *   node scripts/bisect-fn.mjs --cmd "JS_EXTRA_ARGS='js-profile=release-speed' SKIP_BUILD=1 scripts/test.sh 11_fmt" --pass all
 */

import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const KNOWN_PASSES = [
  'all',
  'constprop',
  'dce',
  'host_args',
  'pea',
  'sink_pure',
  'slice_iter',
  'slice_forward',
  'licm',
  'gvn',
  'bce_hoist',
  'range',
  'loop_unroll',
  'memo_slots',
  'inline',
  'devirt',
  'drop_inline',
  'projection',
  'prune_invoke',
  'fn_opt',
  'sroa_ast',
  'ast_opt',
  'post_opt',
  'loop_opt',
  'bstr_opt',
  'fast_dev',
  'emi',
];

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');

const BISECT_LINE_RE =
  /^\[bisect\]\s+pass=(\S+)\s+fn=(\S+)\s+enabled=([01])\s+hash=([0-9a-fA-F]{16})\s*$/;

function printHelp() {
  console.log(`Usage: node scripts/bisect-fn.mjs [options]

Pinpoints the exact function where a per-function mires-link pass miscompiles
using binary search over MIRES_BISECT function-hash bits.

Modes (supply one of --file or --cmd):
  --file <path.rs>          Rust source file where dev passes and --profile fails
  --cmd <shell command>     Shell command that exits 0 on PASS and non-zero on FAIL
                            (receives MIRES_BISECT in its environment)

Options:
  --pass <name|all>         Target pass to bisect (default: all)
                            Known: ${KNOWN_PASSES.join(', ')}
  --profile <name>          Target profile for --file (default: release-speed)
  --expected <path>         Expected stdout file for --file (auto-detects <stem>.expected)
  --extra-args <args>       Extra JS_EXTRA_ARGS appended after js-profile=<profile>
  --extern <NAME=PATH>      Repeatable --extern forwarded to compile_core.sh
  --max-depth <N>           Maximum bit-bisection depth (default: 40, max: 64)
  --out-dir <dir>           Directory for temporary build outputs (default: system tmpdir)
  --keep-tmp                Keep temporary build directory after exit
  --no-witness              Do not force MIRES_WITNESS_CHECK=1 during bisect runs
  --json                    Print final report as JSON to stdout
  -q, --quiet               Suppress per-probe progress logs on stderr
  -h, --help                Show this help text
`);
}

function parseArgs(argv) {
  const opts = {
    file: null,
    cmd: null,
    pass: 'all',
    profile: 'release-speed',
    expected: null,
    extraArgs: '',
    externs: [],
    maxDepth: 40,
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
      case '--pass':
        opts.pass = next().trim();
        if (!opts.pass) {
          throw new Error('--pass must be non-empty');
        }
        break;
      case '--profile':
        opts.profile = next();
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
      case '--max-depth': {
        const raw = Number.parseInt(next(), 10);
        if (!Number.isInteger(raw) || raw < 1 || raw > 64) {
          throw new Error('--max-depth must be an integer between 1 and 64');
        }
        opts.maxDepth = raw;
        break;
      }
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

/**
 * Parses `[bisect] pass=<p> fn=<f> enabled=<0|1> hash=<hex16>` lines from stderr.
 */
export function parseBisectStderr(stderr, targetPass = 'all') {
  const normTarget = targetPass.toLowerCase().replaceAll('-', '_');
  const enabledFns = new Set();
  const disabledFns = new Set();
  const entries = [];

  for (const rawLine of (stderr ?? '').split(/\r?\n/)) {
    const match = rawLine.trim().match(BISECT_LINE_RE);
    if (!match) {
      continue;
    }
    const pass = match[1];
    const fn = match[2];
    const enabled = match[3] === '1';
    const hash = match[4];
    const normPass = pass.toLowerCase().replaceAll('-', '_');
    if (normTarget !== 'all' && normPass !== normTarget) {
      continue;
    }
    entries.push({ pass, fn, enabled, hash });
    if (enabled) {
      enabledFns.add(fn);
    } else {
      disabledFns.add(fn);
    }
  }
  return {
    entries,
    enabledFns: [...enabledFns].sort(),
    disabledFns: [...disabledFns].sort(),
  };
}

function makeBisectEnv(bisectSpec, witness) {
  const env = {
    ...process.env,
    MIRES_DAEMON_DISABLE: '1',
    MIRES_CACHE_DISABLE: '1',
  };
  delete env.CARGO_INCREMENTAL;
  if (bisectSpec) {
    env.MIRES_BISECT = bisectSpec;
  } else {
    delete env.MIRES_BISECT;
  }
  if (witness) {
    env.MIRES_WITNESS_CHECK = '1';
  }
  return env;
}

function compileAndRunRustFile({
  srcPath,
  profile,
  extraArgs,
  externs,
  bisectSpec,
  witness,
  workDir,
  tag,
}) {
  const outJs = path.join(workDir, `${tag}.js`);
  const jsExtra = [`js-profile=${profile}`, extraArgs].filter(Boolean).join(' ');
  const env = {
    ...makeBisectEnv(bisectSpec, witness),
    JS_EXTRA_ARGS: jsExtra,
  };

  const compileScript = path.join(SCRIPT_DIR, 'compile_core.sh');
  const compileArgs = [srcPath, outJs];
  for (const ext of externs) {
    compileArgs.push('--extern', ext);
  }

  const compiled = spawnSync('bash', [compileScript, ...compileArgs], {
    cwd: REPO_ROOT,
    env,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  const compileStderr = compiled.stderr ?? '';
  if (compiled.status !== 0) {
    return {
      ok: false,
      stage: 'compile',
      status: compiled.status ?? 1,
      stdout: compiled.stdout ?? '',
      stderr: compileStderr,
      bisectStderr: compileStderr,
    };
  }

  const run = spawnSync('bash', [path.join(SCRIPT_DIR, 'run-esm.sh'), outJs, tag], {
    cwd: REPO_ROOT,
    env,
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
  });

  return {
    ok: run.status === 0,
    stage: run.status === 0 ? 'pass' : 'runtime',
    status: run.status ?? 1,
    stdout: run.stdout ?? '',
    stderr: run.stderr ?? '',
    bisectStderr: compileStderr,
  };
}

function runCustomCmd(cmd, bisectSpec, witness) {
  const env = makeBisectEnv(bisectSpec, witness);
  const res = spawnSync('sh', ['-c', cmd], {
    cwd: process.cwd(),
    env,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  return {
    ok: res.status === 0,
    stage: res.status === 0 ? 'pass' : 'cmd',
    status: res.status ?? 1,
    stdout: res.stdout ?? '',
    stderr: res.stderr ?? '',
    bisectStderr: `${res.stderr ?? ''}\n${res.stdout ?? ''}`,
  };
}

/**
 * Binary-searches function-hash bits under `MIRES_BISECT` to isolate a single culprit function.
 *
 * `runProbe(bisectSpec, probeId)` must return `{ ok: boolean, stage?: string, bisectStderr?: string, stderr?: string }`.
 */
export function bisectFn({ pass = 'all', maxDepth = 40, runProbe, log = () => {} }) {
  let probes = 0;

  const probe = (bisectSpec) => {
    probes++;
    const result = runProbe(bisectSpec, probes);
    const parsed = parseBisectStderr(result.bisectStderr ?? result.stderr ?? '', pass);
    const label = bisectSpec === '' ? '<unset>' : bisectSpec;
    const countNote = parsed.enabledFns.length > 0 ? ` [enabled=${parsed.enabledFns.length}]` : '';
    log(
      `  [probe #${probes}] MIRES_BISECT=${label} -> ${result.ok ? 'PASS' : `FAIL (${result.stage ?? 'fail'})`}${countNote}`,
    );
    return { result, parsed };
  };

  // Step 1: Confirm baseline (MIRES_BISECT="") fails.
  const base = probe('');
  if (base.result.ok) {
    return {
      status: 'already_passes',
      pass,
      culprit: null,
      confirmed: false,
      bits: '',
      candidates: [],
      probes,
    };
  }

  // Step 2: Confirm disabling the pass completely (`<pass>:none`) fixes the failure.
  const off = probe(`${pass}:none`);
  if (!off.result.ok) {
    return {
      status: 'outside_pass',
      pass,
      culprit: null,
      confirmed: false,
      bits: '',
      candidates: [],
      probes,
    };
  }

  // Step 3: Binary-search hash bits (LSB-first suffix matching via `v:<pass>:<bits>0` / `1`).
  let bits = '';
  let lastCandidates = [];

  for (let depth = 0; depth < maxDepth; depth++) {
    const leftSpec = `v:${pass}:${bits}0`;
    const left = probe(leftSpec);
    if (!left.result.ok) {
      bits += '0';
      lastCandidates = left.parsed.enabledFns;
      if (lastCandidates.length === 1) {
        break;
      }
      continue;
    }

    const rightSpec = `v:${pass}:${bits}1`;
    const right = probe(rightSpec);
    if (!right.result.ok) {
      bits += '1';
      lastCandidates = right.parsed.enabledFns;
      if (lastCandidates.length === 1) {
        break;
      }
      continue;
    }

    // Both halves passed -> failure requires optimizing functions from both halves together.
    const combined = [...new Set([...left.parsed.enabledFns, ...right.parsed.enabledFns])].sort();
    return {
      status: 'multi_function_interaction',
      pass,
      culprit: null,
      confirmed: false,
      bits,
      leftCandidates: left.parsed.enabledFns,
      rightCandidates: right.parsed.enabledFns,
      candidates: combined,
      probes,
    };
  }

  // Step 4: Confirm single culprit by excluding ONLY that function (`<pass>:!=<culprit>`).
  if (lastCandidates.length === 1) {
    const culprit = lastCandidates[0];
    const confirmSpec = `${pass}:!=${culprit}`;
    const confirm = probe(confirmSpec);
    return {
      status: 'pinpointed',
      pass,
      culprit,
      confirmed: confirm.result.ok,
      confirmSpec,
      isolateSpec: `${pass}:=${culprit}`,
      bits,
      candidates: lastCandidates,
      probes,
    };
  }

  return {
    status: 'max_depth_reached',
    pass,
    culprit: null,
    confirmed: false,
    bits,
    candidates: lastCandidates,
    probes,
  };
}

function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`bisect-fn.mjs: ${err.message}`);
    process.exit(2);
  }

  if (opts.help) {
    printHelp();
    process.exit(0);
  }
  if ((opts.file ? 1 : 0) + (opts.cmd ? 1 : 0) !== 1) {
    console.error('bisect-fn.mjs: specify exactly one of --file <path.rs> or --cmd <command>');
    process.exit(2);
  }

  const log = opts.quiet ? () => {} : (msg) => console.error(msg);
  let workDir = null;
  let ownsTmp = false;

  try {
    let runProbe;
    let reproHint;

    if (opts.cmd) {
      log(`Bisecting custom command on pass '${opts.pass}' (maxDepth=${opts.maxDepth})...`);
      runProbe = (bisectSpec) => runCustomCmd(opts.cmd, bisectSpec, opts.witness);
      reproHint = (spec) =>
        `MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_BISECT=${JSON.stringify(spec)} ${opts.cmd}`;
    } else {
      const srcPath = path.resolve(opts.file);
      if (!existsSync(srcPath)) {
        console.error(`bisect-fn.mjs: source file not found: ${srcPath}`);
        process.exit(2);
      }
      workDir = opts.outDir
        ? path.resolve(opts.outDir)
        : mkdtempSync(path.join(tmpdir(), 'mires-bisect-fn-'));
      ownsTmp = !opts.outDir;

      let expectedStdout = null;
      const autoExpected = srcPath.replace(/\.rs$/, '.expected');
      if (opts.expected) {
        expectedStdout = readFileSync(path.resolve(opts.expected), 'utf8');
      } else if (existsSync(autoExpected)) {
        expectedStdout = readFileSync(autoExpected, 'utf8');
      }

      log(`Checking baseline dev profile for ${opts.file}...`);
      const devRun = compileAndRunRustFile({
        srcPath,
        profile: 'dev',
        extraArgs: opts.extraArgs,
        externs: opts.externs,
        bisectSpec: '',
        witness: opts.witness,
        workDir,
        tag: 'dev',
      });
      if (!devRun.ok) {
        console.error(`bisect-fn.mjs: dev profile failed (${devRun.stage}):\n${devRun.stderr}`);
        process.exit(2);
      }
      if (expectedStdout !== null && devRun.stdout !== expectedStdout) {
        console.error('bisect-fn.mjs: dev profile stdout did not match expected output');
        process.exit(2);
      }
      const oracleStdout = expectedStdout ?? devRun.stdout;
      log(
        `dev profile PASSED (${oracleStdout.length} bytes stdout). Bisecting ${opts.profile} pass='${opts.pass}'...`,
      );

      runProbe = (bisectSpec, probeId) => {
        const res = compileAndRunRustFile({
          srcPath,
          profile: opts.profile,
          extraArgs: opts.extraArgs,
          externs: opts.externs,
          bisectSpec,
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
      reproHint = (spec) =>
        `MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_BISECT=${JSON.stringify(spec)} JS_EXTRA_ARGS="js-profile=${opts.profile}${opts.extraArgs ? ` ${opts.extraArgs}` : ''}" scripts/compile_core.sh ${opts.file} /tmp/out.js`;
    }

    const result = bisectFn({
      pass: opts.pass,
      maxDepth: opts.maxDepth,
      runProbe,
      log,
    });
    const payload = {
      ...result,
      profile: opts.cmd ? null : opts.profile,
      excludeCommand: result.culprit ? reproHint(`${opts.pass}:!=${result.culprit}`) : null,
      isolateCommand: result.culprit ? reproHint(`${opts.pass}:=${result.culprit}`) : null,
    };

    if (opts.json) {
      console.log(JSON.stringify(payload, null, 2));
    } else if (result.status === 'already_passes') {
      console.log(`Target already passes with MIRES_BISECT="" (${result.probes} probe).`);
    } else if (result.status === 'outside_pass') {
      console.log(
        `Failure persists even with MIRES_BISECT="${opts.pass}:none" (${result.probes} probes).`,
      );
      console.log(
        'Culprit is outside this pass (try --pass all, or bisect whole-program tiers / MIRES_DISABLE_PASSES via scripts/bisect-pass.mjs).',
      );
    } else if (result.status === 'multi_function_interaction') {
      console.log(
        `Multi-function interaction at prefix '${result.bits}' (${result.probes} probes): neither '${result.bits}0' nor '${result.bits}1' fails alone.`,
      );
      console.log(
        `Candidates (${result.candidates.length}): ${result.candidates.slice(0, 20).join(', ')}${result.candidates.length > 20 ? ' ...' : ''}`,
      );
    } else if (result.status === 'pinpointed') {
      console.log(
        `Pinpointed culprit function for pass '${result.pass}' in ${result.probes} probes (bits='${result.bits}', confirmed=${result.confirmed}):`,
      );
      console.log(`  fn: ${result.culprit}`);
      console.log(`Exclude culprit (fixes failure):\n  ${payload.excludeCommand}`);
      console.log(`Isolate culprit (reproduces failure):\n  ${payload.isolateCommand}`);
    } else {
      console.log(
        `Reached max depth (${opts.maxDepth}) at prefix '${result.bits}' with ${result.candidates.length} candidate(s) (${result.probes} probes).`,
      );
      if (result.candidates.length > 0) {
        console.log(`  candidates: ${result.candidates.join(', ')}`);
      }
    }

    process.exitCode = result.status === 'pinpointed' || result.status === 'already_passes' ? 0 : 1;
  } finally {
    if (ownsTmp && workDir && !opts.keepTmp) {
      rmSync(workDir, { recursive: true, force: true });
    }
  }
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  main();
}
