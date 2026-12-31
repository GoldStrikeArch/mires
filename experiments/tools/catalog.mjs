#!/usr/bin/env node
// Unified in-place experiment catalog referencing existing paths across library-matrix,
// fingerprintjs-compare, browser-workloads, react-compiler-bench, crates, stress, and diagnostics.
// Keeps each suite's correctness contract, ranking group, and measurement unit explicit so
// incompatible suites are never collapsed into a single ranking.

import { existsSync, readFileSync } from 'node:fs'
import { dirname, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { REQUIRED_ARTIFACTS } from '../fingerprintjs-compare/tools/ports.mjs'

const here = dirname(fileURLToPath(import.meta.url))
export const experimentsRoot = resolve(here, '..')
export const repoRoot = resolve(experimentsRoot, '..')

const rel = (path) => relative(repoRoot, path).replaceAll('\\', '/')

export function loadUnifiedCatalog() {
  const matrixPath = resolve(experimentsRoot, 'library-matrix/matrix.json')
  const matrix = JSON.parse(readFileSync(matrixPath, 'utf8'))
  const fpPath = resolve(experimentsRoot, 'fingerprintjs-compare/ports.json')
  const fp = JSON.parse(readFileSync(fpPath, 'utf8'))

  const suites = {
    'library-matrix': {
      kind: 'library-matrix',
      rankingGroup: 'matrix-per-workload',
      measurementUnit: 'ms/call (p50 ratio vs npm and bundled control)',
      registry: rel(matrixPath),
      contract: 'experiments/library-matrix/README.md',
      libraries: Object.entries(matrix.libraries).map(([id, lib]) => ({
        id,
        label: lib.label,
        role: lib.role ?? 'library',
        environments: lib.environments,
        timedCases: lib.bench?.cases ?? [],
        ports: (matrix.ports[id] ?? []).map((entry) => {
          const p = typeof entry === 'string' ? { id: entry, language: entry } : entry
          return {
            id: p.id,
            language: p.language,
            dir: rel(p.dir ? resolve(experimentsRoot, 'library-matrix', p.dir) : resolve(experimentsRoot, 'library-matrix/ports', id, p.id)),
          }
        }),
      })),
    },
    'fingerprintjs-kernel': {
      kind: 'matrix-kernel',
      rankingGroup: 'fingerprintjs-murmur-kernel',
      measurementUnit: 'ms/call (p50 ratio vs minified TypeScript oracle)',
      registry: rel(fpPath),
      adapter: 'experiments/fingerprintjs-compare/tools/kernel-worker.mjs',
      contract: 'experiments/fingerprintjs-compare/CONTRACT.md',
      ports: fp.ports.map((port) => ({
        id: port.id,
        label: port.label,
        family: port.family || port.kind,
        profile: port.profile,
        runtimeDefault: Boolean(port.runtimeDefault),
        kernelKind: port.kind === 'rust-hybrid' ? 'js-kernel' : 'compiled',
        dir: rel(resolve(experimentsRoot, 'fingerprintjs-compare', port.dir)),
        dist: rel(resolve(experimentsRoot, 'fingerprintjs-compare', port.dist)),
      })),
    },
    'fingerprintjs-package': {
      kind: 'package-and-browser-lifecycle',
      rankingGroup: 'fingerprintjs-end-to-end',
      measurementUnit: 'browser total p95 + 8-format package parity',
      registry: rel(fpPath),
      receiptTool: 'experiments/fingerprintjs-compare/tools/build-receipt.mjs',
      contract: 'experiments/fingerprintjs-compare/CONTRACT.md',
      requiredArtifacts: REQUIRED_ARTIFACTS,
      oracle: {
        id: fp.oracle.id,
        dir: rel(resolve(experimentsRoot, 'fingerprintjs-compare', fp.oracle.dir)),
        dist: rel(resolve(experimentsRoot, 'fingerprintjs-compare', fp.oracle.dist)),
        frozen: true,
      },
      ports: fp.ports.map((port) => ({
        id: port.id,
        label: port.label,
        family: port.family || port.kind,
        profile: port.profile,
        runtimeDefault: Boolean(port.runtimeDefault),
        dir: rel(resolve(experimentsRoot, 'fingerprintjs-compare', port.dir)),
        dist: rel(resolve(experimentsRoot, 'fingerprintjs-compare', port.dist)),
      })),
    },
    'browser-workloads': {
      kind: 'compiler-diagnostic',
      rankingGroup: 'diagnostic-only',
      measurementUnit: 'semantic parity + reduced workload ms/call',
      dir: 'experiments/browser-workloads',
      runner: 'experiments/browser-workloads/tools/run.mjs',
      contract: 'experiments/browser-workloads/README.md',
      present: existsSync(resolve(experimentsRoot, 'browser-workloads/tools/run.mjs')),
    },
    'react-compiler-bench': {
      kind: 'react-experiment',
      rankingGroup: 'react-compiler-comparison',
      measurementUnit: 'SSR ms/call + happy-dom client interaction ms/call',
      dir: 'experiments/react-compiler-bench',
      runner: 'experiments/react-compiler-bench/bench.mjs',
      present: existsSync(resolve(experimentsRoot, 'react-compiler-bench/bench.mjs')),
    },
    'published-crates': {
      kind: 'alternative-implementations',
      rankingGroup: 'native-vs-mires-crates',
      measurementUnit: 'mires vs native Rust crate elapsed ratio',
      dir: 'experiments/library-matrix/crates',
      runner: 'experiments/library-matrix/crates/run.mjs',
      present: existsSync(resolve(experimentsRoot, 'library-matrix/crates/run.mjs')),
    },
    'stress-and-diagnostics': {
      kind: 'stress-and-correctness-diagnostics',
      rankingGroup: 'non-ranked-diagnostics',
      measurementUnit: 'pass/fail differential parity + Zed application stress ms',
      stressDir: 'experiments/library-matrix/stress',
      diagnosticsDir: 'experiments/library-matrix/mires-bugs',
      nativeDiffRunner: 'experiments/library-matrix/mires-bugs/native-diff/run.sh',
      present: existsSync(resolve(experimentsRoot, 'library-matrix/mires-bugs/native-diff/run.sh')),
    },
  }

  return { schema: 1, suites }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const catalog = loadUnifiedCatalog()
  if (process.argv.includes('--json')) {
    process.stdout.write(`${JSON.stringify(catalog, null, 2)}\n`)
  } else {
    const lm = catalog.suites['library-matrix']
    const fp = catalog.suites['fingerprintjs-package']
    console.log(`library-matrix: ${lm.libraries.length} libraries, ${lm.libraries.reduce((n, l) => n + l.ports.length, 0)} ports (${lm.rankingGroup})`)
    console.log(`fingerprintjs-package: 1 oracle + ${fp.ports.length} profiles, ${fp.requiredArtifacts.length} required artifacts (${fp.rankingGroup})`)
    console.log(`fingerprintjs-kernel: ${catalog.suites['fingerprintjs-kernel'].ports.length} profiles (${catalog.suites['fingerprintjs-kernel'].rankingGroup})`)
    for (const key of ['browser-workloads', 'react-compiler-bench', 'published-crates', 'stress-and-diagnostics']) {
      console.log(`${key}: ${catalog.suites[key].kind} (${catalog.suites[key].rankingGroup})`)
    }
  }
}
