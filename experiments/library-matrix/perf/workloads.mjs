import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { relative, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { repositoryRoot, sha256 } from '../tools/lib/registry.mjs'
import { tasks } from '../stress/data.mjs'
import { kernelInputs, kernelSource } from '../../fingerprintjs-compare/tools/kernel-inputs.mjs'
import { standard, large } from './measure.mjs'

export const hash = file => sha256(readFileSync(file))
const load = file => import(pathToFileURL(file))
const SKIP_DIRS = new Set(['dist', 'target', 'node_modules', '_build', 'build', 'elm-stuff', 'kotlin-emit'])

function walkAuthored(rootDir, baseDir = rootDir, out = {}) {
  if (!existsSync(baseDir)) return out
  for (const entry of readdirSync(baseDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    if (entry.name.startsWith('.')) continue
    const full = resolve(baseDir, entry.name)
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) continue
      walkAuthored(rootDir, full, out)
    } else if (entry.isFile()) {
      out[relative(rootDir, full).replaceAll('\\', '/')] = hash(full)
    }
  }
  return out
}

function scopeInventory(repoDir, spec) {
  const full = resolve(repoDir, spec.path)
  if (spec.file) {
    return existsSync(full) ? { [spec.path]: hash(full) } : {}
  }
  return walkAuthored(repoDir, full)
}

export function verifyPortSources(baseRoot, candidateRoot, ids, { full = false, allowPortDiff = false } = {}) {
  const scopes = ids.map(id => ({ name: `ports/${id}/rust`, path: `experiments/library-matrix/ports/${id}/rust` }))
  if (full) {
    scopes.push(
      { name: 'fingerprintjs-rust/src', path: 'experiments/fingerprintjs-rust/src' },
      { name: 'fingerprintjs-rust/Cargo.toml', path: 'experiments/fingerprintjs-rust/Cargo.toml', file: true },
      { name: 'fingerprintjs-rust/Cargo.lock', path: 'experiments/fingerprintjs-rust/Cargo.lock', file: true },
      { name: 'oracle/bench/src', path: 'oracle/bench/src' },
      { name: 'oracle/bench/Cargo.toml', path: 'oracle/bench/Cargo.toml', file: true },
      { name: 'oracle/bench/Cargo.lock', path: 'oracle/bench/Cargo.lock', file: true },
    )
  }
  const diffs = []
  for (const scope of scopes) {
    const before = scopeInventory(baseRoot, scope)
    const after = scopeInventory(candidateRoot, scope)
    const keys = [...new Set([...Object.keys(before), ...Object.keys(after)])].sort()
    const changed = []
    const added = []
    const removed = []
    for (const key of keys) {
      if (!(key in before)) added.push(key)
      else if (!(key in after)) removed.push(key)
      else if (before[key] !== after[key]) changed.push(key)
    }
    if (changed.length || added.length || removed.length) {
      diffs.push({ scope: scope.name, changed, added, removed })
    }
  }
  if (diffs.length && !allowPortDiff) {
    const summary = diffs
      .map(d => `${d.scope}: ${[...d.changed, ...d.added.map(f => '+' + f), ...d.removed.map(f => '-' + f)].join(', ')}`)
      .join('; ')
    throw Error(
      `Rust benchmark sources changed relative to pinned baseline (${summary}). ` +
      'Compiler-only attribution requires identical benchmark sources; review and bump the pinned baseline, ' +
      'or pass --allow-port-diff (MIRES_PERF_ALLOW_PORT_DIFF=1) for an end-to-end comparison.',
    )
  }
  return {
    ok: diffs.length === 0,
    comparisonKind: diffs.length === 0 ? 'compiler-only' : 'end-to-end-port-diff',
    diffs,
  }
}

export async function preflightBindings(baseRoot, candidateRoot, ids) {
  const apiCurrent = await load(resolve(candidateRoot, 'experiments/library-matrix/tools/lib/registry.mjs'))
  const apiBase = await load(resolve(baseRoot, 'experiments/library-matrix/tools/lib/registry.mjs'))
  const regCurrent = apiCurrent.loadRegistry()
  const regBase = apiBase.loadRegistry()
  for (const id of ids) {
    const curLib = regCurrent.libraries[id]
    const baseLib = regBase.libraries[id]
    if (!curLib || !baseLib) throw Error(`${id}: missing library in registry`)
    const a = await apiCurrent.currentBinding(curLib)
    const b = await apiBase.currentBinding(baseLib)
    if (a.identity.errors.length) throw Error(`${id} (candidate): ${a.identity.errors.join(', ')}`)
    if (b.identity.errors.length) throw Error(`${id} (baseline): ${b.identity.errors.join(', ')}`)
    if (a.binding.digest !== b.binding.digest || baseLib.bench.cases.some(c => !curLib.bench.cases.includes(c))) {
      throw Error(`${id}: library binding changed. Review the performance baseline.`)
    }
  }
}

function arms(current, baseline, npm, bundled) {
  return { current, repeat: current, baseline, control: baseline, ...(npm && { npm, bundled }) }
}

// Resolve each checkout's receipts using the code that produced them. The timing
// harness and all inputs, including npm controls, come from the candidate.
async function checkout(root) {
  const matrix = resolve(root, 'experiments/library-matrix')
  const api = await load(resolve(matrix, 'tools/lib/registry.mjs'))
  const { compositeFreshness } = await load(resolve(matrix, 'tools/lib/composite.mjs'))
  const { buildAdapter } = await load(resolve(matrix, 'stress/build.mjs'))
  const registry = api.loadRegistry()
  const paths = api.receiptPaths(api.receiptsRoot({}))
  const binaries = { cli: 'cargo-mires', linker: 'mires-link',
    backend: process.platform === 'darwin' ? 'librustc_codegen_mires.dylib' : 'librustc_codegen_mires.so' }
  const compiler = Object.fromEntries(Object.entries(binaries).map(([k, f]) => [k, hash(resolve(root, 'target/release', f))]))
  function verify(toolchain) {
    for (const [key, digest] of Object.entries(compiler)) {
      if (toolchain[key] !== digest) throw Error(root + ': mixed compiler binaries for ' + key)
    }
  }
  async function library(id, adapter) {
    const lib = registry.libraries[id]
    const port = registry.ports.find(p => p.library === id && p.language === 'rust')
    const state = compositeFreshness(registry, paths, port)
    if (!state.fresh) throw Error(port.key + ': ' + state.reasons.join(', '))
    const artifact = api.artifactOf(state.receipt)
    const { identity, binding, corpus } = await api.currentBinding(lib)
    if (identity.errors.length) throw Error(identity.errors.join(', '))
    const check = api.readJson(resolve(paths.checks, port.key + '--node.json'))
    const gate = { artifact, binding, harness: api.harnessIdentity('check'),
      environmentMajor: api.majorVersion({ version: process.version }) }
    const problem = api.checkReceiptProblem(check, gate) ?? api.guardProblem(check, gate)
    if (problem || check.summary.equal !== binding.corpus.cases) throw Error(problem?.reason ?? 'Incomplete parity check')
    verify(state.receipt.meta.toolchain)
    const extra = adapter && await buildAdapter(id)
    if (extra) verify(extra.compiler)
    return { lib, binding, corpus, check, extra, file: resolve(root, artifact.path) }
  }
  return { compiler, library, registry }
}

export async function prepare(base, ids, full, options = {}) {
  const allowPortDiff = options.allowPortDiff ?? process.env.MIRES_PERF_ALLOW_PORT_DIFF === '1'
  const sourceParity = verifyPortSources(base, repositoryRoot, ids, { full, allowPortDiff })
  // Load bundler dependencies lazily so preflight checks and unit tests work before `npm ci`.
  const { bundle } = await import('../stress/build.mjs')
  const current = await checkout(repositoryRoot)
  const baseline = await checkout(base)
  if (full) {
    const pinned = await load(resolve(base, 'experiments/library-matrix/stress/data.mjs'))
    const required = Object.values(baseline.registry.libraries)
      .filter(lib => lib.bench?.cases.length && lib.environments.includes('node'))
    if (required.some(lib => !ids.includes(lib.id)) ||
        Object.keys(pinned.tasks).some(name => tasks[name]?.[0] !== pinned.tasks[name][0])) {
      throw Error('A pinned performance workload is missing')
    }
  }
  const cases = []
  const stress = Object.entries(tasks).filter(([name]) => full || name === 'diff-block')
  for (const id of ids) {
    const big = stress.filter(([, [library]]) => library === id)
    const a = await current.library(id, big.length > 0)
    const b = await baseline.library(id, big.length > 0)
    if (a.binding.digest !== b.binding.digest || b.lib.bench.cases.some(c => !a.lib.bench.cases.includes(c))) throw Error(id + ': library binding changed. Review the performance baseline.')
    const { lib } = a
    const bundled = await bundle(lib.referencePath, id)
    for (const name of lib.bench.cases) {
      const checksum = a.check.cases.find(c => c.id === name)?.referenceDigest
      if (!checksum || b.check.cases.find(c => c.id === name)?.referenceDigest !== checksum) {
        throw Error(id + ': mismatched reference checksums for ' + name)
      }
      cases.push({ id, name, measure: standard, input: a.corpus.cases.find(c => c.id === name).input,
        checksum, output: lib.output, normalisation: lib.normalisationPath, variant: lib.benchVariantPath,
        files: arms(a.file, b.file, lib.referencePath, bundled) })
    }
    const files = a.extra
      ? arms(a.extra.path, b.extra.path, a.extra.reference, await bundle(a.extra.reference, id + '-stress'))
      : arms(a.file, b.file, lib.referencePath, bundled)
    for (const [name] of big) cases.push({ id, name, measure: large, files, form: a.extra?.form ?? lib.output.form })
  }
  if (full) {
    const fp = root => resolve(root, 'experiments/fingerprintjs-rust/dist/boundary/fp.esm.min.js')
    const oracle = resolve(repositoryRoot, 'experiments/fingerprintjs/dist/fp.esm.min.js')
    for (const [name, text] of Object.entries(kernelInputs)) {
      cases.push({ id: 'fingerprintjs', name, measure: standard, input: { text, seed: 17 },
        output: { form: 'string', async: false }, adapter: kernelSource,
        variant: resolve(repositoryRoot, 'experiments/fingerprintjs-compare/tools/kernel-variant.mjs'),
        files: arms(fp(repositoryRoot), fp(base), resolve(repositoryRoot, 'experiments/fingerprintjs/dist/fp.esm.js'), oracle) })
    }
    for (const id of ['leptos', 'dioxus']) {
      const file = root => resolve(root, 'target/oracle-work/bench/mires-out', id, 'release-speed', 'bench_' + id + '.mjs')
      cases.push({ id, name: 'framework', measure: standard, input: 5, output: { form: 'json', async: false },
        adapter: url => 'import * as m from ' + JSON.stringify(url) + '; export const run = m.bench_run ?? m.benchRun',
        files: arms(file(repositoryRoot), file(base)) })
    }
  }
  return { cases, compiler: { current: current.compiler, baseline: baseline.compiler }, sourceParity }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [flag, base, mode, list, extra] = process.argv.slice(2)
  const ids = (list || '').split(',').filter(Boolean)
  const full = mode === '--full'
  const allowPortDiff = extra === '--allow-port-diff' || process.env.MIRES_PERF_ALLOW_PORT_DIFF === '1'
  if (flag === '--preflight-sources') {
    const result = verifyPortSources(resolve(base), repositoryRoot, ids, { full, allowPortDiff })
    console.log(`Perf source preflight: ${result.comparisonKind}${result.diffs.length ? ` (${result.diffs.length} changed scope(s))` : ''}`)
  } else if (flag === '--preflight-bindings') {
    await preflightBindings(resolve(base), repositoryRoot, ids)
    console.log(`Perf binding preflight: ${ids.length} library bindings matched`)
  } else {
    throw Error('usage: workloads.mjs --preflight-sources|--preflight-bindings <base> <--quick|--full> <libs> [--allow-port-diff]')
  }
}
