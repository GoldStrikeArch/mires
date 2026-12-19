import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { repositoryRoot, sha256 } from '../tools/lib/registry.mjs'
import { tasks } from '../stress/data.mjs'
import { bundle } from '../stress/build.mjs'
import { kernelInputs, kernelSource } from '../../fingerprintjs-compare/tools/kernel-inputs.mjs'
import { standard, large } from './measure.mjs'

export const hash = file => sha256(readFileSync(file))
const load = file => import(pathToFileURL(file))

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

export async function prepare(base, ids, full) {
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
  return { cases, compiler: { current: current.compiler, baseline: baseline.compiler } }
}
