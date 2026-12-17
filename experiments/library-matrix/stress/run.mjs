import { fork } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { cpus, loadavg } from 'node:os'
import { parseArgs } from 'node:util'
import { artifactOf, checkReceiptProblem, currentBinding, guardProblem, harnessIdentity, loadRegistry, majorVersion,
  readJson, receiptPaths, receiptsRoot, repoPath, repositoryRoot, sha256, writeJson } from '../tools/lib/registry.mjs'
import { compositeFreshness } from '../tools/lib/composite.mjs'
import { buildAdapter, bundle, output, source } from './build.mjs'
import { revision, tasks } from './data.mjs'

const { values } = parseArgs({ options: {
  samples: { type: 'string', default: '20' }, warmups: { type: 'string', default: '6' },
  cases: { type: 'string', default: Object.keys(tasks).join(',') },
} })
const names = values.cases.split(',')
const samples = Number(values.samples)
const warmups = Number(values.warmups)
if (!Number.isSafeInteger(samples) || samples < 4 || samples % 4 ||
    !Number.isSafeInteger(warmups) || warmups < 1 ||
    new Set(names).size !== names.length || names.some(k => !Object.hasOwn(tasks, k))) throw Error('Invalid cases or sample counts')

const registry = loadRegistry()
const paths = receiptPaths(receiptsRoot({}))
const hashFile = path => sha256(readFileSync(path))
const sources = () => Object.fromEntries(['run.mjs', 'build.mjs', 'worker.mjs', 'data.mjs', 'session.rs',
  'session.mjs', 'pack.rs', 'pack.mjs', '../tools/lib/canonical.mjs'].map(n => [n, hashFile(resolve(source, n))]))
const inputs = sources()
const root = resolve(output, 'runs', new Date().toISOString().replaceAll(':', '-'))
const builds = new Map()

async function artifacts(id) {
  if (builds.has(id)) return builds.get(id)
  const lib = registry.libraries[id]
  const port = registry.ports.find(p => p.library === id && p.language === 'rust')
  const state = compositeFreshness(registry, paths, port)
  if (!state.fresh) throw Error(port.key + ': ' + state.reasons.join(', '))
  const artifact = artifactOf(state.receipt)
  const { identity, binding } = await currentBinding(lib)
  if (identity.errors.length) throw Error(identity.errors.join(', '))
  const check = readJson(resolve(paths.checks, port.key + '--node.json'))
  const gate = { artifact, binding, harness: harnessIdentity('check'),
    environmentMajor: majorVersion({ version: process.version }) }
  const issue = checkReceiptProblem(check, gate) ?? guardProblem(check, gate)
  if (issue) throw Error(issue.reason)
  if (check.library !== id || check.environment !== 'node' || check.port !== 'rust' ||
      check.summary.equal !== binding.corpus.cases) throw Error('Incomplete parity receipt')
  const adapter = await buildAdapter(id)
  const npm = adapter?.reference ?? lib.referencePath
  const js = await bundle(npm, id)
  const rust = adapter?.path ?? resolve(repositoryRoot, artifact.path)
  const compiler = readJson(resolve(port.dir, 'dist/meta.json')).toolchain
  for (const [key, file] of Object.entries({ cli: 'cargo-mires', linker: 'mires-link',
    backend: process.platform === 'darwin' ? 'librustc_codegen_mires.dylib' : 'librustc_codegen_mires.so' })) {
    const hash = hashFile(resolve(repositoryRoot, 'target/release', file))
    if (compiler[key] !== hash || (adapter && adapter.compiler[key] !== hash)) throw Error('Rebuild stale Mires port ' + id)
  }
  const record = { files: { npm, js, rust, repeat: rust }, form: adapter?.form ?? lib.output.form,
    hashes: { npm: hashFile(npm), js: hashFile(js), rust: hashFile(rust) },
    compiler, binding: binding.digest, portHash: artifact.sha256, version: lib.npm.version }
  builds.set(id, record)
  return record
}

function invoke(child, round) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(Error('Worker timeout')), 120000)
    const exit = (code, signal) => finish(Error('Worker exited ' + (signal ?? code)))
    const done = value => finish(null, value)
    function finish(error, value) {
      clearTimeout(timer)
      child.off('message', done).off('exit', exit).off('error', finish)
      if (error) reject(error)
      else resolve(value)
    }
    child.once('message', done).once('exit', exit).once('error', finish)
    child.send(round)
  })
}

const orders = [
  ['npm', 'rust', 'repeat', 'js'], ['rust', 'js', 'npm', 'repeat'],
  ['js', 'repeat', 'rust', 'npm'], ['repeat', 'npm', 'js', 'rust'],
]
console.log('Receipts', repoPath(root))
for (const name of names) {
  const [id] = tasks[name]
  const record = { name, id, revision, inputs, samples, warmups, node: process.version, v8: process.versions.v8,
    cpu: cpus()[0].model, started: new Date().toISOString(), load: loadavg(), rounds: [], status: 'pending' }
  const children = {}
  const path = resolve(root, name + '.json')
  writeJson(path, record)
  try {
    const build = await artifacts(id)
    record.build = build
    for (const [arm, file] of Object.entries(build.files)) {
      children[arm] = fork(resolve(source, 'worker.mjs'), [name, file, build.form], { execArgv: [] })
    }
    for (let i = 0; i <= samples + warmups; i++) {
      const phase = i === 0 ? 'first' : i <= warmups ? 'warmup' : 'sample'
      const order = orders[((i - warmups - 1) % 4 + 4) % 4]
      const arms = {}
      record.rounds.push({ phase, order, arms })
      for (const arm of order) arms[arm] = await invoke(children[arm], i)
      for (const [arm, row] of Object.entries(arms)) {
        if (row.inputHash !== arms.npm.inputHash || row.outputHash !== arms.npm.outputHash ||
            !Number.isFinite(row.elapsed) || row.elapsed <= 0) throw Error(arm + ' mismatch in round ' + i)
      }
    }
    for (const [arm, hash] of Object.entries(build.hashes)) {
      if (hashFile(build.files[arm]) !== hash) throw Error('Artifact changed')
    }
    const port = registry.ports.find(p => p.library === id && p.language === 'rust')
    const state = compositeFreshness(registry, paths, port)
    if (!state.fresh || artifactOf(state.receipt)?.sha256 !== build.portHash ||
        (await currentBinding(registry.libraries[id])).binding.digest !== build.binding) throw Error('Library changed')
    if (JSON.stringify(inputs) !== JSON.stringify(sources())) throw Error('Harness changed')
    record.status = 'verified'
  } catch (error) {
    record.status = 'failed'
    record.error = error.message
    process.exitCode = 1
  } finally {
    for (const child of Object.values(children)) child.kill()
    record.finished = new Date().toISOString()
    record.endLoad = loadavg()
    writeJson(path, record)
    console.log(name, record.status, record.error ?? '')
  }
}
