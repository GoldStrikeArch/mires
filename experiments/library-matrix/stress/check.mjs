// Check the common operation-script interface even when a port has no persistent session API.
import { spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { canonicalText } from '../tools/lib/canonical.mjs'
import { compositeFreshness } from '../tools/lib/composite.mjs'
import { artifactOf, currentBinding, loadRegistry, receiptPaths, receiptsRoot, sha256, writeJson } from '../tools/lib/registry.mjs'
import { revision, tasks } from './data.mjs'
import { output } from './build.mjs'

const file = fileURLToPath(import.meta.url)
const registry = loadRegistry()
const paths = receiptPaths(receiptsRoot({}))
const groups = {
  diff: ['diff-editor', 'diff-workspace', 'patch-editor', 'diff-block', 'diff-scattered'],
  minisearch: ['exact-20k'],
  jmespath: ['filter-20k', 'sort-20k'],
  'd3-hierarchy': ['treemap'],
  'lz-string': ['lz-settings'],
  marked: ['markdown'],
  fflate: ['deflate'],
}

function inputFor(name) {
  const [id, load] = tasks[name]
  const { input } = load(0)
  if (id === 'minisearch') {
    const queries = ['exact-20k', 'prefix-20k', 'fuzzy-20k'].flatMap(k => tasks[k][1]().input.queries)
    return { options: input.options, operations: [
      { op: 'addAll', documents: input.documents }, { op: 'stats' },
      ...queries.map(([query, options]) => ({ op: 'search', query, options })),
    ] }
  }
  if (id === 'lz-string') {
    return { op: 'compress', format: 'base64', data: Array.from({ length: input.length }, (_, i) => input.charCodeAt(i)) }
  }
  return input
}

async function probe(id, modulePath) {
  const { run } = await import(pathToFileURL(modulePath))
  const hashes = {}
  for (const name of groups[id]) {
    const input = inputFor(name)
    const before = JSON.stringify(input)
    const result = run(input)
    if (id === 'minisearch' && (result.results.length !== 26 || result.results.some(row => row.error || row.warnings) ||
        result.results.slice(2).some(row => !row.hits.length))) throw Error('Invalid search results')
    if (JSON.stringify(input) !== before) throw Error('Mutation in ' + name)
    hashes[name] = { input: sha256(before), output: sha256(canonicalText(result, registry.libraries[id].output.form)) }
  }
  console.log(JSON.stringify(hashes))
}

function capture(id, path) {
  const child = spawnSync(process.execPath, ['--max-old-space-size=2048', file, '--probe', id, path],
    { encoding: 'utf8', timeout: 90000, killSignal: 'SIGKILL' })
  if (child.status !== 0) throw Error(String(child.error ?? child.signal ?? child.stderr.slice(-800)))
  return JSON.parse(child.stdout.trim().split('\n').at(-1))
}

async function check() {
  const report = { revision, node: process.version, started: new Date().toISOString(), passed: false, libraries: {} }
  const path = resolve(output, 'cross-check.json')
  writeJson(path, report)
  for (const [id, names] of Object.entries(groups)) {
    const library = registry.libraries[id]
    const { identity, binding } = await currentBinding(library)
    if (identity.errors.length) throw Error(identity.errors.join(', '))
    const reference = capture(id, library.referencePath)
    const rows = []
    report.libraries[id] = { reference, binding: binding.digest, rows }
    for (const port of registry.ports.filter(p => p.library === id)) {
      const row = { language: port.language }
      rows.push(row)
      try {
        const state = compositeFreshness(registry, paths, port)
        if (!state.fresh) throw Error(state.reasons.join(', '))
        const path = resolve(port.dir, 'dist/index.min.js')
        row.artifact = artifactOf(state.receipt).sha256
        const actual = capture(id, path)
        if (sha256(readFileSync(path)) !== row.artifact) throw Error('Artifact changed during check')
        row.mismatches = names.filter(k => reference[k].input !== actual[k].input || reference[k].output !== actual[k].output)
        if (row.mismatches.length) throw Error('Different results for ' + row.mismatches.join(', '))
        row.passed = true
      } catch (error) {
        row.error = error.message
        console.error(port.key, row.error)
        process.exitCode = 1
      }
    }
    console.log(id, rows.filter(row => row.passed).length, '/', rows.length, 'ports')
    writeJson(path, report)
  }
  report.passed = !process.exitCode
  writeJson(path, report)
}

if (process.argv[2] === '--probe') await probe(process.argv[3], process.argv[4])
else await check()
