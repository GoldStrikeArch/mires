// Diagnostic only. Isolate jsdiff's use of negative array keys, keeping its linked
// components, tokenization, pruning and tie-breaking unchanged.
import { fork } from 'node:child_process'
import { once } from 'node:events'
import { readFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { rollup } from 'rollup'
import { minify } from 'terser'
import { canonicalText } from '../tools/lib/canonical.mjs'
import { runCell } from '../tools/lib/protocol.mjs'
import { harnessRoot, readJson, sha256, writeJson } from '../tools/lib/registry.mjs'
import { output, save, source } from './build.mjs'
import { tasks } from './data.mjs'
import { summarize } from './measurements.mjs'

const base = resolve(harnessRoot, 'node_modules/diff/libesm/diff/base.js')
const original = readFileSync(base, 'utf8')
if (sha256(original) !== 'faa81734df6ea7f8034efc5572ad1bbf19c50b300fdd183baf0d7813c5eec3b2') {
  throw Error('Review the diagnostic against the installed version of jsdiff')
}
const shifted = original.replaceAll('bestPath[0]', 'bestPath[offset]')
  .replaceAll('bestPath[diagonalPath', 'bestPath[offset + diagonalPath')
  .replace('const bestPath = [{ oldPos: -1, lastComponent: undefined }];',
    'const offset = oldLen + newLen + 1; const bestPath = new Array(2 * offset + 1); bestPath[offset] = { oldPos: -1, lastComponent: undefined };')
const build = await rollup({
  input: resolve(harnessRoot, 'libraries/diff/reference.mjs'),
  plugins: [{ name: 'offset-diagonals', load(id) { if (id === base) return shifted } }],
})
if (!build.watchFiles.includes(base)) throw Error('Diff module not found')
const { output: chunks } = await build.generate({ format: 'es' })
await build.close()
const { code } = await minify(chunks[0].code, { module: true, safari10: true, format: { comments: false } })
const offset = save('offset-' + sha256(code) + '.mjs', code)
const runs = resolve(output, 'runs')
const root = resolve(runs, process.argv[2] ?? readdirSync(runs).sort().at(-1))
// Replay the original process-isolated schedule with only the bundled JS slot replaced.
async function replay(data) {
  const expected = data.rounds[0].arms.npm
  const workers = {}
  const rounds = []
  try {
    for (const [key, path] of Object.entries({ ...data.build.files, js: offset })) {
      workers[key] = fork(resolve(source, 'worker.mjs'), [data.name, path, 'json'], { execArgv: [] })
    }
    for (const { order, phase } of data.rounds) {
      const arms = {}
      for (const arm of order) {
        const response = once(workers[arm], 'message', { signal: AbortSignal.timeout(30000) })
        workers[arm].send(rounds.length)
        const [row] = await response
        if (row.inputHash !== expected.inputHash || row.outputHash !== expected.outputHash) throw Error('Different result')
        arms[arm] = row
      }
      rounds.push({ order, phase, arms })
    }
    return { name: data.name, variantHash: sha256(code), summary: summarize({ ...data, rounds }), rounds }
  } finally {
    for (const child of Object.values(workers)) child.kill()
  }
}

const rows = []
for (const name of ['diff-editor', 'diff-workspace', 'patch-editor']) {
  const row = readJson(resolve(root, name + '.json'))
  const summary = summarize(row)
  if (!summary.paired) throw Error('No qualified measurement for ' + name)
  const { input } = tasks[name][1]()
  const { files, hashes } = row.build
  const expected = row.rounds[0].arms.npm
  if (sha256(JSON.stringify(input)) !== expected.inputHash ||
      sha256(readFileSync(files.js)) !== hashes.js || sha256(readFileSync(files.rust)) !== hashes.rust) throw Error('Stale run')
  const adjusted = await import(pathToFileURL(offset))
  if (sha256(canonicalText(adjusted.run(input), 'json')) !== expected.outputHash ||
      sha256(JSON.stringify(input)) !== expected.inputHash) throw Error('Different result from diagnostic variant')
  const result = await replay(row)
  rows.push({ ...result, upstreamHash: sha256(original), expectedChecksum: 'sha256:' + expected.outputHash })
  console.log(name, 'isolated', result.summary.status, result.summary.median)
}
writeJson(resolve(root, 'isolated-offset.json'), { js: 'offset', rows })
