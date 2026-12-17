#!/usr/bin/env node
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parse } from 'acorn'
import { minify } from 'terser'
import { buildMires } from '../../library-matrix/languages/rust/compile.mjs'
import { rollupBundle } from '../../library-matrix/languages/common.mjs'
import { args, fileRecord, sha256, stableJson } from '../../fingerprintjs-rust-compact/tools/common.mjs'

const root = fileURLToPath(new URL('../', import.meta.url))
const options = args()
for (const key of Object.keys(options)) {
  if (!['_', 'build', 'output', 'receipt', 'only', 'profile'].includes(key)) throw Error('Unknown option: ' + key)
}
const build = resolve(options.build || resolve(root, '_build'))
const dist = resolve(options.output || resolve(root, 'dist'))
const receiptPath = resolve(options.receipt || resolve(root, 'results/build.json'))
const entries = (await readdir(resolve(root, 'entries'))).filter(name => name.endsWith('.rs')).map(name => name.slice(0, -3)).sort()
const workloads = options.only ? String(options.only).split(',') : entries
const profile = options.profile || 'release-speed'
const receipt = { generatedAt: new Date().toISOString(), profile, workloads: {}, status: { passed: false } }
await mkdir(dirname(receiptPath), { recursive: true })
await writeFile(receiptPath, stableJson(receipt))
for (const name of workloads) {
  if (!entries.includes(name)) throw Error('Unknown workload: ' + name)
  const dir = resolve(build, name)
  const output = resolve(dist, name)
  await mkdir(output, { recursive: true })
  const crate = 'browser_workload_' + name
  const { compiler, program } = buildMires({
    name: crate, dir, profile, entry: resolve(root, 'entries', name + '.rs'),
    dependency: { name: 'browser-workloads', path: root },
  })
  const facade = resolve(dir, 'facade.js')
  await writeFile(facade, name.startsWith('workbox')
    ? `import { workload_register } from './${crate}.mjs'; workload_register()\n`
    : `export { workload_run as run } from './${crate}.mjs'\n`)
  const { code, warnings } = await rollupBundle(facade)
  if (warnings.length) throw Error(warnings.join('\n'))
  const min = await minify(code, { ecma: 2018, module: true, safari10: true, format: { comments: false } })
  if (!min.code) throw Error('Missing Terser output for ' + name)
  for (const [file, text] of [['index.js', code], ['index.min.js', min.code]]) {
    parse(text, { sourceType: 'module', ecmaVersion: 2018 })
    await writeFile(resolve(output, file), text + '\n')
  }
  receipt.workloads[name] = {
    compiler, program: sha256(await readFile(program)), artifact: await fileRecord(resolve(output, 'index.min.js')),
  }
}
receipt.status.passed = true
await writeFile(receiptPath, stableJson(receipt))
console.log(receiptPath)
