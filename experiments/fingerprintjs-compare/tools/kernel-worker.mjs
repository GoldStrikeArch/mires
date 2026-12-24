#!/usr/bin/env node
import { kernelInputs, kernelSource } from './kernel-inputs.mjs'
import { pathToFileURL } from 'node:url'
import { runPlannedNodeCell } from '../../library-matrix/tools/lib/planned-node-cell.mjs'
import { fileRecord } from '../../fingerprintjs-rust/tools/common.mjs'

const [oracle, candidate, port, sampleCount, batchMs] = process.argv.slice(2)
function adapter(path, instance) {
  const url = pathToFileURL(path)
  url.searchParams.set('instance', instance)
  const code = kernelSource(url.href)
  return 'data:text/javascript;base64,' + Buffer.from(code).toString('base64')
}

const referenceUrl = adapter(oracle, 'js')
const records = {}
for (const [name, text] of Object.entries(kernelInputs)) {
  const cell = await runPlannedNodeCell({
    library: 'fingerprintjs', port, case: name, design: 'triplet', input: { text, seed: 17 },
    output: { form: 'string', async: false },
    variantUrl: new URL('./kernel-variant.mjs', import.meta.url).href,
    arms: [
      { key: 'a', label: 'A', kind: 'port', url: adapter(candidate, 'a') },
      { key: 'js', label: 'J', kind: 'reference', url: referenceUrl },
      { key: 'b', label: 'B', kind: 'port', url: adapter(candidate, 'b') },
    ],
    comparisons: [{ name: 'port/js', of: ['a', 'js'] }, { name: 'A/A', of: ['a', 'b'] }, { name: 'b/js', of: ['b', 'js'] }],
    samples: Number(sampleCount), warmups: 6, minSampleMs: Number(batchMs), baseIterations: 1, seed: 17,
  }, 'js')
  records[name] = cell
}
console.log(JSON.stringify({ port, candidate: await fileRecord(candidate), oracle: await fileRecord(oracle), records }))
