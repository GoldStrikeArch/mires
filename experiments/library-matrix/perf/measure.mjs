import { execFileSync, fork } from 'node:child_process'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { digestText, inputText, stringifyPreservingNegZero } from '../tools/lib/canonical.mjs'
import { balancedOrders, mulberry32 } from '../tools/lib/protocol.mjs'
import { harnessRoot } from '../tools/lib/registry.mjs'
import { invoke } from '../stress/ipc.mjs'
import { copies, samples, warmups } from './policy.mjs'

const url = path => pathToFileURL(path).href

export async function standard(spec, seed) {
  const arms = Object.entries(spec.files).map(([key, path], i) => {
    const source = url(path) + '?instance=' + key
    const body = spec.adapter?.(source)
    return { key, label: String(i), kind: key === 'npm' ? 'reference' : 'port',
      url: body ? 'data:text/javascript;base64,' + Buffer.from(body).toString('base64') : source }
  })
  const config = {
    library: spec.id, case: spec.name, port: 'rust', design: 'regression', arms,
    output: spec.output, input: spec.input, seed, samples, warmups, minSampleMs: 15, baseIterations: 1,
    expectedInputSha256: await digestText(inputText(spec.input)), expectedChecksum: spec.checksum,
    normalisationUrl: spec.normalisation && url(spec.normalisation), variantUrl: spec.variant && url(spec.variant),
  }
  const raw = execFileSync(process.execPath, [resolve(harnessRoot, 'tools/bench-cell.mjs')], {
    input: stringifyPreservingNegZero(config), timeout: 300000, stdio: ['pipe', 'pipe', 'pipe'],
    maxBuffer: 16 * 1024 * 1024,
  })
  const record = JSON.parse(raw)
  if (record.status !== 'ok' || !record.samplesBalanced || !record.checksumsAgree ||
      !record.deterministic || !record.inputVerified) throw Error(spec.name + ': ' + JSON.stringify(record))
  const times = Object.fromEntries(record.arms.map(a => [a.key, a.sampleMs.map(v => v / a.iterationsPerSample)]))
  return { times, record }
}

export async function large(spec, seed) {
  const children = new Map()
  const keys = [...copies, 'npm', 'bundled']
  const times = Object.fromEntries(keys.map(key => [key, []]))
  const rounds = []
  try {
    for (const key of keys) {
      const child = fork(resolve(harnessRoot, 'stress/worker.mjs'), [spec.name, spec.files[key], spec.form], { execArgv: [] })
      children.set(key, child)
    }
    const random = mulberry32(seed)
    const orders = [...balancedOrders(keys.length, warmups + 1, random), ...balancedOrders(keys.length, samples, random)]
    for (const [i, order] of orders.entries()) {
      const row = {}
      for (const index of order) {
        const key = keys[index]
        row[key] = await invoke(children.get(key), i)
        if (i > warmups) times[key].push(row[key].elapsed)
      }
      for (const [key, result] of Object.entries(row)) {
        if (!result.inputHash || !result.outputHash || result.inputHash !== row.npm.inputHash ||
            result.outputHash !== row.npm.outputHash || result.iterations !== row.npm.iterations ||
            !Number.isFinite(result.elapsed) || result.elapsed <= 0) throw Error(spec.name + ' mismatch in ' + key + ' at round ' + i)
      }
      rounds.push({ phase: i === 0 ? 'first' : i <= warmups ? 'warmup' : 'sample', arms: row })
    }
    return { times, record: { seed, samples, warmups, rounds } }
  } finally {
    for (const child of children.values()) child.kill()
  }
}
