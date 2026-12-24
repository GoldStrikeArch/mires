import { fileURLToPath } from 'node:url'
import { digestText, inputText } from './canonical.mjs'
import { runNodeCell } from './cells.mjs'

const script = fileURLToPath(new URL('../bench-cell.mjs', import.meta.url))
const invoke = config => runNodeCell(script, config, { callTimeoutMs: 300_000, totalTimeoutMs: 300_000 })

// Use the parity receipt when available. Standalone kernels have no matrix receipt,
// so run just the designated reference in a fresh process to establish the digest.
export async function runPlannedNodeCell(config, referenceKey) {
  const reference = config.arms.find(arm => arm.key === referenceKey)
  if (!reference) throw Error('Missing reference arm: ' + referenceKey)
  const cell = {
    ...config, referenceUrl: reference.url,
    expectedInputSha256: config.expectedInputSha256 ?? await digestText(inputText(config.input)),
  }
  if (cell.expectedChecksum == null) {
    const base = await invoke({ ...cell, mode: 'checksum', arms: [reference] })
    if (base.status !== 'ok') return base
    cell.expectedChecksum = base.checksum
    cell.expectedChecksumSource = 'isolated ' + referenceKey + ' arm'
  }
  // Neither calibration nor variant verification may warm a measured module.
  const prepared = await invoke({ ...cell, prepare: true, challengeCount: cell.arms.length })
  if (prepared.status !== 'ok') return prepared
  if (!prepared.plan) throw Error('Missing oracle plan')
  return invoke({ ...cell, plan: prepared.plan })
}
