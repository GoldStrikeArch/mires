// One independent npm probe supplies expected results and the common work
// budget. Only complete, correct arms may be used in a ratio.
import { stringifyPreservingNegZero } from './canonical.mjs'
import { balancedOrders, mulberry32, summarize } from './protocol.mjs'
import { sha256 } from './registry.mjs'

const median = values => summarize(values).p50
const geomean = values => Math.exp(values.reduce((sum, value) => sum + Math.log(value), 0) / values.length)

function complete(result, inputs, cycles) {
  return result.rows?.length === inputs.length &&
    Number.isFinite(result.first) && result.first > 0 && Number.isFinite(result.importMs) && result.importMs >= 0 &&
    result.rows.every(({ hash, ms }, index) => hash && ms.length === cycles - (index === 0 ? 1 : 0) &&
      ms.every(time => Number.isFinite(time) && time > 0))
}

export async function measureStress({ inputs, note }, { names, rounds, seed, match, digest }, cell) {
  const inputsSha256 = inputs.map(input => sha256(stringifyPreservingNegZero(input)))
  if (new Set(inputsSha256).size !== inputs.length) throw Error('Repeated stress input')
  const arms = Object.fromEntries(names.map(name => [name, { status: 'ok', imports: [], first: [], samples: [], rssMb: [] }]))
  const row = { note, inputsSha256, arms }
  const probe = await cell('js', 2)
  if (probe.status !== 'ok' || !complete(probe, inputs, 2)) {
    row.error = probe.error?.message ?? (probe.status === 'ok' ? 'Incomplete probe' : probe.status)
    for (const arm of Object.values(arms)) arm.status = 'no-reference'
    return row
  }
  row.expected = probe.rows.map(entry => entry.hash)
  if (digest && row.expected[0] !== digest) throw Error('npm differs from its corpus check receipt')
  const cycleMs = probe.rows.reduce((sum, entry) => sum + entry.ms.at(-1), 0)
  // Short cases target 700 ms on npm. A single input needs at least two
  // calls so there is a sample after the separately reported first call.
  row.cycles = Math.min(200, Math.max(inputs.length > 1 ? 1 : 2, Math.ceil(700 / cycleMs)))
  row.orders = balancedOrders(names.length, rounds, mulberry32(seed)).map(order => order.map(i => names[i]))
  for (const order of row.orders) {
    for (const name of order) {
      const arm = arms[name]
      if (arm.status !== 'ok') continue
      const result = await cell(name, row.cycles)
      if (result.status !== 'ok') {
        arm.status = result.status
        arm.error = result.error?.message ?? result.error?.stderr
        continue
      }
      if (!complete(result, inputs, row.cycles)) {
        arm.status = 'incomplete'
        continue
      }
      const wrong = row.expected.findIndex((hash, i) => result.rows[i].hash !== hash)
      if (wrong >= 0) {
        arm.status = 'mismatch'
        arm.error = 'Output differs from npm on input ' + wrong
        continue
      }
      arm.imports.push(result.importMs)
      arm.first.push(result.first)
      arm.samples.push(result.rows.map(entry => entry.ms))
      if (result.maxRssKb) arm.rssMb.push(result.maxRssKb / 1024)
    }
  }
  // When there is only one cycle, input zero has no warm observations.
  const warm = inputs.map((_, i) => i).slice(row.cycles > 1 ? 0 : 1)
  for (const arm of Object.values(arms)) {
    if (arm.status !== 'ok') continue
    arm.warm = warm.map(i => median(arm.samples.map(samples => median(samples[i]))))
    arm.ms = median(arm.warm)
    arm.importMs = median(arm.imports)
    arm.firstMs = median(arm.first)
    arm.importAndFirstMs = median(arm.imports.map((ms, i) => ms + arm.first[i]))
    if (arm.rssMb.length) arm.peakMb = median(arm.rssMb)
  }
  if (arms.js.status !== 'ok') {
    row.error = 'Incomplete npm timing'
    return row
  }
  // Pair the same warm seeds before computing the geometric mean. A failed
  // or noisy duplicate leaves the raw observations for diagnosis only.
  const relative = (arm, other) => geomean(arm.warm.map((ms, i) => ms / other.warm[i]))
  if (arms['js-again'].status === 'ok') row.duplicateRatio = relative(arms['js-again'], arms.js)
  row.noisy = !(row.duplicateRatio > 0.9 && row.duplicateRatio < 1.1)
  if (row.noisy) return row
  for (const [name, arm] of Object.entries(arms)) {
    if (arm.status !== 'ok') continue
    arm.ratio = relative(arm, arms.js)
    arm.firstRatio = arm.firstMs / arms.js.firstMs
    if (arms.restricted?.status === 'ok') arm.restrictedRatio = relative(arm, arms.restricted)
    if (match?.port === name && arms[match.name].status === 'ok') {
      arm.matchedRatios = { [match.name]: relative(arm, arms[match.name]) }
    }
  }
  return row
}
