const arms = ['npm', 'js', 'rust', 'repeat']

function quantile(values, p) {
  const sorted = values.slice().sort((a, b) => a - b)
  const i = (sorted.length - 1) * p
  const lower = Math.floor(i)
  return sorted[lower] + (sorted[Math.ceil(i)] - sorted[lower]) * (i - lower)
}

export function summarize(record) {
  const { samples, warmups, rounds } = record
  if (record.status !== 'verified' || !Number.isSafeInteger(samples) || samples < 4 || samples % 4 ||
      !Number.isSafeInteger(warmups) || warmups < 1 || rounds.length !== samples + warmups + 1) {
    throw Error(record.error ?? 'Incomplete run')
  }
  for (const [i, row] of rounds.entries()) {
    const expected = i === 0 ? 'first' : i <= warmups ? 'warmup' : 'sample'
    if (row.phase !== expected || row.order.length !== 4) throw Error('Incorrect phase or order')
    const base = row.arms.npm
    for (const key of arms) {
      const cell = row.arms[key]
      if (!row.order.includes(key) || !Number.isFinite(cell.elapsed) || cell.elapsed <= 0 ||
          !Number.isSafeInteger(cell.iterations) || cell.iterations < 1 || cell.iterations !== base.iterations ||
          !cell.inputHash || !cell.outputHash || cell.inputHash !== base.inputHash || cell.outputHash !== base.outputHash) {
        throw Error('Invalid comparison at round ' + i)
      }
    }
  }
  const measured = rounds.filter(row => row.phase === 'sample')
  for (let i = 0; i < measured.length; i += 4) {
    const block = measured.slice(i, i + 4)
    const pairs = block.flatMap(({ order }) => order.slice(1).map((b, j) => order[j] + '/' + b))
    if (new Set(pairs).size !== 12 || arms.some(k => new Set(block.map(row => row.order.indexOf(k))).size !== 4)) {
      throw Error('Unbalanced sample order')
    }
  }
  const median = Object.fromEntries(arms.map(k => [k, quantile(measured.map(row => row.arms[k].elapsed), 0.5)]))
  const aa = median.rust / median.repeat
  const base = rounds[0].arms.npm
  const info = { name: record.name, samples, scope: base.scope, hits: base.hits, terms: base.terms, aa, median }
  if (samples < 16) return { ...info, status: 'smoke' }
  if (aa < 0.85 || aa > 1.18) return { ...info, status: 'noisy' }
  const paired = {}
  for (const port of ['rust', 'repeat']) {
    for (const js of ['npm', 'js']) {
      const ratios = measured.map(row => row.arms[port].elapsed / row.arms[js].elapsed)
      paired[port + '/' + js] = {
        median: quantile(ratios, 0.5), q1: quantile(ratios, 0.25), q3: quantile(ratios, 0.75),
      }
    }
  }
  const controls = Object.values(paired)
  const status = controls.every(p => p.q3 < 0.90) ? 'Mires' : controls.every(p => p.q1 > 1.10) ? 'JS' : 'mixed'
  return { ...info, status, paired }
}
