function median(values) {
  const ordered = values.toSorted((a, b) => a - b)
  const mid = Math.floor(ordered.length / 2)
  return ordered.length % 2 ? ordered[mid] : (ordered[mid - 1] + ordered[mid]) / 2
}

function checksum(value) {
  // The JS adapters can return signed 32-bit hashes. Do not silently turn
  // missing values, fractions or NaN into plausible checksums with >>> 0.
  if (!Number.isInteger(value) || value < -0x80000000 || value > 0xffffffff) {
    throw Error('Invalid 32-bit checksum')
  }
  return value >>> 0
}

// Keep the warmup and measurement rules in sync with native.rs.
export function sample(work, size, now = () => performance.now()) {
  const result = checksum(work(size))
  function check(value) {
    if (checksum(value) !== result) throw Error('Unstable result within a sample')
  }
  for (let i = 0; i < 3; i++) check(work(size))
  const times = []
  const start = now()
  while (times.length < 5 || now() - start < 1000) {
    const begin = now()
    const value = work(size)
    times.push(now() - begin)
    check(value)
  }
  return { result, ms: median(times) }
}

// Each arm occupies each position twice, with both orders of its neighbors.
const orders = [
  ['native', 'npm', 'mires'], ['mires', 'npm', 'native'],
  ['npm', 'mires', 'native'], ['native', 'mires', 'npm'],
  ['mires', 'native', 'npm'], ['npm', 'native', 'mires'],
]

export function compare(measure) {
  const results = {}
  const samples = []
  for (const [index, order] of orders.entries()) {
    const round = {}
    for (const kind of order) {
      try {
        const { result, ms } = measure(kind)
        if (checksum(result) !== result || !Number.isFinite(ms) || ms <= 0) throw Error('Invalid sample')
        if (Object.hasOwn(results, kind) && results[kind] !== result) throw Error('Unstable result across processes')
        results[kind] = result
        round[kind] = ms
      } catch (error) {
        throw Error(kind + ' round ' + (index + 1) + ' failed: ' + error.message, { cause: error })
      }
    }
    if (results.mires !== results.native) throw Error('Mires and native disagree in round ' + (index + 1))
    samples.push(round)
  }
  const center = kind => median(samples.map(round => round[kind]))
  return {
    results, sameAsNpm: results.mires === results.npm, samples,
    native: center('native'), js: center('npm'), mires: center('mires'),
  }
}
