// Both builds run twice on the same host. Compare round by round so a slow
// runner or CPU frequency change affects the reference and candidate together.
export const copies = ['current', 'repeat', 'baseline', 'control']
export const samples = 24
export const warmups = 6

function quantile(values, p = 0.5) {
  const sorted = values.toSorted((a, b) => a - b)
  const i = (sorted.length - 1) * p
  return sorted[Math.floor(i)] + (i % 1) * (sorted[Math.ceil(i)] - sorted[Math.floor(i)])
}

export function evaluate(times) {
  for (const key of copies.concat('npm' in times ? ['npm', 'bundled'] : [])) {
    const values = times[key]
    if (!Array.isArray(values) || values.length !== samples ||
        !values.every(v => Number.isFinite(v) && v > 0)) throw Error('Invalid timing series for ' + key)
  }
  const median = Object.fromEntries(Object.entries(times).map(([k, v]) => [k, quantile(v)]))
  const aa = [median.current / median.repeat, median.baseline / median.control]
  if (aa.some(x => x < 0.85 || x > 1.18)) return { status: 'noisy', aa, median }

  const ratios = (a, b) => times[a].map((v, i) => v / times[b][i])
  const pairings = ['current', 'repeat'].flatMap(a => ['baseline', 'control'].map(b => ratios(a, b)))
  const paired = times.current.map((_, i) => quantile(pairings.map(pair => pair[i])))
  const ratio = quantile(paired)
  const q1 = quantile(paired, 0.25)
  const q3 = quantile(paired, 0.75)
  const slow = ratio > 1.15 && q1 > 1.05 && pairings.every(pair => quantile(pair) > 1.10)
  const js = times.npm && { npm: quantile(ratios('current', 'npm')), bundled: quantile(ratios('current', 'bundled')) }
  return { status: slow ? 'slow' : 'pass', aa, median, ratio, q1, q3, js }
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

export async function confirm(measure, { maxAttempts = 3, retryDelayMs = 0 } = {}) {
  const attempts = []
  for (let i = 0; i < maxAttempts; i++) {
    const result = evaluate(await measure(i))
    attempts.push(result)
    if (result.status === 'pass') return { status: 'pass', attempts }
    if (attempts.filter(r => r.status === 'slow').length === 2) return { status: 'regression', attempts }
    if (i + 1 < maxAttempts && result.status === 'noisy' && retryDelayMs > 0) {
      await sleep(retryDelayMs)
    }
  }
  return { status: 'inconclusive', attempts }
}
