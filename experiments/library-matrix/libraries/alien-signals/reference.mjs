import { signal, computed, effect, effectScope, startBatch, endBatch } from '../../node_modules/alien-signals/esm/index.mjs'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (hash, value) => (Math.imul(hash, 31) + value) | 0

export function run(input) {
  const next = mulberry32(input.seed)
  const int = (n) => Math.floor(next() * n)
  const value = () => (int(1000) + 16 * input.salt) | 0
  const width = input.width
  let computes = 0
  let runs = 0
  let cleanups = 0
  let sink = 0
  const sources = []
  for (let i = 0; i < width; i++) sources.push(signal(value()))
  let layer = sources
  for (let depth = 0; depth < input.layers; depth++) {
    const below = layer
    layer = []
    for (let i = 0; i < width; i++) {
      const a = below[i]
      const b = below[int(width)]
      const c = below[int(width)]
      const kind = int(4)
      layer.push(computed(() => {
        computes++
        const x = a()
        if (kind === 0) return ((x & 1) === 1 ? x + b() : x - c()) | 0
        if (kind === 1) return (x + b() + c()) | 0
        if (kind === 2) return x & 15
        return (x + 1) | 0
      }))
    }
  }
  const top = layer
  const watch = (nested) => {
    const a = top[int(width)]
    const b = top[int(width)]
    const c = sources[int(width)]
    effect(() => {
      runs++
      sink = mix(sink, (a() + b()) | 0)
      if (nested) effect(() => { runs++; sink = mix(sink, c()) })
      return () => { cleanups++ }
    })
  }
  const group = () => effectScope(() => {
    for (let i = 0; i < input.effects; i++) watch(i % 4 === 3)
  })
  const scopes = []
  for (let i = 0; i < input.scopes; i++) scopes.push(group())
  const out = []
  for (let step = 0; step < input.steps; step++) {
    startBatch()
    for (let i = 0; i < input.writes; i++) sources[int(width)](value())
    endBatch()
    sources[int(width)](value())
    if (input.churn > 0 && scopes.length > 0 && step % input.churn === input.churn - 1) {
      const index = int(scopes.length)
      scopes[index]()
      scopes[index] = group()
    }
    if (input.detail) out.push([sink, computes, runs, cleanups])
  }
  let values = 0
  for (const read of top) values = mix(values, read())
  for (const dispose of scopes) dispose()
  sources[0](value())
  out.push([sink, computes, runs, cleanups, values])
  return out
}
