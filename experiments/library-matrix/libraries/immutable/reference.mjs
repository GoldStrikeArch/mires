import { Map, List } from '../../node_modules/immutable/dist/immutable.es.js'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (hash, value) => (Math.imul(hash, 31) + value) | 0

function textHash(text) {
  let hash = 0
  for (let i = 0; i < text.length; i++) hash = mix(hash, text.charCodeAt(i))
  return hash
}

function runMap(input, key, keyHash, next, int, out) {
  let map = Map()
  const versions = []
  let found = 0
  for (let i = 0; i < input.mapOps; i++) {
    const r = next()
    if (r < 0.6) map = map.set(key(int(input.keys)), i)
    else if (r < 0.8) map = map.delete(key(int(input.keys)))
    else if (r < 0.95) found = mix(found, map.get(key(int(input.keys)), -1))
    else if (r < 0.99) map = map.update(key(int(input.keys)), 0, (value) => (value + 1) | 0)
    else map = map.withMutations((draft) => {
      for (let j = 0; j < 32; j++) {
        if (j % 4 === 3) draft.delete(key(int(input.keys)))
        else draft.set(key(int(input.keys)), i + j)
      }
    })
    if (input.keep > 0 && i % input.keep === 0) versions.push(map)
    if (input.detail) out.push([map.size, found])
  }
  versions.push(map)
  for (const version of versions) {
    let hits = 0
    for (let j = 0; j < 16; j++) if (version.has(key(int(input.keys)))) hits++
    out.push([version.size, hits])
  }
  let order = 0
  map.forEach((value, k) => { order = mix(mix(order, keyHash(k)), value) })
  out.push([map.size, found, order])
}

function runList(input, next, int, out) {
  let list = List()
  const versions = []
  let found = 0
  for (let i = 0; i < input.listOps; i++) {
    const r = next()
    if (r < 0.5) list = list.push((i + input.salt) | 0)
    else if (r < 0.75) { if (list.size > 0) list = list.set(int(list.size), (i - input.salt) | 0) }
    else if (r < 0.9) found = mix(found, list.size > 0 ? list.get(int(list.size)) : -1)
    else if (r < 0.94) list = list.pop()
    else if (r < 0.97) list = list.unshift((-i - input.salt) | 0)
    else if (r < 0.99) list = list.shift()
    else if (r < 0.995) list = list.slice(int(3), list.size - int(3))
    else list = list.withMutations((draft) => { for (let j = 0; j < 32; j++) draft.push((i + j) | 0) })
    if (input.keep > 0 && i % input.keep === 0) versions.push(list)
    if (input.detail) out.push([list.size, found])
  }
  versions.push(list)
  for (const version of versions) {
    let sample = 0
    for (let j = 0; j < 16; j++) sample = mix(sample, version.size > 0 ? version.get(int(version.size)) : -1)
    out.push([version.size, sample])
  }
  let order = 0
  list.forEach((value) => { order = mix(order, value) })
  out.push([list.size, found, order])
}

export function run(input) {
  const next = mulberry32(input.seed)
  const int = (n) => Math.floor(next() * n)
  const out = []
  if (input.keyStyle === 'int') runMap(input, (n) => Math.imul(n, input.stride) + input.salt | 0, (k) => k, next, int, out)
  else if (input.keyStyle === 'collide') {
    // Every key has the same length and the same hash: "Aa" and "BB" hash alike.
    runMap(input, (n) => {
      let text = 's' + input.salt + '-'
      for (let bit = 0; bit < 8; bit++) text += (n >> bit) & 1 ? 'BB' : 'Aa'
      return text
    }, textHash, next, int, out)
  } else runMap(input, (n) => 'k' + (n + input.salt), textHash, next, int, out)
  runList(input, next, int, out)
  return out
}
