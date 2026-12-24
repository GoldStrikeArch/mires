import { execFileSync } from 'node:child_process'
import { writeFileSync, mkdirSync } from 'node:fs'
import { loadavg } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { compare, sample } from './measure.mjs'

const here = dirname(fileURLToPath(import.meta.url))
const mires = resolve(process.env.MIRES_ROOT ?? join(here, '../../..'))
const output = join(mires, 'build/library-matrix/crates')
const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (hash, value) => (Math.imul(hash, 31) + value) | 0
const rounded = (value) => { const v = value * 8; return Math.sign(v) * Math.round(Math.abs(v)) }

const lanes = {
  rstar: { npm: 'rbush', sizes: [2000, 20000, 100000], js: async () => {
    const { default: RBush } = await import('rbush')
    return (size) => {
      const random = mulberry32(2)
      const box = (extra) => {
        const minX = random() * 1e4, minY = random() * 1e4
        return { minX, minY, maxX: minX + random() * 20 + extra, maxY: minY + random() * 20 + extra }
      }
      const tree = new RBush()
      tree.load(Array.from({ length: size }, () => box(0)))
      for (let i = 0; i < Math.floor(size / 5); i++) tree.insert(box(0))
      let hits = 0
      for (let i = 0; i < Math.floor(size / 10); i++) hits = mix(hits, tree.search(box(200)).length)
      return hits
    }
  } },
  yrs: { npm: 'yjs', sizes: [600, 3000, 12000], js: async () => {
    const Y = await import('yjs')
    return (size) => {
      const random = mulberry32(1)
      const int = (n) => Math.floor(random() * n)
      const docs = [1, 2, 3].map((id) => { const doc = new Y.Doc(); doc.clientID = id; return doc })
      const texts = docs.map((doc) => doc.getText('t'))
      for (let round = 0; round < 10; round++) {
        for (const text of texts) for (let i = 0; i < Math.floor(size / 30); i++) {
          const { length } = text
          if (length > 20 && random() < 0.25) {
            const at = int(length - 5)
            text.delete(at, 1 + int(4))
          } else {
            const at = int(length + 1)
            text.insert(at, String.fromCharCode(97 + int(26)))
          }
        }
        for (const from of docs) for (const to of docs) if (from !== to) Y.applyUpdate(to, Y.encodeStateAsUpdate(from, Y.encodeStateVector(to)))
      }
      const text = texts[0].toString()
      let hash = 0
      for (let i = 0; i < text.length; i++) hash = mix(hash, text.charCodeAt(i))
      return hash
    }
  } },
  dagre: { npm: '@dagrejs/dagre', sizes: [30, 150, 400], js: async () => {
    const { default: dagre } = await import('@dagrejs/dagre')
    return (size) => {
      const random = mulberry32(5)
      const int = (n) => Math.floor(random() * n)
      const graph = new dagre.graphlib.Graph()
      graph.setGraph({})
      graph.setDefaultEdgeLabel(() => ({}))
      for (let i = 0; i < size; i++) graph.setNode(`n${i}`, { width: Math.floor(50 + random() * 100), height: 30 })
      for (let i = 1; i < size; i++) {
        graph.setEdge(`n${int(i)}`, `n${i}`)
        if (random() < 0.4) graph.setEdge(`n${int(i)}`, `n${i}`)
      }
      dagre.layout(graph)
      let hash = 0
      for (let i = 0; i < size; i++) { const node = graph.node(`n${i}`); hash = mix(mix(hash, rounded(node.x)), rounded(node.y)) }
      return hash
    }
  } },
  fjadra: { npm: 'd3-force', sizes: [300, 2000, 8000], js: async () => {
    const d3 = await import('d3-force')
    return (size) => {
      const random = mulberry32(6)
      const int = (n) => Math.floor(random() * n)
      const nodes = Array.from({ length: size }, () => ({}))
      const links = Array.from({ length: Math.floor(size * 3 / 2) }, () => ({ source: int(size), target: int(size) }))
      d3.forceSimulation(nodes).force('charge', d3.forceManyBody()).force('link', d3.forceLink(links)).force('collide', d3.forceCollide(4)).stop().tick(30)
      return nodes.reduce((hash, node) => mix(mix(hash, rounded(node.x)), rounded(node.y)), 0)
    }
  } },
  imbl: { npm: 'immutable', sizes: [5000, 50000, 200000], js: async () => {
    const { Map, List } = await import('immutable')
    return (size) => {
      const random = mulberry32(9)
      const int = (n) => Math.floor(random() * n)
      const keys = Math.floor(size * 3 / 5)
      let map = Map(), list = List()
      for (let i = 0; i < size; i++) {
        map = map.set(`k${int(keys)}`, i)
        list = list.push(i)
        if (i % 3 === 0) map = map.delete(`k${int(keys)}`)
        const at = int(list.size)
        list = list.set(at, i)
      }
      return list.reduce(mix, map.size)
    }
  } },
}

const env = { ...process.env }
delete env.CARGO_INCREMENTAL
const run = (command, args) => execFileSync(command, args, { env, stdio: ['ignore', 'pipe', 'inherit'], encoding: 'utf8' })

function measure(lane, size, kind) {
  const text = kind === 'native'
    ? run(join(output, lane, 'native/release', 'lane-' + lane), [String(size)])
    : run(process.execPath, [fileURLToPath(import.meta.url), 'sample', lane, kind, String(size)])
  return JSON.parse(text)
}

const [command, ...names] = process.argv.slice(2)
const chosen = command === 'sample' ? [names[0]] : names.length ? names : Object.keys(lanes)
for (const lane of chosen) {
  if (!Object.hasOwn(lanes, lane)) throw Error('Unknown crate lane: ' + lane)
}
if (command === 'build') {
  for (const lane of chosen) {
    const manifest = join(here, lane, 'Cargo.toml')
    const dir = join(output, lane)
    mkdirSync(dir, { recursive: true })
    run('cargo', ['build', '--locked', '--release', '--quiet', '--bins', '--manifest-path', manifest, '--target-dir', join(dir, 'native')])
    run(join(mires, 'target/release/cargo-mires'), ['build', '--manifest-path', manifest, '--lib', '--profile', 'release-speed', '--panic', 'abort',
      '--mires-root', mires, '--out-dir', join(dir, 'dist'), '--target-dir', join(dir, 'mires')])
    console.log(`built ${lane}`)
  }
} else if (command === 'sample') {
  const [lane, kind, size] = names
  if (!['npm', 'mires'].includes(kind) || !lanes[lane].sizes.includes(Number(size))) throw Error('Invalid sample arguments')
  const work = kind === 'npm' ? await lanes[lane].js()
    : (await import(pathToFileURL(join(output, lane, 'dist', 'lane_' + lane + '.mjs')))).bench
  console.log(JSON.stringify(sample(work, Number(size))))
} else if (command === 'time') {
  mkdirSync(output, { recursive: true })
  const rows = []
  for (const lane of chosen) for (const size of lanes[lane].sizes) {
    const row = { lane, npm: lanes[lane].npm, size, load: loadavg()[0] }
    try {
      Object.assign(row, compare(kind => measure(lane, size, kind)))
    } catch (error) {
      row.error = error.message
      process.exitCode = 1
    }
    rows.push(row)
    console.log(JSON.stringify(row))
  }
  writeFileSync(join(output, 'timings.json'), JSON.stringify(rows, null, 1) + '\n')
} else {
  console.error('usage: node crates/run.mjs build|time [lane…]')
  process.exitCode = 2
}
