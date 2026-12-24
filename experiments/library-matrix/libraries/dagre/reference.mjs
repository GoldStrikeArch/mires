// Seeded flow charts laid out by dagre: a mostly acyclic graph with a few back edges, parallel
// edges, self loops and edge labels, as diagram editors feed it.
import { Graph, layout } from '../../node_modules/@dagrejs/dagre/dist/dagre.esm.js'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0

const build = (input, seed) => {
  const shape = mulberry32(seed)
  const int = (n) => Math.floor(shape() * n)
  const size = mulberry32(seed + input.salt)
  const graph = new Graph({ multigraph: true })
  graph.setGraph({ rankdir: input.rankdir, nodesep: input.nodesep, ranksep: input.ranksep, marginx: 8, marginy: 8 })
  for (let i = 0; i < input.nodes; i++) {
    graph.setNode('n' + i, { width: 40 + Math.floor(size() * 160), height: 24 + Math.floor(size() * 40) })
  }
  const label = () => (int(100) < input.labels
    ? { width: 20 + Math.floor(size() * 60), height: 14, minlen: 1 + int(2), weight: 1 + int(3), labelpos: 'lcr'[int(3)] }
    : { weight: 1 + int(2) })
  for (let i = 1; i < input.nodes; i++) {
    const parents = int(100) < input.dense ? 2 : 1
    for (let k = 0; k < parents; k++) graph.setEdge('n' + Math.max(0, i - 1 - int(input.window)), 'n' + i, label(), 'e' + k)
    const odd = int(100)
    if (odd < 3) graph.setEdge('n' + i, 'n' + int(i), label(), 'back')
    else if (odd < 5) graph.setEdge('n' + i, 'n' + i, label(), 'self')
  }
  return graph
}

export function run(input) {
  const out = []
  for (let g = 0; g < input.graphs; g++) {
    const graph = build(input, input.seed + g)
    layout(graph, { useDynamic: false })
    const { width, height } = graph.graph()
    let hash = 0
    let points = 0
    let sumX = 0
    let sumY = 0
    const nodes = []
    for (const v of graph.nodes()) {
      const { x, y, rank, order } = graph.node(v)
      hash = mix(mix(mix(mix(hash, x * 64), y * 64), rank), order)
      if (input.detail) nodes.push([v, x, y, rank, order])
    }
    const edges = []
    for (const e of graph.edges()) {
      const edge = graph.edge(e)
      points += edge.points.length
      for (const p of edge.points) {
        sumX += p.x
        sumY += p.y
        hash = mix(mix(hash, p.x * 64), p.y * 64)
      }
      if (input.detail) edges.push([e.v, e.w, e.name, 'x' in edge ? [edge.x, edge.y] : [], edge.points.map((p) => [p.x, p.y])])
    }
    const result = [graph.nodeCount(), graph.edgeCount(), points, width, height, sumX, sumY, hash]
    if (input.detail) result.push(nodes, edges)
    out.push(result)
  }
  return out
}
