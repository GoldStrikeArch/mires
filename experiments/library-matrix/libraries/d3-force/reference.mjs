import { forceSimulation, forceManyBody, forceLink, forceCollide, forceCenter, forceX, forceY } from '../../node_modules/d3-force/matrix-entry.mjs'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}

export function run(input) {
  const next = mulberry32(input.seed)
  const int = (n) => Math.floor(next() * n)
  const count = input.nodes
  const nodes = []
  for (let i = 0; i < count; i++) {
    const x = next() * input.world + input.salt
    const y = next() * input.world + input.salt
    nodes.push(input.coincident > 0 && i % input.coincident === 1 ? { x: nodes[i - 1].x, y: nodes[i - 1].y } : { x, y })
  }
  const links = []
  if (count > 0) for (let i = 0; i < input.links; i++) links.push({ source: int(count), target: int(count) })
  const simulation = forceSimulation(nodes).stop().alphaDecay(input.alphaDecay).velocityDecay(input.velocityDecay)
  const charge = forceManyBody().strength(input.charge).theta(input.theta)
  if (input.distanceMax > 0) charge.distanceMax(input.distanceMax)
  simulation.force('charge', charge)
  if (input.links > 0) simulation.force('link', forceLink(links).distance(input.distance).iterations(input.linkIterations))
  if (input.radius > 0) simulation.force('collide', forceCollide(input.radius).iterations(input.collideIterations))
  if (input.gravity > 0) {
    simulation.force('x', forceX(input.salt).strength(input.gravity))
    simulation.force('y', forceY(input.salt).strength(input.gravity))
  }
  if (input.center) simulation.force('center', forceCenter(input.salt, input.salt))
  simulation.tick(input.ticks)
  const out = [simulation.alpha()]
  for (const node of nodes) out.push(node.x, node.y, node.vx, node.vy)
  return out
}
