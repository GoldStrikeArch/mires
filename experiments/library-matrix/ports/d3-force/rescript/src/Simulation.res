// simulation.js of d3-force 3.0.1, without its timer and events: `alpha`, the named forces in
// insertion order, and `tick`.

open Quadtree
open Forces

type t = {
  nodes: array<node>,
  mutable alpha: float,
  alphaTarget: float,
  alphaDecay: float,
  velocityDecay: float,
  forces: Map.t<string, force>,
  random: Random.t,
}

/** `forceSimulation(nodes).alphaDecay(alphaDecay).velocityDecay(velocityDecay)` */
let make = (nodes, ~alphaDecay, ~velocityDecay) => {
  nodes->Array.forEachWithIndex((node: node, i) => {
    node.index = i
    if Float.isNaN(node.vx) || Float.isNaN(node.vy) {
      node.vx = 0.
      node.vy = 0.
    }
  })
  {
    nodes,
    alpha: 1.,
    alphaTarget: 0.,
    alphaDecay,
    velocityDecay: 1. -. velocityDecay,
    forces: Map.make(),
    random: Random.lcg(),
  }
}

let force = (simulation, name, force) => {
  force.initialize(simulation.nodes, simulation.random)
  simulation.forces->Map.set(name, force)
}

let tick = (simulation, iterations) => {
  let {nodes, velocityDecay} = simulation
  for _ in 1 to iterations {
    simulation.alpha =
      simulation.alpha +. (simulation.alphaTarget -. simulation.alpha) *. simulation.alphaDecay
    simulation.forces->Map.forEach(force => force.apply(simulation.alpha))
    for i in 0 to nodes->Array.length - 1 {
      let node = nodes->Array.getUnsafe(i)
      node.vx = node.vx *. velocityDecay
      node.x = node.x +. node.vx
      node.vy = node.vy *. velocityDecay
      node.y = node.y +. node.vy
    }
  }
}
