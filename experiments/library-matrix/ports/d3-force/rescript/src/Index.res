// Entry of the ReScript port: the seeded program of libraries/d3-force/reference.mjs. The input
// record is the corpus object itself; the result is a JS array of numbers.

open Quadtree

type input = {
  seed: int,
  salt: float,
  nodes: int,
  links: int,
  world: float,
  coincident: int,
  ticks: int,
  alphaDecay: float,
  velocityDecay: float,
  charge: float,
  theta: float,
  distanceMax: float,
  distance: float,
  linkIterations: int,
  radius: float,
  collideIterations: int,
  gravity: float,
  center: bool,
}

let run = (input: input) => {
  let next = Random.mulberry32(input.seed)
  let int = n => Math.floor(next() *. n->Int.toFloat)->Float.toInt
  let count = input.nodes
  let nodes: array<node> = []
  for i in 0 to count - 1 {
    let x = next() *. input.world +. input.salt
    let y = next() *. input.world +. input.salt
    nodes->Array.push(
      if input.coincident > 0 && mod(i, input.coincident) == 1 {
        let {x, y} = nodes->Array.getUnsafe(i - 1)
        {index: 0, x, y, vx: nan, vy: nan}
      } else {
        {index: 0, x, y, vx: nan, vy: nan}
      },
    )
  }
  let links = []
  if count > 0 {
    for _ in 1 to input.links {
      let sourceId = int(count)
      let targetId = int(count)
      links->Array.push({Forces.sourceId, targetId})
    }
  }
  let simulation = Simulation.make(
    nodes,
    ~alphaDecay=input.alphaDecay,
    ~velocityDecay=input.velocityDecay,
  )
  simulation->Simulation.force(
    "charge",
    Forces.manyBody(
      ~strength=input.charge,
      ~theta=input.theta,
      ~distanceMax=?input.distanceMax > 0. ? Some(input.distanceMax) : None,
    ),
  )
  if input.links > 0 {
    simulation->Simulation.force(
      "link",
      Forces.link(links, ~distance=input.distance, ~iterations=input.linkIterations),
    )
  }
  if input.radius > 0. {
    simulation->Simulation.force(
      "collide",
      Forces.collide(~radius=input.radius, ~iterations=input.collideIterations),
    )
  }
  if input.gravity > 0. {
    simulation->Simulation.force("x", Forces.x(input.salt, ~strength=input.gravity))
    simulation->Simulation.force("y", Forces.y(input.salt, ~strength=input.gravity))
  }
  if input.center {
    simulation->Simulation.force("center", Forces.center(input.salt, input.salt))
  }
  simulation->Simulation.tick(input.ticks)
  let out = [simulation.alpha]
  nodes->Array.forEach(node => out->Array.pushMany([node.x, node.y, node.vx, node.vy]))
  out
}
