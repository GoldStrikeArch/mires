// util.ts

open Label

/** The original's tests for clusters and for an earlier layout are kept; the branches behind them
are outside the contract. */
let outOfScope = what => JsError.throwWithMessage(what ++ " are not part of this port")

/** The module's counter for generated names; every run of the program starts it again. */
let idCounter = ref(0)

let uniqueId = prefix => {
  idCounter := idCounter.contents + 1
  prefix ++ idCounter.contents->Int.toString
}

let addDummyNode = (g: layoutGraph, dummy, node: node, name) => {
  let v = ref(name)
  while g->Graph.hasNode(v.contents) {
    v := uniqueId(name)
  }
  node.dummy = Some(dummy)
  g->Graph.setNode(v.contents, node)
  v.contents
}

let maxInt = 0x7fffffff
let minInt = -0x7fffffff - 1

let minOf = (ranks: array<int>) => {
  let result = ref(maxInt)
  for i in 0 to ranks->Array.length - 1 {
    let rank = ranks->Array.getUnsafe(i)
    if rank < result.contents {
      result := rank
    }
  }
  result.contents
}

let maxOf = (ranks: array<int>) => {
  let result = ref(minInt)
  for i in 0 to ranks->Array.length - 1 {
    let rank = ranks->Array.getUnsafe(i)
    if rank > result.contents {
      result := rank
    }
  }
  result.contents
}

/** `range(start, limit, step)` */
let range = (start, limit, step) => {
  let result = []
  let i = ref(start)
  while step < 0 ? limit < i.contents : i.contents < limit {
    result->Array.push(i.contents)
    i := i.contents + step
  }
  result
}

let maxRank = (g: Graph.t<_, node, _>) =>
  maxOf(
    g
    ->Graph.nodes
    ->Array.map(v =>
      switch (g->Graph.node(v)).rank {
      | Some(rank) => rank
      | None => 0
      }
    ),
  )

/** The nodes by rank and order. */
let buildLayerMatrix = (g: Graph.t<_, node, _>): array<array<string>> => {
  let layering = range(0, maxRank(g) + 1, 1)->Array.map(_ => [])
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    switch node.rank {
    | Some(rank) => layering->Array.getUnsafe(rank)->Array.setUnsafe(node.order, v)
    | None => ()
    }
  })
  layering
}

let normalizeRanks = (g: layoutGraph) => {
  let min = minOf(
    g
    ->Graph.nodes
    ->Array.map(v =>
      switch (g->Graph.node(v)).rank {
      | Some(rank) => rank
      | None => maxInt
      }
    ),
  )
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    switch node.rank {
    | Some(rank) => node.rank = Some(rank - min)
    | None => ()
    }
  })
}

let removeEmptyRanks = (g: layoutGraph) => {
  let nodeRanks =
    g
    ->Graph.nodes
    ->Array.map(v => (g->Graph.node(v)).rank)
    ->Array.filter(rank => rank->Option.isSome)
    ->Array.map(rank => rank->Option.getUnsafe)
  let offset = minOf(nodeRanks)
  let layers = []
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let rank = g->Graph.node(v)->rank - offset
    while layers->Array.length <= rank {
      layers->Array.push(None)
    }
    switch layers->Array.getUnsafe(rank) {
    | Some(layer) => layer->Array.push(v)
    | None => layers->Array.setUnsafe(rank, Some([v]))
    }
  })
  let delta = ref(0)
  let nodeRankFactor = g.label.nodeRankFactor
  layers->Array.forEachWithIndex((layer, i) =>
    switch layer {
    | None =>
      if mod(i, nodeRankFactor) !== 0 {
        delta := delta.contents - 1
      }
    | Some(vs) =>
      if delta.contents !== 0 {
        vs->Array.forEach(v => {
          let node = g->Graph.node(v)
          node.rank = Some(node->rank + delta.contents)
        })
      }
    }
  )
}

let asNonCompoundGraph = (g: layoutGraph): layoutGraph => {
  let simplified = Graph.make(
    ~multigraph=g.multigraph,
    ~defaultNodeLabel=Graph.noDefault,
    g.label,
  )
  g
  ->Graph.nodes
  ->Array.forEach(v =>
    if g->Graph.children(v)->Array.length === 0 {
      simplified->Graph.setNode(v, g->Graph.node(v))
    }
  )
  g
  ->Graph.edges
  ->Array.forEach(e => simplified->Graph.setEdge(e.v, e.w, e.name, g->Graph.label(e)))
  simplified
}

/** The point where the line from the centre of the rectangle to the point crosses its border. */
let intersectRect = (rect: node, point: point): point => {
  let {x, y} = rect
  let dx = point.x -. x
  let dy = point.y -. y
  let w = rect.width /. 2.
  let h = rect.height /. 2.
  if dx === 0. && dy === 0. {
    JsError.throwWithMessage("Not possible to find intersection inside of the rectangle")
  }
  if dx === 0. || Math.abs(dy) *. w > Math.abs(dx) *. h {
    let h = dy < 0. ? -.h : h
    {x: x +. h *. dx /. dy, y: y +. h}
  } else {
    let w = dx < 0. ? -.w : w
    {x: x +. w, y: y +. w *. dy /. dx}
  }
}
