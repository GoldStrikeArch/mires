// layout.ts for flat graphs: copies the caller's graph, runs the passes and writes the result back.

open Label

type nodeLabel = {
  width: float,
  height: float,
  mutable x: float,
  mutable y: float,
  mutable rank: int,
  mutable order: int,
}

type edgeLabel = {
  weight: int,
  minlen: option<int>,
  width: option<float>,
  height: option<float>,
  labelpos: option<side>,
  mutable points: option<array<point>>,
  mutable x: option<float>,
  mutable y: option<float>,
}

type result = {graph: layoutGraph, rawNodes: Map.t<string, node>}

type graphLabel = {
  rankdir: string,
  nodesep: float,
  ranksep: float,
  marginx: float,
  marginy: float,
  mutable width: float,
  mutable height: float,
  /** The last layout of this graph, which the original keeps in a weak map. */
  mutable previous: option<result>,
}

type inputGraph = Graph.t<graphLabel, nodeLabel, edgeLabel>

type options = {corePath: option<array<string>>, constraints: array<Order.constraint_>}

let isEmpty = array => array->Array.length === 0

/** `edgesep`, `rankalign` and `align` keep dagre's defaults. */
let buildLayoutGraph = (input: inputGraph): layoutGraph => {
  let {rankdir, nodesep, ranksep, marginx, marginy} = input.label
  let g = Graph.make(
    ~multigraph=true,
    ~compound=true,
    ~defaultNodeLabel=Graph.noDefault,
    {
      Label.rankdir,
      rankalign: Middle,
      align: None,
      nodesep,
      edgesep: 20.,
      ranksep,
      marginx,
      marginy,
      dummyChains: [],
      nestingRoot: "",
      nodeRankFactor: 1,
      maxRank: 0,
      width: 0.,
      height: 0.,
    },
  )
  input
  ->Graph.nodes
  ->Array.forEach(v => {
    let {width, height}: nodeLabel = input->Graph.node(v)
    g->Graph.setNode(v, Label.node(width, height))
    switch input->Graph.parent(v) {
    | Some(parent) => g->Graph.setParent(v, parent)
    | None => ()
    }
  })
  input
  ->Graph.edges
  ->Array.forEach(e => {
    let {weight, minlen, width, height, labelpos}: edgeLabel = input->Graph.label(e)
    g->Graph.setEdge(
      e.v,
      e.w,
      e.name,
      Label.edge(weight, ~minlen?, ~width?, ~height?, ~labelpos?),
    )
  })
  g
}

let makeSpaceForEdgeLabels = (g: layoutGraph) => {
  let graph = g.label
  graph.ranksep = graph.ranksep /. 2.
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    edge.minlen = edge.minlen * 2
    if edge.labelpos !== Center {
      if graph.rankdir === "TB" || graph.rankdir === "BT" {
        edge.width = edge.width +. edge.labeloffset
      } else {
        edge.height = edge.height +. edge.labeloffset
      }
    }
  })
}

/** A node at the rank of each edge label, so that the rank is not removed as empty. */
let injectEdgeLabelProxies = (g: layoutGraph) =>
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    if edge.width !== 0. && edge.height !== 0. {
      let vRank = g->Graph.node(e.v)->rank
      let wRank = g->Graph.node(e.w)->rank
      let rank = (wRank - vRank) / 2 + vRank
      g->Util.addDummyNode(EdgeProxy, Label.node(0., 0., ~rank, ~e), "_ep")->ignore
    }
  })

let assignRankMinMax = (g: layoutGraph) => {
  g
  ->Graph.nodes
  ->Array.forEach(v =>
    if (g->Graph.node(v)).borderTop->Option.isSome {
      Util.outOfScope("clusters")
    }
  )
  g.label.maxRank = 0
}

let removeEdgeLabelProxies = (g: layoutGraph) =>
  g
  ->Graph.nodes
  ->Array.forEach(v =>
    switch g->Graph.node(v) {
    | {dummy: Some(EdgeProxy), e: Some(e), rank} =>
      (g->Graph.label(e)).labelRank = rank
      g->Graph.removeNode(v)
    | _ => ()
    }
  )

// parent-dummy-chains.ts. The walk only finds clusters to put the dummies in; a flat graph has
// none, so every path is empty.

type interval = {low: int, lim: int}

let parentDummyChains = (g: layoutGraph) => {
  let postorder = Map.make()
  let lim = ref(0)
  let rec number = v => {
    let low = lim.contents
    g->Graph.children(v)->Array.forEach(number)
    postorder->Map.set(v, {low, lim: lim.contents})
    lim := lim.contents + 1
  }
  g->Graph.children(Graph.root)->Array.forEach(number)
  let findPath = (v, w) => {
    let vNumbers = postorder->Graph.find(v)
    let wNumbers = postorder->Graph.find(w)
    let low = Math.Int.min(vNumbers.low, wNumbers.low)
    let lim = Math.Int.max(vNumbers.lim, wNumbers.lim)
    let vPath = []
    let wPath = []
    let rec climb = v => {
      let parent = g->Graph.parent(v)
      vPath->Array.push(parent)
      switch parent {
      | Some(p) =>
        let numbers = postorder->Graph.find(p)
        numbers.low > low || lim > numbers.lim ? climb(p) : parent
      | None => None
      }
    }
    let common = climb(v)
    let rec descend = w => {
      let parent = g->Graph.parent(w)
      if parent !== common {
        wPath->Array.push(parent)
        switch parent {
        | Some(p) => descend(p)
        | None => ()
        }
      }
    }
    descend(w)
    wPath->Array.reverse
    vPath->Array.concat(wPath)
  }
  g.label.dummyChains->Array.forEach(first => {
    let {v, w} = (g->Graph.node(first)).edgeObj->Option.getUnsafe
    let path = findPath(v, w)
    let current = ref(first)
    while current.contents !== w {
      let node = g->Graph.node(current.contents)
      path->Array.forEach(parent =>
        if parent->Option.isSome && node.rank->Option.isSome {
          Util.outOfScope("clusters")
        }
      )
      current := g->Graph.successors(current.contents)->Array.getUnsafe(0)
    }
  })
}

let addBorderSegments = (g: layoutGraph) => {
  let rec visit = v => {
    let children = g->Graph.children(v)
    let node = g->Graph.node(v)
    children->Array.forEach(visit)
    if node.minRank->Option.isSome {
      Util.outOfScope("clusters")
    }
  }
  g->Graph.children(Graph.root)->Array.forEach(visit)
}

let removeSelfEdges = (g: layoutGraph) =>
  g
  ->Graph.edges
  ->Array.forEach(e =>
    if e.v === e.w {
      let node = g->Graph.node(e.v)
      let selfEdges = switch node.selfEdges {
      | Some(selfEdges) => selfEdges
      | None =>
        let selfEdges = []
        node.selfEdges = Some(selfEdges)
        selfEdges
      }
      selfEdges->Array.push({self: e, label: g->Graph.label(e)})
      g->Graph.removeEdge(e)
    }
  )

let hasSevenPoints = (label: edge) =>
  switch label.points {
  | Some(points) => points->Array.length === 7
  | None => false
  }

/** The points of a self edge around (x, y). */
let selfEdgePoints = (x, y, dx, dy): array<point> => [
  {x: x +. dx, y: y -. dy},
  {x: x +. dx, y: y -. dy},
  {x, y},
  {x: x -. dx, y: y +. dy},
  {x: x -. dx, y: y +. dy},
  {x, y},
  {x, y},
]

let insertSelfEdges = (g: layoutGraph) =>
  Util.buildLayerMatrix(g)->Array.forEach(layer => {
    let orderShift = ref(0)
    layer->Array.forEachWithIndex((v, i) => {
      let node = g->Graph.node(v)
      if node.rank->Option.isNone {
        node.rank = Some(0)
      }
      node.order = i + orderShift.contents
      switch node.selfEdges {
      | Some(selfEdges) =>
        selfEdges->Array.forEach(({self, label}) => {
          orderShift := orderShift.contents + 1
          let dummy = Label.node(
            label.width,
            label.height,
            ~rank=node->rank,
            ~order=i + orderShift.contents,
            ~e=self,
            ~edgeLabel=label,
          )
          g->Util.addDummyNode(SelfEdge, dummy, "_se")->ignore
          if !hasSevenPoints(label) {
            label.points = Some(selfEdgePoints(0., 0., 0., 10.))
          }
        })
      | None => ()
      }
      node.selfEdges = None
    })
  })

let positionSelfEdges = (g: layoutGraph) => {
  let valid = (x, default) => Float.isFinite(x) ? x : default
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    switch node {
    | {dummy: Some(SelfEdge), e: Some(e), edgeLabel: Some(label)} =>
      let selfNode = g->Graph.node(e.v)
      let x = valid(node.x, valid(selfNode.x, 0.))
      let y = valid(node.y, valid(selfNode.y, 0.))
      let dx = valid(selfNode.width, 0.) /. 2.
      let dy = valid(selfNode.height, 0.) /. 2.
      label.points = Some(selfEdgePoints(x, y, dx, dy))
      label.x = Some(x)
      label.y = Some(y)
      g->Graph.setEdge(e.v, e.w, e.name, label)
      g->Graph.removeNode(v)
    | {selfEdges: Some(selfEdges)} =>
      selfEdges->Array.forEach(({label}) =>
        if !hasSevenPoints(label) {
          let dx = valid(node.width, 0.) /. 2.
          let dy = valid(node.height, 0.) /. 2.
          label.points = Some(selfEdgePoints(valid(node.x, 0.), valid(node.y, 0.), dx, dy))
        }
      )
    | _ => ()
    }
  })
}

/** The deep copy that a later dynamic layout would read (`JSON.parse(JSON.stringify(nodes))`). */
let snapshot = (g: layoutGraph) => {
  let copyEdgeObj = ({v, w, name}: Graph.edge): Graph.edge => {v, w, name}
  let copyEdge = (edge: edge) => {
    ...edge,
    points: edge.points->Option.map(points =>
      points->Array.map(({x, y}): point => {x, y})
    ),
  }
  let rawNodes = Map.make()
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    rawNodes->Map.set(
      v,
      {
        ...node,
        edgeLabel: node.edgeLabel->Option.map(copyEdge),
        edgeObj: node.edgeObj->Option.map(copyEdgeObj),
        e: node.e->Option.map(copyEdgeObj),
        selfEdges: node.selfEdges->Option.map(selfEdges =>
          selfEdges->Array.map(({self, label}) => {
            self: copyEdgeObj(self),
            label: copyEdge(label),
          })
        ),
      },
    )
  })
  rawNodes
}

let removeBorderNodes = (g: layoutGraph) => {
  g
  ->Graph.nodes
  ->Array.forEach(v =>
    if !(g->Graph.children(v)->isEmpty) {
      Util.outOfScope("clusters")
    }
  )
  g
  ->Graph.nodes
  ->Array.forEach(v =>
    if (g->Graph.node(v)).dummy === Some(Border) {
      g->Graph.removeNode(v)
    }
  )
}

let fixupEdgeLabelCoords = (g: layoutGraph) =>
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    switch edge.x {
    | Some(x) =>
      switch edge.labelpos {
      | Left =>
        edge.width = edge.width -. edge.labeloffset
        edge.x = Some(x -. (edge.width /. 2. +. edge.labeloffset))
      | Right =>
        edge.width = edge.width -. edge.labeloffset
        edge.x = Some(x +. (edge.width /. 2. +. edge.labeloffset))
      | Center => ()
      }
    | None => ()
    }
  })

/** Moves the drawing to the margins and measures it. */
let translateGraph = (g: layoutGraph) => {
  let minX = ref(infinity)
  let maxX = ref(0.)
  let minY = ref(infinity)
  let maxY = ref(0.)
  let extend = (x, y, width, height) => {
    minX := Math.min(minX.contents, x -. width /. 2.)
    maxX := Math.max(maxX.contents, x +. width /. 2.)
    minY := Math.min(minY.contents, y -. height /. 2.)
    maxY := Math.max(maxY.contents, y +. height /. 2.)
  }
  let graph = g.label
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    extend(node.x, node.y, node.width, node.height)
  })
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    switch (edge.x, edge.y) {
    | (Some(x), Some(y)) => extend(x, y, edge.width, edge.height)
    | _ => ()
    }
  })
  let minX = minX.contents -. graph.marginx
  let minY = minY.contents -. graph.marginy
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    node.x = node.x -. minX
    node.y = node.y -. minY
  })
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    edge.points
    ->Option.getUnsafe
    ->Array.forEach(p => {
      p.x = p.x -. minX
      p.y = p.y -. minY
    })
    switch edge.x {
    | Some(x) => edge.x = Some(x -. minX)
    | None => ()
    }
    switch edge.y {
    | Some(y) => edge.y = Some(y -. minY)
    | None => ()
    }
  })
  graph.width = maxX.contents -. minX +. graph.marginx
  graph.height = maxY.contents -. minY +. graph.marginy
}

let assignNodeIntersects = (g: layoutGraph) =>
  g
  ->Graph.edges
  ->Array.forEach(e =>
    if e.v !== e.w {
      let edge = g->Graph.label(e)
      let nodeV = g->Graph.node(e.v)
      let nodeW = g->Graph.node(e.w)
      let intersect = (points, first, last) => {
        points->Array.unshift(Util.intersectRect(nodeV, first))
        points->Array.push(Util.intersectRect(nodeW, last))
      }
      switch edge.points {
      | Some(points) =>
        let last = points->Array.getUnsafe(points->Array.length - 1)
        intersect(points, points->Array.getUnsafe(0), last)
      | None =>
        let points = []
        edge.points = Some(points)
        intersect(points, {x: nodeW.x, y: nodeW.y}, {x: nodeV.x, y: nodeV.y})
      }
    }
  )

let reversePointsForReversedEdges = (g: layoutGraph) =>
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    if edge.reversed {
      edge.points->Option.getUnsafe->Array.reverse
    }
  })

let runLayout = (g: layoutGraph, {corePath, constraints}): result => {
  makeSpaceForEdgeLabels(g)
  removeSelfEdges(g)
  Acyclic.run(g)
  NestingGraph.run(g)
  Rank.networkSimplex(Util.asNonCompoundGraph(g))
  injectEdgeLabelProxies(g)
  Util.removeEmptyRanks(g)
  NestingGraph.cleanup(g)
  Util.normalizeRanks(g)
  assignRankMinMax(g)
  removeEdgeLabelProxies(g)
  Normalize.run(g)
  parentDummyChains(g)
  addBorderSegments(g)
  Order.run(g, constraints, None)
  insertSelfEdges(g)
  CoordinateSystem.adjust(g)
  Position.run(g, corePath)
  positionSelfEdges(g)
  let rawNodes = snapshot(g)
  removeBorderNodes(g)
  Normalize.undo(g)
  fixupEdgeLabelCoords(g)
  CoordinateSystem.undo(g)
  translateGraph(g)
  assignNodeIntersects(g)
  reversePointsForReversedEdges(g)
  Acyclic.undo(g)
  {graph: g, rawNodes}
}

let updateInputGraph = (input: inputGraph, g: layoutGraph) => {
  input
  ->Graph.nodes
  ->Array.forEach(v => {
    let label = input->Graph.node(v)
    let node = g->Graph.node(v)
    label.x = node.x
    label.y = node.y
    label.order = node.order
    label.rank = node->rank
    if !(g->Graph.children(v)->isEmpty) {
      Util.outOfScope("clusters")
    }
  })
  input
  ->Graph.edges
  ->Array.forEach(e => {
    let label = input->Graph.label(e)
    let edge = g->Graph.label(e)
    label.points = edge.points
    if edge.x->Option.isSome {
      label.x = edge.x
      label.y = edge.y
    }
  })
  input.label.width = g.label.width
  input.label.height = g.label.height
}

/** `recursiveClusterLayout` without clusters: no edge is set aside. */
let layout = (input: inputGraph, options) => {
  let clusters =
    input->Graph.nodes->Array.filter(v => !(input->Graph.children(v)->isEmpty))
  if !(clusters->isEmpty) {
    Util.outOfScope("clusters")
  }
  let isolated = Set.make()
  input
  ->Graph.edges
  ->Array.forEach(e =>
    if isolated->Set.has(e.v) || isolated->Set.has(e.w) {
      Util.outOfScope("clusters")
    }
  )
  let g = buildLayoutGraph(input)
  input.label.previous = Some(runLayout(g, options))
  updateInputGraph(input, g)
}
