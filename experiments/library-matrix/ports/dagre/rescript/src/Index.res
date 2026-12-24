// Entry of the ReScript port: the seeded program of libraries/dagre/reference.mjs. The input record
// is the corpus object itself (no conversion). The result is a JS array of rows.

open Layout

type input = {
  seed: int,
  salt: int,
  graphs: int,
  nodes: int,
  window: int,
  dense: int,
  labels: int,
  rankdir: string,
  nodesep: float,
  ranksep: float,
  detail: bool,
}

/** A cell of a result row: a number, a string or an array. */
type cell
external cell: 'a => cell = "%identity"

/** A seeded generator of [0, 1). `Math.Int.imul` and `+` on `int` wrap to 32 bits. */
let mulberry32 = seed => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(
      Int.bitwiseXor(s, Int.shiftRightUnsigned(s, 15)),
      Int.bitwiseOr(1, s),
    )
    let t = Int.bitwiseXor(
      t + Math.Int.imul(Int.bitwiseXor(t, Int.shiftRightUnsigned(t, 7)), Int.bitwiseOr(61, t)),
      t,
    )
    let r = Int.bitwiseXor(t, Int.shiftRightUnsigned(t, 14))
    // the unsigned reading of r
    (r < 0 ? Int.toFloat(r) +. 4294967296. : Int.toFloat(r)) /. 4294967296.
  }
}

/** The value may be fractional; the sum is truncated to 32 bits. */
let mix = (h, value) => (Math.Int.imul(h, 31)->Int.toFloat +. value)->Float.toInt

let build = (input, seed): inputGraph => {
  let shape = mulberry32(seed)
  let int = n => Math.floor(shape() *. n->Int.toFloat)->Float.toInt
  let size = mulberry32(seed + input.salt)
  let length = n => Math.floor(size() *. n)
  let graph = Graph.make(
    ~multigraph=true,
    ~defaultNodeLabel=Graph.noDefault,
    {
      rankdir: input.rankdir,
      nodesep: input.nodesep,
      ranksep: input.ranksep,
      marginx: 8.,
      marginy: 8.,
      width: 0.,
      height: 0.,
      previous: None,
    },
  )
  let name = i => "n" ++ i->Int.toString
  for i in 0 to input.nodes - 1 {
    let width = 40. +. length(160.)
    let height = 24. +. length(40.)
    graph->Graph.setNode(name(i), {width, height, x: 0., y: 0., rank: 0, order: 0})
  }
  let label = () =>
    if int(100) < input.labels {
      let width = 20. +. length(60.)
      let minlen = 1 + int(2)
      let weight = 1 + int(3)
      let labelpos = switch int(3) {
      | 0 => Label.Left
      | 1 => Center
      | _ => Right
      }
      {
        weight,
        minlen: Some(minlen),
        width: Some(width),
        height: Some(14.),
        labelpos: Some(labelpos),
        points: None,
        x: None,
        y: None,
      }
    } else {
      {
        weight: 1 + int(2),
        minlen: None,
        width: None,
        height: None,
        labelpos: None,
        points: None,
        x: None,
        y: None,
      }
    }
  for i in 1 to input.nodes - 1 {
    let parents = int(100) < input.dense ? 2 : 1
    for k in 0 to parents - 1 {
      let parent = Math.Int.max(0, i - 1 - int(input.window))
      graph->Graph.setEdge(name(parent), name(i), Some("e" ++ k->Int.toString), label())
    }
    let odd = int(100)
    if odd < 3 {
      let target = int(i)
      graph->Graph.setEdge(name(i), name(target), Some("back"), label())
    } else if odd < 5 {
      graph->Graph.setEdge(name(i), name(i), Some("self"), label())
    }
  }
  graph
}

let runGraph = (input, index) => {
  let graph = build(input, input.seed + index)
  layout(graph, {corePath: None, constraints: []})
  let hash = ref(0)
  let points = ref(0)
  let sumX = ref(0.)
  let sumY = ref(0.)
  let nodes = []
  graph
  ->Graph.nodes
  ->Array.forEach(v => {
    let {x, y, rank, order}: nodeLabel = graph->Graph.node(v)
    hash :=
      hash.contents
      ->mix(x *. 64.)
      ->mix(y *. 64.)
      ->mix(rank->Int.toFloat)
      ->mix(order->Int.toFloat)
    if input.detail {
      nodes->Array.push([cell(v), cell(x), cell(y), cell(rank), cell(order)])
    }
  })
  let edges = []
  graph
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = graph->Graph.label(e)
    let edgePoints = edge.points->Option.getUnsafe
    points := points.contents + edgePoints->Array.length
    edgePoints->Array.forEach(p => {
      sumX := sumX.contents +. p.x
      sumY := sumY.contents +. p.y
      hash := hash.contents->mix(p.x *. 64.)->mix(p.y *. 64.)
    })
    if input.detail {
      let label = switch (edge.x, edge.y) {
      | (Some(x), Some(y)) => [x, y]
      | _ => []
      }
      edges->Array.push([
        cell(e.v),
        cell(e.w),
        cell(e.name),
        cell(label),
        cell(edgePoints->Array.map(p => [p.x, p.y])),
      ])
    }
  })
  let result = [
    cell(graph.nodeCount),
    cell(graph.edgeCount),
    cell(points.contents),
    cell(graph.label.width),
    cell(graph.label.height),
    cell(sumX.contents),
    cell(sumY.contents),
    cell(hash.contents),
  ]
  if input.detail {
    result->Array.push(cell(nodes))
    result->Array.push(cell(edges))
  }
  result
}

let run = (input: input) => {
  Util.idCounter := 0
  let out = []
  for index in 0 to input.graphs - 1 {
    out->Array.push(runGraph(input, index))
  }
  out
}
