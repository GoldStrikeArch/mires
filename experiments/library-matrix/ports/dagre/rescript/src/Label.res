// The labels of the layout graph. They are mutable records that the layout graph and the graphs
// derived from it share, as the original's objects are. A field the original may lack is an option.

type point = {mutable x: float, mutable y: float}
type side = Left | Center | Right

type edge = {
  mutable minlen: int,
  weight: int,
  mutable width: float,
  mutable height: float,
  labeloffset: float,
  labelpos: side,
  mutable x: option<float>,
  mutable y: option<float>,
  mutable points: option<array<point>>,
  mutable labelRank: option<int>,
  mutable nestingEdge: bool,
  mutable reversed: bool,
  mutable forwardName: option<string>,
}

type dummy = Root | Edge | EdgeLabel | Border | EdgeProxy | SelfEdge

/** `x` and `y` are NaN until they are set. `e` belongs to edge proxies and self edge dummies,
`edgeObj` to the dummies of long edges. No node of a flat graph gets `borderTop`, `minRank` or
`borderType`; the passes still test them. */
type rec node = {
  mutable width: float,
  mutable height: float,
  mutable rank: option<int>,
  mutable order: int,
  mutable x: float,
  mutable y: float,
  mutable dummy: option<dummy>,
  mutable labelpos: option<side>,
  edgeLabel: option<edge>,
  edgeObj: option<Graph.edge>,
  e: option<Graph.edge>,
  mutable selfEdges: option<array<selfEdge>>,
  borderTop: option<string>,
  minRank: option<int>,
  borderType: option<side>,
}
and selfEdge = {self: Graph.edge, label: edge}

/** The rank of a node that has one. */
let rank = (node: node) => node.rank->Option.getUnsafe

let isDummy = (node: node) => node.dummy->Option.isSome

let node = (~edgeLabel=?, ~edgeObj=?, ~e=?, ~rank=?, ~order=0, width, height): node => {
  width,
  height,
  rank,
  order,
  x: Float.Constants.nan,
  y: Float.Constants.nan,
  dummy: None,
  labelpos: None,
  edgeLabel,
  edgeObj,
  e,
  selfEdges: None,
  borderTop: None,
  minRank: None,
  borderType: None,
}

let edge = (~minlen=1, ~width=0., ~height=0., ~labelpos=Right, weight): edge => {
  minlen,
  weight,
  width,
  height,
  labeloffset: 10.,
  labelpos,
  x: None,
  y: None,
  points: None,
  labelRank: None,
  nestingEdge: false,
  reversed: false,
  forwardName: None,
}

type rankAlign = Top | Middle | Bottom

type graph = {
  rankdir: string,
  rankalign: rankAlign,
  align: option<string>,
  nodesep: float,
  edgesep: float,
  mutable ranksep: float,
  marginx: float,
  marginy: float,
  mutable dummyChains: array<string>,
  mutable nestingRoot: string,
  mutable nodeRankFactor: int,
  mutable maxRank: int,
  mutable width: float,
  mutable height: float,
}

type layoutGraph = Graph.t<graph, node, edge>
