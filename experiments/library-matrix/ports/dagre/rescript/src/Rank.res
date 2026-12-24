// rank/: the network simplex ranker (util.ts, feasible-tree.ts, network-simplex.ts).

type weighted = {weight: int, minlen: int}

/** The ranked graph shares the node labels of the layout graph. */
type graph = Graph.t<Label.graph, Label.node, weighted>

/** Only the root of the tree has no `parent`. */
type treeNode = {mutable low: int, mutable lim: int, mutable parent: option<string>}
type treeEdge = {mutable cutvalue: int}
type tree = Graph.t<unit, treeNode, treeEdge>

let treeNode = () => {low: 0, lim: 0, parent: None}

let simplify = (g: Label.layoutGraph): graph => {
  let simplified = Graph.make(~defaultNodeLabel=Graph.noDefault, g.label)
  g->Graph.nodes->Array.forEach(v => simplified->Graph.setNode(v, g->Graph.node(v)))
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let simple = switch simplified->Graph.edge(e.v, e.w) {
    | Some(label) => label
    | None => {weight: 0, minlen: 1}
    }
    let label = g->Graph.label(e)
    simplified->Graph.setEdge(
      e.v,
      e.w,
      None,
      {
        weight: simple.weight + label.weight,
        minlen: Math.Int.max(simple.minlen, label.minlen),
      },
    )
  })
  simplified
}

let longestPath = (g: graph) => {
  let visited = Set.make()
  let rec dfs = v => {
    let label = g->Graph.node(v)
    if visited->Set.has(v) {
      label->Label.rank
    } else {
      visited->Set.add(v)
      let lens =
        g->Graph.outEdges(v)->Array.map(e => dfs(e.Graph.w) - (g->Graph.label(e)).minlen)
      let least = Util.minOf(lens)
      let rank = least === Util.maxInt ? 0 : least
      label.rank = Some(rank)
      rank
    }
  }
  g->Graph.sources->Array.forEach(v => dfs(v)->ignore)
}

let slack = (g: graph, e: Graph.edge) =>
  g->Graph.node(e.w)->Label.rank -
  g->Graph.node(e.v)->Label.rank -
  (g->Graph.label(e)).minlen

/** Grows the tree with tight edges and returns its size. */
let tightTree = (tree: tree, g: graph) => {
  let rec dfs = v => {
    let edges = g->Graph.nodeEdges(v)
    for i in 0 to edges->Array.length - 1 {
      let e: Graph.edge = edges->Array.getUnsafe(i)
      let w = v === e.v ? e.w : e.v
      if !(tree->Graph.hasNode(w)) && slack(g, e) === 0 {
        tree->Graph.setNode(w, treeNode())
        tree->Graph.setEdge(v, w, None, {cutvalue: 0})
        dfs(w)
      }
    }
  }
  tree->Graph.nodes->Array.forEach(dfs)
  tree.nodeCount
}

/** The first edge of least slack with exactly one end in the tree. */
let findMinSlackEdge = (tree: tree, g: graph) => {
  let edges = g->Graph.edges
  let least = ref(Util.maxInt)
  let found = ref(None)
  for i in 0 to edges->Array.length - 1 {
    let e = edges->Array.getUnsafe(i)
    if tree->Graph.hasNode(e.v) !== tree->Graph.hasNode(e.w) {
      let slack = slack(g, e)
      if slack < least.contents {
        least := slack
        found := Some(e)
      }
    }
  }
  found.contents
}

let shiftRanks = (tree: tree, g: graph, delta) =>
  tree
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    node.rank = Some(node->Label.rank + delta)
  })

let feasibleTree = (g: graph): tree => {
  let tree = Graph.make(~directed=false, ~defaultNodeLabel=Graph.noDefault, ())
  let start = g->Graph.nodes->Array.getUnsafe(0)
  let size = g.nodeCount
  tree->Graph.setNode(start, treeNode())
  let searching = ref(true)
  while searching.contents && tightTree(tree, g) < size {
    switch findMinSlackEdge(tree, g) {
    | Some(e) =>
      let delta = tree->Graph.hasNode(e.v) ? slack(g, e) : -slack(g, e)
      shiftRanks(tree, g, delta)
    | None => searching := false
    }
  }
  tree
}

/** Numbers the tree in postorder: `lim` is a node's number and `low` the least in its subtree. */
let initLowLimValues = (tree: tree) => {
  let visited = Set.make()
  let rec assign = (low, v, parent) => {
    let label = tree->Graph.node(v)
    visited->Set.add(v)
    let lim = ref(low)
    let neighbors = tree->Graph.neighbors(v)
    for i in 0 to neighbors->Array.length - 1 {
      let w = neighbors->Array.getUnsafe(i)
      if !(visited->Set.has(w)) {
        lim := assign(lim.contents, w, Some(v))
      }
    }
    label.low = low
    label.lim = lim.contents
    label.parent = parent
    lim.contents + 1
  }
  assign(1, tree->Graph.nodes->Array.getUnsafe(0), None)->ignore
}

/** The parent of a tree node that is not the root. */
let parentOf = (tree: tree, v) => (tree->Graph.node(v)).parent->Option.getUnsafe

let calcCutValue = (tree: tree, g: graph, child) => {
  let parent = tree->parentOf(child)
  let tailEdge = g->Graph.edge(child, parent)
  let childIsTail = tailEdge->Option.isSome
  let graphEdge = switch tailEdge {
  | Some(edge) => edge
  | None => g->Graph.edge(parent, child)->Option.getUnsafe
  }
  let cutValue = ref(graphEdge.weight)
  let inEdges = g->Graph.inEdges(child)
  let outEdges = g->Graph.outEdges(child)
  let inCount = inEdges->Array.length
  for i in 0 to inCount + outEdges->Array.length - 1 {
    let e: Graph.edge =
      i < inCount ? inEdges->Array.getUnsafe(i) : outEdges->Array.getUnsafe(i - inCount)
    let isOutEdge = e.v === child
    // A self edge is counted once.
    if !(i >= inCount && e.w === child) {
      let other = isOutEdge ? e.w : e.v
      if other !== parent {
        let pointsToHead = isOutEdge === childIsTail
        let otherWeight = (g->Graph.label(e)).weight
        cutValue := cutValue.contents + (pointsToHead ? otherWeight : -otherWeight)
        switch tree->Graph.edge(child, other) {
        | Some({cutvalue}) =>
          cutValue := cutValue.contents + (pointsToHead ? -cutvalue : cutvalue)
        | None => ()
        }
      }
    }
  }
  cutValue.contents
}

let assignCutValue = (tree: tree, g: graph, child) => {
  let edge = tree->Graph.edge(child, tree->parentOf(child))->Option.getUnsafe
  edge.cutvalue = calcCutValue(tree, g, child)
}

let initCutValues = (tree: tree, g: graph) => {
  let visited = tree->Graph.postorder(tree->Graph.nodes)
  visited
  ->Array.slice(~start=0, ~end=visited->Array.length - 1)
  ->Array.forEach(v => assignCutValue(tree, g, v))
}

let leaveEdge = (tree: tree) =>
  tree->Graph.edges->Array.find(e => (tree->Graph.label(e)).cutvalue < 0)

let isDescendant = (vLabel, rootLabel) =>
  rootLabel.low <= vLabel.lim && vLabel.lim <= rootLabel.lim

let enterEdge = (tree: tree, g: graph, e: Graph.edge) => {
  let forward = g->Graph.hasEdge(e.v, e.w)
  let vLabel = tree->Graph.node(forward ? e.v : e.w)
  let wLabel = tree->Graph.node(forward ? e.w : e.v)
  let flip = vLabel.lim > wLabel.lim
  let tailLabel = flip ? wLabel : vLabel
  let candidates =
    g
    ->Graph.edges
    ->Array.filter(e =>
      flip === isDescendant(tree->Graph.node(e.v), tailLabel) &&
        flip !== isDescendant(tree->Graph.node(e.w), tailLabel)
    )
  let best = ref(candidates->Array.getUnsafe(0))
  for i in 1 to candidates->Array.length - 1 {
    let e = candidates->Array.getUnsafe(i)
    if slack(g, e) < slack(g, best.contents) {
      best := e
    }
  }
  best.contents
}

let updateRanks = (tree: tree, g: graph) =>
  switch tree->Graph.nodes->Array.find(v => (tree->Graph.node(v)).parent->Option.isNone) {
  | None => ()
  | Some(root) =>
    tree
    ->Graph.preorder([root])
    ->Array.slice(~start=1)
    ->Array.forEach(v => {
      let parent = tree->parentOf(v)
      let delta = switch g->Graph.edge(v, parent) {
      | Some({minlen}) => -minlen
      | None => (g->Graph.edge(parent, v)->Option.getUnsafe).minlen
      }
      (g->Graph.node(v)).rank = Some(g->Graph.node(parent)->Label.rank + delta)
    })
  }

let exchangeEdges = (tree: tree, g: graph, leaving, entering: Graph.edge) => {
  tree->Graph.removeEdge(leaving)
  tree->Graph.setEdge(entering.v, entering.w, None, {cutvalue: 0})
  initLowLimValues(tree)
  initCutValues(tree, g)
  updateRanks(tree, g)
}

let rec improve = (tree, g) =>
  switch leaveEdge(tree) {
  | Some(e) =>
    exchangeEdges(tree, g, e, enterEdge(tree, g, e))
    improve(tree, g)
  | None => ()
  }

let networkSimplex = (g: Label.layoutGraph) => {
  let g = simplify(g)
  longestPath(g)
  let tree = feasibleTree(g)
  initLowLimValues(tree)
  initCutValues(tree, g)
  improve(tree, g)
}
