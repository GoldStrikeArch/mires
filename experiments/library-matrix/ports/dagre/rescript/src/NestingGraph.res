// nesting-graph.ts on a flat graph: a root node with an edge to every other node, which makes the
// graph connected for the ranker.

open Label

let treeDepths = (g: layoutGraph) => {
  let depths = Map.make()
  let rec dfs = (v, depth) => {
    g->Graph.children(v)->Array.forEach(child => dfs(child, depth + 1))
    depths->Map.set(v, depth)
  }
  g->Graph.children(Graph.root)->Array.forEach(v => dfs(v, 1))
  depths
}

let sumWeights = (g: layoutGraph) => {
  let sum = ref(0)
  g->Graph.edges->Array.forEach(e => sum := sum.contents + (g->Graph.label(e)).weight)
  sum.contents
}

let connect = (g: layoutGraph, root, nodeSep, _weight, v) => {
  if g->Graph.children(v)->Array.length > 0 {
    Util.outOfScope("clusters")
  }
  if v !== root {
    g->Graph.setEdge(root, v, None, Label.edge(0, ~minlen=nodeSep))
  }
}

let run = (g: layoutGraph) => {
  let root = g->Util.addDummyNode(Root, Label.node(0., 0.), "_root")
  let depths = treeDepths(g)->Graph.values
  let height = Util.maxOf(depths) - 1
  let nodeSep = 2 * height + 1
  g.label.nestingRoot = root
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let label = g->Graph.label(e)
    label.minlen = label.minlen * nodeSep
  })
  let weight = sumWeights(g) + 1
  g->Graph.children(Graph.root)->Array.forEach(v => connect(g, root, nodeSep, weight, v))
  g.label.nodeRankFactor = nodeSep
}

let cleanup = (g: layoutGraph) => {
  g->Graph.removeNode(g.label.nestingRoot)
  g.label.nestingRoot = ""
  g
  ->Graph.edges
  ->Array.forEach(e =>
    if (g->Graph.label(e)).nestingEdge {
      g->Graph.removeEdge(e)
    }
  )
}
