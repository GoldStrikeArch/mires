// acyclic.ts: reverses the edges that close a cycle in a depth-first walk.

open Label

let dfsFAS = (g: layoutGraph) => {
  let fas = []
  let stack = Set.make()
  let visited = Set.make()
  let rec dfs = v =>
    if !(visited->Set.has(v)) {
      visited->Set.add(v)
      stack->Set.add(v)
      let out = g->Graph.outEdges(v)
      for i in 0 to out->Array.length - 1 {
        let e = out->Array.getUnsafe(i)
        if stack->Set.has(e.w) {
          fas->Array.push(e)
        } else {
          dfs(e.w)
        }
      }
      stack->Set.delete(v)->ignore
    }
  g->Graph.sources->Array.forEach(dfs)
  g->Graph.nodes->Array.forEach(dfs)
  fas
}

let run = (g: layoutGraph) =>
  dfsFAS(g)->Array.forEach(e => {
    let label = g->Graph.label(e)
    g->Graph.removeEdge(e)
    label.forwardName = e.name
    label.reversed = true
    g->Graph.setEdge(e.w, e.v, Some(Util.uniqueId("rev")), label)
  })

let undo = (g: layoutGraph) =>
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let label = g->Graph.label(e)
    if label.reversed {
      g->Graph.removeEdge(e)
      let forwardName = label.forwardName
      label.reversed = false
      label.forwardName = None
      g->Graph.setEdge(e.w, e.v, forwardName, label)
    }
  })
