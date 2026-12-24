// normalize.ts: splits long edges into chains of dummy nodes between adjacent ranks.

open Label

let normalizeEdge = (g: layoutGraph, e: Graph.edge) => {
  let vRank = g->Graph.node(e.v)->rank
  let wRank = g->Graph.node(e.w)->rank
  let label = g->Graph.label(e)
  if wRank !== vRank + 1 {
    g->Graph.removeEdge(e)
    let v = ref(e.v)
    for rank in vRank + 1 to wRank - 1 {
      label.points = Some([])
      let attrs = Label.node(0., 0., ~edgeLabel=label, ~edgeObj=e, ~rank)
      let dummy = g->Util.addDummyNode(Edge, attrs, "_d")
      switch label.labelRank {
      | Some(labelRank) if labelRank === rank =>
        attrs.width = label.width
        attrs.height = label.height
        attrs.dummy = Some(EdgeLabel)
        attrs.labelpos = Some(label.labelpos)
      | _ => ()
      }
      g->Graph.setEdge(v.contents, dummy, e.name, Label.edge(label.weight))
      if rank === vRank + 1 {
        g.label.dummyChains->Array.push(dummy)
      }
      v := dummy
    }
    g->Graph.setEdge(v.contents, e.w, e.name, Label.edge(label.weight))
  }
}

let run = (g: layoutGraph) => {
  g.label.dummyChains = []
  g->Graph.edges->Array.forEach(e => normalizeEdge(g, e))
}

/** Turns the chains back into edges, whose points are the places of the dummies. */
let undo = (g: layoutGraph) =>
  g.label.dummyChains->Array.forEach(first => {
    let node = g->Graph.node(first)
    let label = node.edgeLabel->Option.getUnsafe
    let e = node.edgeObj->Option.getUnsafe
    g->Graph.setEdge(e.v, e.w, e.name, label)
    let points = label.points->Option.getUnsafe
    let rec unlink = (v, node: node) =>
      if node->isDummy {
        let w = g->Graph.successors(v)->Array.getUnsafe(0)
        g->Graph.removeNode(v)
        points->Array.push({x: node.x, y: node.y})
        if node.dummy === Some(EdgeLabel) {
          label.x = Some(node.x)
          label.y = Some(node.y)
          label.width = node.width
          label.height = node.height
        }
        unlink(w, g->Graph.node(w))
      }
    unlink(first, node)
  })
