// coordinate-system.ts: the layout runs top to bottom; other directions swap or mirror.

open Label

let swapWidthHeight = (g: layoutGraph) => {
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    let width = node.width
    node.width = node.height
    node.height = width
  })
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    let width = edge.width
    edge.width = edge.height
    edge.height = width
  })
}

let reverseY = (g: layoutGraph) => {
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    node.y = -.node.y
  })
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    switch edge.points {
    | Some(points) => points->Array.forEach(p => p.y = -.p.y)
    | None => ()
    }
    switch edge.y {
    | Some(y) => edge.y = Some(-.y)
    | None => ()
    }
  })
}

let swapXY = (g: layoutGraph) => {
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    let x = node.x
    node.x = node.y
    node.y = x
  })
  g
  ->Graph.edges
  ->Array.forEach(e => {
    let edge = g->Graph.label(e)
    switch edge.points {
    | Some(points) =>
      points->Array.forEach(p => {
        let x = p.x
        p.x = p.y
        p.y = x
      })
    | None => ()
    }
    if edge.x->Option.isSome {
      let x = edge.x
      edge.x = edge.y
      edge.y = x
    }
  })
}

let adjust = (g: layoutGraph) =>
  switch g.label.rankdir->String.toLowerCase {
  | "lr" | "rl" => swapWidthHeight(g)
  | _ => ()
  }

let undo = (g: layoutGraph) => {
  let rankdir = g.label.rankdir->String.toLowerCase
  switch rankdir {
  | "bt" | "rl" => reverseY(g)
  | _ => ()
  }
  switch rankdir {
  | "lr" | "rl" =>
    swapXY(g)
    swapWidthHeight(g)
  | _ => ()
  }
}
