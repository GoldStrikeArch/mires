// The `Graph` of @dagrejs/graphlib: a directed or undirected multigraph whose nodes and edges are
// keyed by strings. 'g, 'n and 'e are the labels of the graph, its nodes and its edges.
//
// A JS `Map` stands for the original's null-prototype objects: it keeps insertion order, and a key
// that is deleted and added again moves to the end. No key looks like an array index.

type edge = {v: string, w: string, name: option<string>}

type compound = {parent: Map.t<string, string>, children: Map.t<string, Map.t<string, bool>>}

type t<'g, 'n, 'e> = {
  directed: bool,
  multigraph: bool,
  /** The hierarchy of a compound graph; `root` stands for "no parent". */
  compound: option<compound>,
  label: 'g,
  defaultNodeLabel: string => 'n,
  nodes: Map.t<string, 'n>,
  ins: Map.t<string, Map.t<string, edge>>,
  preds: Map.t<string, Map.t<string, int>>,
  outs: Map.t<string, Map.t<string, edge>>,
  sucs: Map.t<string, Map.t<string, int>>,
  edgeObjs: Map.t<string, edge>,
  edgeLabels: Map.t<string, 'e>,
  mutable nodeCount: int,
  mutable edgeCount: int,
}

@val external arrayFrom: Iterator.t<'a> => array<'a> = "Array.from"

/** The value of a key that the map is known to have. */
let find = (map, key) => map->Map.get(key)->Option.getUnsafe

let keys = map => map->Map.keys->arrayFrom
let values = map => map->Map.values->arrayFrom

let root = "\x00"

let make = (~directed=true, ~multigraph=false, ~compound=false, ~defaultNodeLabel, label) => {
  directed,
  multigraph,
  compound: if compound {
    let children = Map.make()
    children->Map.set(root, Map.make())
    Some({parent: Map.make(), children})
  } else {
    None
  },
  label,
  defaultNodeLabel,
  nodes: Map.make(),
  ins: Map.make(),
  preds: Map.make(),
  outs: Map.make(),
  sucs: Map.make(),
  edgeObjs: Map.make(),
  edgeLabels: Map.make(),
  nodeCount: 0,
  edgeCount: 0,
}

/** For graphs whose nodes are always added with a label. */
let noDefault = v => JsError.throwWithMessage("node without a label: " ++ v)

// Nodes

let nodes = g => g.nodes->keys
let hasNode = (g, v) => g.nodes->Map.has(v)

/** The label of a node that the graph has. */
let node = (g, v) => g.nodes->find(v)

let addNode = (g, v, label) => {
  g.nodes->Map.set(v, label)
  switch g.compound {
  | Some({parent, children}) =>
    parent->Map.set(v, root)
    children->Map.set(v, Map.make())
    children->find(root)->Map.set(v, true)
  | None => ()
  }
  g.ins->Map.set(v, Map.make())
  g.preds->Map.set(v, Map.make())
  g.outs->Map.set(v, Map.make())
  g.sucs->Map.set(v, Map.make())
  g.nodeCount = g.nodeCount + 1
}

let setNode = (g, v, label) =>
  if g->hasNode(v) {
    g.nodes->Map.set(v, label)
  } else {
    g->addNode(v, label)
  }

/** `setNode` without a label. */
let ensureNode = (g, v) =>
  if !(g->hasNode(v)) {
    g->addNode(v, g.defaultNodeLabel(v))
  }

// Hierarchy

let parent = (g, v) =>
  switch g.compound {
  | Some({parent}) =>
    switch parent->Map.get(v) {
    | Some(p) if p !== root => Some(p)
    | _ => None
    }
  | None => None
  }

let children = (g, v) =>
  switch g.compound {
  | Some({children}) =>
    switch children->Map.get(v) {
    | Some(set) => set->keys
    | None => []
    }
  | None => v === root ? g->nodes : []
  }

let removeFromParent = ({parent, children}, v) =>
  children->find(parent->find(v))->Map.delete(v)->ignore

let rec checkCycle = (g, v, ancestor) => {
  if ancestor === v {
    JsError.throwWithMessage("cycle at " ++ v)
  }
  switch g->parent(ancestor) {
  | Some(next) => checkCycle(g, v, next)
  | None => ()
  }
}

/** `setParent`; `p` is `root` when the parent is removed. */
let setParent = (g, v, p) =>
  switch g.compound {
  | None => JsError.throwWithMessage("Cannot set parent in a non-compound graph")
  | Some(compound) =>
    if p !== root {
      checkCycle(g, v, p)
      g->ensureNode(p)
    }
    g->ensureNode(v)
    compound->removeFromParent(v)
    compound.parent->Map.set(v, p)
    compound.children->find(p)->Map.set(v, true)
  }

// Edges

let join = (v, w, name) =>
  v ++ "\x01" ++ w ++ "\x01" ++ switch name {
  | Some(name) => name
  | None => "\x00"
  }

let edgeId = (g, v: string, w, name) =>
  !g.directed && v > w ? join(w, v, name) : join(v, w, name)

let edges = g => g.edgeObjs->values

/** The label of an edge that the graph has. */
let label = (g, e) => g.edgeLabels->find(g->edgeId(e.v, e.w, e.name))

/** `edge(v, w)` */
let edge = (g, v, w) => g.edgeLabels->Map.get(g->edgeId(v, w, None))
let hasEdge = (g, v, w) => g.edgeLabels->Map.has(g->edgeId(v, w, None))

let increment = (map, key) =>
  switch map->Map.get(key) {
  | Some(count) => map->Map.set(key, count + 1)
  | None => map->Map.set(key, 1)
  }

let decrement = (map, key) =>
  switch map->Map.get(key) {
  | Some(1) => map->Map.delete(key)->ignore
  | Some(count) => map->Map.set(key, count - 1)
  | None => ()
  }

let setEdge = (g, v: string, w, name, label) => {
  let id = g->edgeId(v, w, name)
  if g.edgeLabels->Map.has(id) {
    g.edgeLabels->Map.set(id, label)
  } else {
    if name->Option.isSome && !g.multigraph {
      JsError.throwWithMessage("Cannot set a named edge when isMultigraph = false")
    }
    g->ensureNode(v)
    g->ensureNode(w)
    g.edgeLabels->Map.set(id, label)
    let e = !g.directed && v > w ? {v: w, w: v, name} : {v, w, name}
    let {v, w} = e
    g.edgeObjs->Map.set(id, e)
    g.preds->find(w)->increment(v)
    g.sucs->find(v)->increment(w)
    g.ins->find(w)->Map.set(id, e)
    g.outs->find(v)->Map.set(id, e)
    g.edgeCount = g.edgeCount + 1
  }
}

let removeEdge = (g, e) => {
  let id = g->edgeId(e.v, e.w, e.name)
  switch g.edgeObjs->Map.get(id) {
  | Some({v, w}) =>
    g.edgeLabels->Map.delete(id)->ignore
    g.edgeObjs->Map.delete(id)->ignore
    g.preds->find(w)->decrement(v)
    g.sucs->find(v)->decrement(w)
    g.ins->find(w)->Map.delete(id)->ignore
    g.outs->find(v)->Map.delete(id)->ignore
    g.edgeCount = g.edgeCount - 1
  | None => ()
  }
}

let removeNode = (g, v) =>
  if g->hasNode(v) {
    let remove = id => g->removeEdge(g.edgeObjs->find(id))
    g.nodes->Map.delete(v)->ignore
    switch g.compound {
    | Some(compound) =>
      compound->removeFromParent(v)
      compound.parent->Map.delete(v)->ignore
      g->children(v)->Array.forEach(child => g->setParent(child, root))
      compound.children->Map.delete(v)->ignore
    | None => ()
    }
    g.ins->find(v)->keys->Array.forEach(remove)
    g.ins->Map.delete(v)->ignore
    g.preds->Map.delete(v)->ignore
    g.outs->find(v)->keys->Array.forEach(remove)
    g.outs->Map.delete(v)->ignore
    g.sucs->Map.delete(v)->ignore
    g.nodeCount = g.nodeCount - 1
  }

// Neighbourhood; the node is in the graph.

let inEdges = (g, v) => g.ins->find(v)->values
let outEdges = (g, v) => g.outs->find(v)->values

let nodeEdges = (g, v) => {
  let all = Map.make()
  g.ins->find(v)->Map.forEachWithKey((e, id) => all->Map.set(id, e))
  g.outs->find(v)->Map.forEachWithKey((e, id) => all->Map.set(id, e))
  all->values
}

let predecessors = (g, v) => g.preds->find(v)->keys
let successors = (g, v) => g.sucs->find(v)->keys

let neighbors = (g, v) => {
  let set = Set.fromArray(g->predecessors(v))
  g->successors(v)->Array.forEach(w => set->Set.add(w))
  set->Set.toArray
}

let sources = g => g->nodes->Array.filter(v => g->inEdges(v)->Array.length === 0)

// The depth-first walk of alg/reduce: from each root in turn, with an explicit stack.

type order = Pre | Post
type frame = {node: string, neighbors: array<string>, mutable next: int}

let walk = (g, roots, order) => {
  let result = []
  let visited = Set.make()
  let stack = []
  let enter = v => {
    visited->Set.add(v)
    if order === Pre {
      result->Array.push(v)
    }
    let neighbors = g.directed ? g->successors(v) : g->neighbors(v)
    stack->Array.push({node: v, neighbors, next: 0})
  }
  roots->Array.forEach(root => {
    if !(g->hasNode(root)) {
      JsError.throwWithMessage("Graph does not have node: " ++ root)
    }
    if !(visited->Set.has(root)) {
      enter(root)
      while stack->Array.length > 0 {
        let frame = stack->Array.getUnsafe(stack->Array.length - 1)
        if frame.next < frame.neighbors->Array.length {
          let w = frame.neighbors->Array.getUnsafe(frame.next)
          frame.next = frame.next + 1
          if !(visited->Set.has(w)) {
            enter(w)
          }
        } else {
          stack->Array.pop->ignore
          if order === Post {
            result->Array.push(frame.node)
          }
        }
      }
    }
  })
  result
}

let preorder = (g, roots) => g->walk(roots, Pre)
let postorder = (g, roots) => g->walk(roots, Post)
