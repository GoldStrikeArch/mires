// order/: orders the nodes within each rank by barycenter sweeps over layer graphs.

open Label

type link = {weight: int}

/** A layer graph shares the node labels of the layout graph; its label is its root node. */
type layerGraph = Graph.t<string, node, link>
type constraintGraph = Graph.t<unit, unit, unit>

/** The nodes of an earlier layout, which only dynamic layout passes. */
type oldNodes = option<Map.t<string, node>>

type constraint_ = {left: string, right: string}

let compareByOldOrder = (oldNodes: oldNodes, _: node, _: node) =>
  switch oldNodes {
  | None => 0
  | Some(_) => Util.outOfScope("dynamic layouts")
  }

// init-order.ts

let initOrder = (g: layoutGraph, oldNodes) => {
  let visited = Set.make()
  let simpleNodes =
    g->Graph.nodes->Array.filter(v => g->Graph.children(v)->Array.length === 0)
  let maxRank = simpleNodes->Array.map(v => g->Graph.node(v)->rank)->Util.maxOf
  let layers = Util.range(0, maxRank + 1, 1)->Array.map(_ => [])
  let rec dfs = v =>
    if !(visited->Set.has(v)) {
      visited->Set.add(v)
      layers->Array.getUnsafe(g->Graph.node(v)->rank)->Array.push(v)
      let successors = g->Graph.successors(v)->Array.copy
      successors->Array.sort((a, b) =>
        compareByOldOrder(oldNodes, g->Graph.node(a), g->Graph.node(b))->Int.toFloat
      )
      successors->Array.forEach(dfs)
    }
  simpleNodes->Array.sort((a, b) =>
    (g->Graph.node(a)->rank - g->Graph.node(b)->rank)->Int.toFloat
  )
  simpleNodes->Array.forEach(dfs)
  layers
}

// cross-count.ts

type southEntry = {pos: int, weight: int}

let twoLayerCrossCount = (g: layoutGraph, north, south) => {
  let southPos = Map.make()
  south->Array.forEachWithIndex((v, i) => southPos->Map.set(v, i))
  let southEntries = north->Array.flatMap(v => {
    let entries =
      g
      ->Graph.outEdges(v)
      ->Array.map(e => {
        pos: southPos->Graph.find(e.w),
        weight: (g->Graph.label(e)).weight,
      })
    entries->Array.sort((a, b) => (a.pos - b.pos)->Int.toFloat)
    entries
  })
  let firstIndex = ref(1)
  while firstIndex.contents < south->Array.length {
    firstIndex := Int.shiftLeft(firstIndex.contents, 1)
  }
  let tree = Array.make(~length=2 * firstIndex.contents - 1, 0)
  let firstIndex = firstIndex.contents - 1
  let crossings = ref(0)
  for i in 0 to southEntries->Array.length - 1 {
    let {pos, weight} = southEntries->Array.getUnsafe(i)
    let index = ref(pos + firstIndex)
    tree->Array.setUnsafe(index.contents, tree->Array.getUnsafe(index.contents) + weight)
    let weightSum = ref(0)
    while index.contents > 0 {
      if Int.bitwiseAnd(index.contents, 1) === 1 {
        weightSum := weightSum.contents + tree->Array.getUnsafe(index.contents + 1)
      }
      index := Int.shiftRight(index.contents - 1, 1)
      tree->Array.setUnsafe(index.contents, tree->Array.getUnsafe(index.contents) + weight)
    }
    crossings := crossings.contents + weight * weightSum.contents
  }
  crossings.contents
}

let crossCount = (g: layoutGraph, layering) => {
  let crossings = ref(0)
  for i in 1 to layering->Array.length - 1 {
    crossings :=
      crossings.contents +
      twoLayerCrossCount(g, layering->Array.getUnsafe(i - 1), layering->Array.getUnsafe(i))
  }
  crossings.contents
}

// barycenter.ts. A node without edges into the fixed layer has no barycenter and weight 0.

type barycenterEntry = {v: string, mutable barycenter: option<float>, mutable weight: int}

let barycenter = (g: layerGraph, movable): array<barycenterEntry> =>
  movable->Array.map(v => {
    let edges = g->Graph.inEdges(v)
    if edges->Array.length === 0 {
      {v, barycenter: None, weight: 0}
    } else {
      let sum = ref(0)
      let total = ref(0)
      for i in 0 to edges->Array.length - 1 {
        let e = edges->Array.getUnsafe(i)
        let {weight}: link = g->Graph.label(e)
        sum := sum.contents + weight * (g->Graph.node(e.v)).order
        total := total.contents + weight
      }
      let barycenter = sum.contents->Int.toFloat /. total.contents->Int.toFloat
      {v, barycenter: Some(barycenter), weight: total.contents}
    }
  })

// resolve-conflicts.ts

type rec conflictEntry = {
  mutable indegree: int,
  ins: array<conflictEntry>,
  outs: array<conflictEntry>,
  mutable vs: array<string>,
  mutable i: int,
  mutable barycenter: option<float>,
  mutable weight: int,
  mutable merged: bool,
}

type sortEntry = {
  mutable vs: array<string>,
  i: int,
  barycenter: option<float>,
  weight: int,
}

let mergeEntries = (target: conflictEntry, source: conflictEntry) => {
  let sum = ref(0.)
  let weight = ref(0)
  let add = (entry: conflictEntry) =>
    switch entry.barycenter {
    | Some(barycenter) if entry.weight !== 0 =>
      sum := sum.contents +. barycenter *. entry.weight->Int.toFloat
      weight := weight.contents + entry.weight
    | _ => ()
    }
  add(target)
  add(source)
  target.vs = source.vs->Array.concat(target.vs)
  target.barycenter = Some(sum.contents /. weight.contents->Int.toFloat)
  target.weight = weight.contents
  target.i = Math.Int.min(source.i, target.i)
  source.merged = true
}

let doResolveConflicts = (sourceSet: array<conflictEntry>): array<sortEntry> => {
  let entries: array<conflictEntry> = []
  let handleIn = (vEntry: conflictEntry, uEntry: conflictEntry) =>
    if !uEntry.merged {
      switch (uEntry.barycenter, vEntry.barycenter) {
      | (Some(u), Some(v)) if u < v => ()
      | _ => mergeEntries(vEntry, uEntry)
      }
    }
  let handleOut = (vEntry: conflictEntry, wEntry: conflictEntry) => {
    wEntry.ins->Array.push(vEntry)
    wEntry.indegree = wEntry.indegree - 1
    if wEntry.indegree === 0 {
      sourceSet->Array.push(wEntry)
    }
  }
  while sourceSet->Array.length > 0 {
    let entry = sourceSet->Array.pop->Option.getUnsafe
    entries->Array.push(entry)
    entry.ins->Array.reverse
    entry.ins->Array.forEach(uEntry => handleIn(entry, uEntry))
    entry.outs->Array.forEach(wEntry => handleOut(entry, wEntry))
  }
  entries
  ->Array.filter(entry => !entry.merged)
  ->Array.map(({vs, i, barycenter, weight}): sortEntry => {vs, i, barycenter, weight})
}

let resolveConflicts = (entries: array<barycenterEntry>, constraints: constraintGraph) => {
  let mapped: Map.t<string, conflictEntry> = Map.make()
  entries->Array.forEachWithIndex(({v, barycenter, weight}, i) =>
    mapped->Map.set(
      v,
      {
        indegree: 0,
        ins: [],
        outs: [],
        vs: [v],
        i,
        barycenter,
        weight,
        merged: false,
      },
    )
  )
  constraints
  ->Graph.edges
  ->Array.forEach(e =>
    switch (mapped->Map.get(e.v), mapped->Map.get(e.w)) {
    | (Some(entryV), Some(entryW)) =>
      entryW.indegree = entryW.indegree + 1
      entryV.outs->Array.push(entryW)
    | _ => ()
    }
  )
  mapped->Graph.values->Array.filter(entry => entry.indegree === 0)->doResolveConflicts
}

// sort.ts

type sorted = {vs: array<string>, barycenter: option<float>, weight: int}

let rec consumeUnsortable = (vs, unsortable: array<sortEntry>, index) => {
  let length = unsortable->Array.length
  if length === 0 {
    index
  } else {
    let last = unsortable->Array.getUnsafe(length - 1)
    if last.i > index {
      index
    } else {
      unsortable->Array.pop->ignore
      vs->Array.push(last.vs)
      consumeUnsortable(vs, unsortable, index + 1)
    }
  }
}

let firstOf = (entry: sortEntry) => entry.vs->Array.getUnsafe(0)

let compareWithOldOrder = (g: layerGraph, oldNodes, biasRight, a: sortEntry, b: sortEntry) =>
  switch (a.barycenter, b.barycenter) {
  | (Some(x), Some(y)) if x < y => -1
  | (Some(x), Some(y)) if x > y => 1
  | _ =>
    let byOldOrder = compareByOldOrder(
      oldNodes,
      g->Graph.node(a->firstOf),
      g->Graph.node(b->firstOf),
    )
    if byOldOrder !== 0 {
      byOldOrder
    } else if biasRight {
      b.i - a.i
    } else {
      a.i - b.i
    }
  }

let sort = (entries: array<sortEntry>, reversedPairs, oldNodes, g, biasRight): sorted => {
  let sortable: array<sortEntry> = []
  let unsortable: array<sortEntry> = []
  entries->Array.forEach(entry =>
    (entry.barycenter->Option.isSome ? sortable : unsortable)->Array.push(entry)
  )
  unsortable->Array.sort((a, b) => (b.i - a.i)->Int.toFloat)
  sortable->Array.sort((a, b) =>
    compareWithOldOrder(g, oldNodes, biasRight, a, b)->Int.toFloat
  )
  reversedPairs->Map.forEachWithKey((entry, key) => {
    let index = sortable->Array.findIndex(entry => entry->firstOf === key)
    sortable->Array.splice(~start=index + 1, ~remove=0, ~insert=[entry])
  })
  let vs = []
  let sum = ref(0.)
  let weight = ref(0)
  let vsIndex = ref(consumeUnsortable(vs, unsortable, 0))
  sortable->Array.forEach(entry => {
    vsIndex := vsIndex.contents + entry.vs->Array.length
    vs->Array.push(entry.vs)
    sum := sum.contents +. entry.barycenter->Option.getUnsafe *. entry.weight->Int.toFloat
    weight := weight.contents + entry.weight
    vsIndex := consumeUnsortable(vs, unsortable, vsIndex.contents)
  })
  {
    vs: vs->Array.flat,
    barycenter: weight.contents !== 0
      ? Some(sum.contents /. weight.contents->Int.toFloat)
      : None,
    weight: weight.contents,
  }
}

// sort-subgraph.ts

let mergeBarycenters = (target: barycenterEntry, other: sorted) =>
  switch (target.barycenter, other.barycenter) {
  | (Some(x), Some(y)) =>
    let weight = target.weight + other.weight
    target.barycenter = Some(
      (x *. target.weight->Int.toFloat +. y *. other.weight->Int.toFloat) /. weight->Int.toFloat,
    )
    target.weight = weight
  | (None, Some(_)) =>
    target.barycenter = other.barycenter
    target.weight = other.weight
  | (_, None) => ()
  }

let expandSubgraphs = (entries: array<sortEntry>, subgraphs: Map.t<string, sorted>) =>
  entries->Array.forEach(entry =>
    entry.vs = entry.vs->Array.flatMap(v =>
      switch subgraphs->Map.get(v) {
      | Some({vs}) => vs
      | None => [v]
      }
    )
  )

let sameEdge = (a: node, b: node) =>
  switch (a.edgeObj, b.edgeObj) {
  | (Some(a), Some(b)) => a.v === b.v && a.w === b.w
  | _ => false
  }

/** Takes one of two dummies of antiparallel edges out of `entries` when they tie, and returns the
taken entries by the node that each follows. */
let takeReversedPairs = (g: layerGraph, entries: array<sortEntry>) => {
  let reversedPairs = Map.make()
  let i = ref(0)
  while i.contents < entries->Array.length {
    let entryI = entries->Array.getUnsafe(i.contents)
    let taken = ref(false)
    let j = ref(i.contents + 1)
    while !taken.contents && j.contents < entries->Array.length {
      let entryJ = entries->Array.getUnsafe(j.contents)
      switch (entryI.barycenter, entryJ.barycenter) {
      | (Some(x), Some(y)) if x !== 0. && x === y =>
        let nameI = entryI->firstOf
        let nameJ = entryJ->firstOf
        let nodeI = g->Graph.node(nameI)
        let nodeJ = g->Graph.node(nameJ)
        if nodeI.dummy === Some(Edge) && nodeJ.dummy === Some(Edge) && sameEdge(nodeI, nodeJ) {
          if (nodeI.edgeLabel->Option.getUnsafe).reversed {
            reversedPairs->Map.set(nameJ, entryI)
            entries->Array.removeInPlace(i.contents)
            taken := true
          } else if !(reversedPairs->Map.has(nameI)) {
            reversedPairs->Map.set(nameI, entryJ)
            entries->Array.removeInPlace(j.contents)
            j := j.contents - 1
          }
        }
      | _ => ()
      }
      j := j.contents + 1
    }
    if !taken.contents {
      i := i.contents + 1
    }
  }
  reversedPairs
}

let rec sortSubgraph = (g: layerGraph, v, constraints, oldNodes, biasRight): sorted => {
  let movable = g->Graph.children(v)
  if (g->Graph.node(v)).minRank->Option.isSome {
    Util.outOfScope("clusters")
  }
  let subgraphs = Map.make()
  let barycenters = barycenter(g, movable)
  barycenters->Array.forEach(entry =>
    if g->Graph.children(entry.v)->Array.length > 0 {
      let result = sortSubgraph(g, entry.v, constraints, oldNodes, biasRight)
      subgraphs->Map.set(entry.v, result)
      mergeBarycenters(entry, result)
    }
  )
  let entries = resolveConflicts(barycenters, constraints)
  expandSubgraphs(entries, subgraphs)
  let reversedPairs = takeReversedPairs(g, entries)
  sort(entries, reversedPairs, oldNodes, g, biasRight)
}

// build-layer-graph.ts

let noLabel = Label.node(0., 0.)

let rec createRootNode = (g: layoutGraph) => {
  let v = Util.uniqueId("_root")
  g->Graph.hasNode(v) ? createRootNode(g) : v
}

/** The nodes of one rank, with their edges to the fixed layer collapsed into edges that point at
them. The root and the nodes of the fixed layer get their labels by default. */
let buildLayerGraph = (g: layoutGraph, rank, edgesOf, nodesWithRank): layerGraph => {
  let root = createRootNode(g)
  let result = Graph.make(~compound=true, ~defaultNodeLabel=v =>
    switch g.nodes->Map.get(v) {
    | Some(label) => label
    | None => noLabel
    }
  , root)
  nodesWithRank->Array.forEach(v => {
    let node = g->Graph.node(v)
    if node.minRank->Option.isSome {
      Util.outOfScope("clusters")
    }
    if node.rank === Some(rank) {
      result->Graph.ensureNode(v)
      result->Graph.setParent(v, g->Graph.parent(v)->Option.getOr(root))
      edgesOf(g, v)->Array.forEach((e: Graph.edge) => {
        let u = e.v === v ? e.w : e.v
        let weight = switch result->Graph.edge(u, v) {
        | Some(link: link) => link.weight
        | None => 0
        }
        result->Graph.setEdge(u, v, None, ({weight: (g->Graph.label(e)).weight + weight}: link))
      })
    }
  })
  result
}

let buildLayerGraphs = (g: layoutGraph, ranks, edgesOf) => {
  let nodesByRank = []
  g
  ->Graph.nodes
  ->Array.forEach(v => {
    let node = g->Graph.node(v)
    switch node.rank {
    | Some(rank) =>
      while nodesByRank->Array.length <= rank {
        nodesByRank->Array.push([])
      }
      nodesByRank->Array.getUnsafe(rank)->Array.push(v)
    | None => ()
    }
    if node.minRank->Option.isSome {
      Util.outOfScope("clusters")
    }
  })
  ranks->Array.map(rank =>
    buildLayerGraph(g, rank, edgesOf, nodesByRank->Array.getUnsafe(rank))
  )
}

// add-subgraph-constraints.ts

let addSubgraphConstraints = (g: layerGraph, constraints: constraintGraph, vs) => {
  let previous = Map.make()
  let rootPrevious = ref(None)
  vs->Array.forEach(v => {
    let rec climb = child =>
      switch child {
      | None => ()
      | Some(child) =>
        let parent = g->Graph.parent(child)
        let previousChild = switch parent {
        | Some(parent) =>
          let previousChild = previous->Map.get(parent)
          previous->Map.set(parent, child)
          previousChild
        | None =>
          let previousChild = rootPrevious.contents
          rootPrevious := Some(child)
          previousChild
        }
        switch previousChild {
        | Some(previousChild) if previousChild !== child =>
          constraints->Graph.setEdge(previousChild, child, None, ())
        | _ => climb(parent)
        }
      }
    climb(g->Graph.parent(v))
  })
}

// index.ts

let sweepLayerGraphs = (layerGraphs, biasRight, constraints, oldNodes) => {
  let constraintGraph = Graph.make(~defaultNodeLabel=_ => (), ())
  layerGraphs->Array.forEach((lg: layerGraph) => {
    constraints->Array.forEach(({left, right}) =>
      constraintGraph->Graph.setEdge(left, right, None, ())
    )
    let {vs} = sortSubgraph(lg, lg.label, constraintGraph, oldNodes, biasRight)
    vs->Array.forEachWithIndex((v, i) => (lg->Graph.node(v)).order = i)
    addSubgraphConstraints(lg, constraintGraph, vs)
  })
}

let assignOrder = (g: layoutGraph, layering) =>
  layering->Array.forEach(layer =>
    layer->Array.forEachWithIndex((v, i) => (g->Graph.node(v)).order = i)
  )

let run = (g: layoutGraph, constraints, oldNodes) => {
  let maxRank = Util.maxRank(g)
  let downLayerGraphs = buildLayerGraphs(g, Util.range(1, maxRank + 1, 1), Graph.inEdges)
  let upLayerGraphs = buildLayerGraphs(g, Util.range(maxRank, -1, -1), Graph.outEdges)
  let layering = initOrder(g, oldNodes)
  assignOrder(g, layering)
  let best = ref(layering)
  let bestCrossings = ref(Util.maxInt)
  let i = ref(0)
  let lastBest = ref(0)
  while lastBest.contents < 4 {
    sweepLayerGraphs(
      Int.bitwiseAnd(i.contents, 1) === 1 ? downLayerGraphs : upLayerGraphs,
      Int.bitwiseAnd(i.contents, 3) >= 2,
      constraints,
      oldNodes,
    )
    let layering = Util.buildLayerMatrix(g)
    let crossings = crossCount(g, layering)
    if crossings < bestCrossings.contents {
      lastBest := 0
      best := layering->Array.copy
      bestCrossings := crossings
    } else if crossings === bestCrossings.contents {
      best := layering->Array.map(layer => layer->Array.copy)
    }
    i := i.contents + 1
    lastBest := lastBest.contents + 1
  }
  assignOrder(g, best.contents)
}
