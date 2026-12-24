// position/: the y coordinates (index.ts) and the x coordinates after Brandes and Koepf (bk.ts).
//
// `root`, `align`, `pos` and the coordinates of an alignment are maps from node ids.

open Label

type conflicts = Map.t<string, Map.t<string, bool>>

/** `mapValues` of util.ts. */
let mapValues = (source, f) => {
  let result = Map.make()
  source->Map.forEachWithKey((value, key) => result->Map.set(key, f(value)))
  result
}

/** The value of a key, or 0 without one. */
let floatOr0 = (map: Map.t<string, float>, key) =>
  switch map->Map.get(key) {
  | Some(value) => value
  | None => 0.
  }

let reversed = array => {
  let copy = array->Array.copy
  copy->Array.reverse
  copy
}

// Conflicts

let addConflict = (conflicts: conflicts, a: string, b) => {
  let v = a > b ? b : a
  let w = a > b ? a : b
  let conflictsV = switch conflicts->Map.get(v) {
  | Some(conflictsV) => conflictsV
  | None =>
    let conflictsV = Map.make()
    conflicts->Map.set(v, conflictsV)
    conflictsV
  }
  conflictsV->Map.set(w, true)
}

let hasConflict = (conflicts: conflicts, a: string, b) => {
  let v = a > b ? b : a
  let w = a > b ? a : b
  switch conflicts->Map.get(v) {
  | Some(conflictsV) => conflictsV->Map.has(w)
  | None => false
  }
}

let findOtherInnerSegmentNode = (g: layoutGraph, v) =>
  if g->Graph.node(v)->isDummy {
    g->Graph.predecessors(v)->Array.find(u => g->Graph.node(u)->isDummy)
  } else {
    None
  }

/** Non-inner segments that cross an inner segment, which joins two dummies. */
let findType1Conflicts = (g: layoutGraph, layering): conflicts => {
  let conflicts = Map.make()
  let visitLayer = (previous, layer) => {
    let k0 = ref(0)
    let scanPos = ref(0)
    let previousLength = previous->Array.length
    let lastNode = layer->Array.getUnsafe(layer->Array.length - 1)
    layer->Array.forEachWithIndex((v, i) => {
      let w = findOtherInnerSegmentNode(g, v)
      let k1 = switch w {
      | Some(w) => (g->Graph.node(w)).order
      | None => previousLength
      }
      if w->Option.isSome || v === lastNode {
        layer
        ->Array.slice(~start=scanPos.contents, ~end=i + 1)
        ->Array.forEach(scanNode =>
          g
          ->Graph.predecessors(scanNode)
          ->Array.forEach(
            u => {
              let uLabel = g->Graph.node(u)
              let uPos = uLabel.order
              if (
                (uPos < k0.contents || k1 < uPos) &&
                  !(uLabel->isDummy && g->Graph.node(scanNode)->isDummy)
              ) {
                addConflict(conflicts, u, scanNode)
              }
            },
          )
        )
        scanPos := i + 1
        k0 := k1
      }
    })
  }
  for i in 1 to layering->Array.length - 1 {
    visitLayer(layering->Array.getUnsafe(i - 1), layering->Array.getUnsafe(i))
  }
  conflicts
}

/** Crossings of inner segments at the borders of clusters. */
let findType2Conflicts = (g: layoutGraph): conflicts => {
  if g->Graph.nodes->Array.some(v => (g->Graph.node(v)).dummy === Some(Border)) {
    Util.outOfScope("clusters")
  }
  Map.make()
}

// Alignment

let isInCorePath = (v, g: layoutGraph, corePath) =>
  switch corePath {
  | None => false
  | Some(corePath) =>
    switch g->Graph.node(v) {
    | {edgeObj: Some(e), edgeLabel: Some(label)} if !label.reversed =>
      let source = corePath->Array.indexOf(e.v)
      let target = corePath->Array.indexOf(e.w)
      let length = corePath->Array.length
      (source !== -1 && target !== -1 && source === mod(target + 1, length)) ||
        source === mod(target - 1, length)
    | _ => false
    }
  }

let corePathIncludes = (corePath, v) =>
  switch corePath {
  | None => false
  | Some(corePath) => corePath->Array.includes(v)
  }

type alignment = {root: Map.t<string, string>, align: Map.t<string, string>}

let verticalAlignment = (g: layoutGraph, layering, conflicts, neighborsOf, corePath) => {
  let root = Map.make()
  let align = Map.make()
  let pos = Map.make()
  layering->Array.forEach(layer =>
    layer->Array.forEachWithIndex((v, order) => {
      root->Map.set(v, v)
      align->Map.set(v, v)
      pos->Map.set(v, order)
    })
  )
  let posOf = v =>
    switch pos->Map.get(v) {
    | Some(order) => order
    | None => 0
    }
  layering->Array.forEach(layer => {
    let previousIndex = ref(-1)
    let alreadyAlignedIndex = ref(-1)
    let hasShifted = ref(false)
    let coreNodeIndex =
      layer->Array.findIndex(v => corePathIncludes(corePath, v) || isInCorePath(v, g, corePath))
    let layer = if coreNodeIndex > 0 {
      let coreNode = layer->Array.getUnsafe(coreNodeIndex)
      let shifted = layer->Array.copy
      shifted->Array.removeInPlace(coreNodeIndex)
      shifted->Array.unshift(coreNode)
      hasShifted := true
      shifted
    } else {
      layer
    }
    layer->Array.forEach(v => {
      let ws = neighborsOf(g, v)
      if ws->Array.length > 0 {
        let ws = corePathIncludes(corePath, v)
          ? ws->Array.filter(w => isInCorePath(w, g, corePath))
          : ws
        ws->Array.sort((a, b) => (posOf(a) - posOf(b))->Int.toFloat)
        let count = ws->Array.length
        // The one or two medians.
        for i in (count - 1) / 2 to count / 2 {
          if i < count {
            let w = ws->Array.getUnsafe(i)
            let posW = pos->Graph.find(w)
            if (
              align->Graph.find(v) === v &&
              previousIndex.contents < posW &&
              posW !== alreadyAlignedIndex.contents &&
              !hasConflict(conflicts, v, w)
            ) {
              let rootW = root->Graph.find(w)
              align->Map.set(w, v)
              root->Map.set(v, rootW)
              align->Map.set(v, rootW)
              previousIndex := posW
              if hasShifted.contents {
                previousIndex := -1
                alreadyAlignedIndex := posW
                hasShifted := false
              }
            }
          }
        }
      }
    })
  })
  {root, align}
}

// Compaction

/** The least distance between the centres of `v` and its left neighbour `w`. */
let separation = (g: layoutGraph, reverseSep, v, w) => {
  let {nodesep, edgesep} = g.label
  let vLabel = g->Graph.node(v)
  let wLabel = g->Graph.node(w)
  let gap = node => (node->isDummy ? edgesep : nodesep) /. 2.
  let shift = (sum, delta) =>
    if delta !== 0. {
      sum +. (reverseSep ? delta : -.delta)
    } else {
      sum
    }
  let sum = vLabel.width /. 2.
  let sum = switch vLabel.labelpos {
  | Some(Left) => shift(sum, -.vLabel.width /. 2.)
  | Some(Right) => shift(sum, vLabel.width /. 2.)
  | _ => sum
  }
  let sum = sum +. gap(vLabel)
  let sum = sum +. gap(wLabel)
  let sum = sum +. wLabel.width /. 2.
  switch wLabel.labelpos {
  | Some(Left) => shift(sum, wLabel.width /. 2.)
  | Some(Right) => shift(sum, -.wLabel.width /. 2.)
  | _ => sum
  }
}

type blockGraph = Graph.t<unit, unit, float>

let buildBlockGraph = (g: layoutGraph, layering, root, reverseSep): blockGraph => {
  let blocks = Graph.make(~defaultNodeLabel=_ => (), ())
  layering->Array.forEach(layer => {
    let previous = ref(None)
    layer->Array.forEach(v => {
      let vRoot = root->Graph.find(v)
      blocks->Graph.ensureNode(vRoot)
      switch previous.contents {
      | Some(u) =>
        let uRoot = root->Graph.find(u)
        let previousMax = switch blocks->Graph.edge(uRoot, vRoot) {
        | Some(max) => max
        | None => 0.
        }
        blocks->Graph.setEdge(
          uRoot,
          vRoot,
          None,
          Math.max(separation(g, reverseSep, v, u), previousMax),
        )
      | None => ()
      }
      previous := Some(v)
    })
  })
  blocks
}

let horizontalCompaction = (g: layoutGraph, layering, {root, align}, reverseSep) => {
  let xs: Map.t<string, float> = Map.make()
  let blocks = buildBlockGraph(g, layering, root, reverseSep)
  let borderType = reverseSep ? Left : Right
  let iterate = (setX, nextNodes) => {
    let stack = blocks->Graph.nodes->Array.copy
    let visited = Set.make()
    while stack->Array.length > 0 {
      let v = stack->Array.pop->Option.getUnsafe
      if visited->Set.has(v) {
        setX(v)
      } else {
        visited->Set.add(v)
        stack->Array.push(v)
        nextNodes(blocks, v)->Array.forEach(w => stack->Array.push(w))
      }
    }
  }
  // The least coordinates, from left to right.
  let pass1 = v => {
    let edges = blocks->Graph.inEdges(v)
    let x = ref(0.)
    for i in 0 to edges->Array.length - 1 {
      let e = edges->Array.getUnsafe(i)
      x := Math.max(x.contents, xs->floatOr0(e.v) +. blocks->Graph.label(e))
    }
    xs->Map.set(v, x.contents)
  }
  // Then blocks move right as far as their neighbours let them.
  let pass2 = v => {
    let edges = blocks->Graph.outEdges(v)
    let least = ref(infinity)
    for i in 0 to edges->Array.length - 1 {
      let e = edges->Array.getUnsafe(i)
      least := Math.min(least.contents, xs->floatOr0(e.w) -. blocks->Graph.label(e))
    }
    if least.contents !== infinity && (g->Graph.node(v)).borderType !== Some(borderType) {
      xs->Map.set(v, Math.max(xs->floatOr0(v), least.contents))
    }
  }
  iterate(pass1, Graph.predecessors)
  iterate(pass2, Graph.successors)
  align->Graph.keys->Array.forEach(v => xs->Map.set(v, xs->floatOr0(root->Graph.find(v))))
  xs
}

// Combining the four alignments, which are in the order ul, ur, dl, dr

let findSmallestWidthAlignment = (g: layoutGraph, xss) => {
  let least = ref(infinity)
  let found = ref(xss->Array.getUnsafe(0))
  xss->Array.forEach(xs => {
    let max = ref(-.infinity)
    let min = ref(infinity)
    xs->Map.forEachWithKey((x, v) => {
      let halfWidth = (g->Graph.node(v)).width /. 2.
      max := Math.max(x +. halfWidth, max.contents)
      min := Math.min(x -. halfWidth, min.contents)
    })
    let width = max.contents -. min.contents
    if width < least.contents {
      least := width
      found := xs
    }
  })
  found.contents
}

let least = xs => {
  let least = ref(infinity)
  xs->Graph.values->Array.forEach(x => least := Math.min(least.contents, x))
  least.contents
}

let greatest = xs => {
  let greatest = ref(-.infinity)
  xs->Graph.values->Array.forEach(x => greatest := Math.max(greatest.contents, x))
  greatest.contents
}

let alignCoordinates = (xss, alignTo) => {
  let alignToMin = least(alignTo)
  let alignToMax = greatest(alignTo)
  for i in 0 to 3 {
    let xs = xss->Array.getUnsafe(i)
    if xs !== alignTo {
      let delta = Int.bitwiseAnd(i, 1) === 0 ? alignToMin -. least(xs) : alignToMax -. greatest(xs)
      if delta !== 0. {
        xss->Array.setUnsafe(i, xs->mapValues(x => x +. delta))
      }
    }
  }
}

let alignmentIndex = name =>
  switch name->String.toLowerCase {
  | "ul" => 0
  | "ur" => 1
  | "dl" => 2
  | "dr" => 3
  | _ => -1
  }

let balance = (xss, align) => {
  let result = Map.make()
  xss
  ->Array.getUnsafe(0)
  ->Map.forEachWithKey((_, v) => {
    let chosen = switch align {
    | Some(name) => alignmentIndex(name)
    | None => -1
    }
    let x = if chosen >= 0 {
      xss->Array.getUnsafe(chosen)->Graph.find(v)
    } else {
      let xs = xss->Array.map(xs => xs->floatOr0(v))
      xs->Array.sort((a, b) => a -. b)
      (xs->Array.getUnsafe(1) +. xs->Array.getUnsafe(2)) /. 2.
    }
    result->Map.set(v, x)
  })
  result
}

let positionX = (g: layoutGraph, corePath) => {
  let layering = Util.buildLayerMatrix(g)
  let conflicts = findType1Conflicts(g, layering)
  findType2Conflicts(g)->Map.forEachWithKey((conflictsV, v) =>
    conflicts->Map.set(v, conflictsV)
  )
  let xss = []
  let align = (layering, neighborsOf, right) => {
    let alignment = verticalAlignment(g, layering, conflicts, neighborsOf, corePath)
    let xs = horizontalCompaction(g, layering, alignment, right)
    xss->Array.push(right ? xs->mapValues(x => -.x) : xs)
  }
  let alignBoth = (layering, neighborsOf) => {
    align(layering, neighborsOf, false)
    align(layering->Array.map(reversed), neighborsOf, true)
  }
  alignBoth(layering, Graph.predecessors)
  alignBoth(layering->reversed, Graph.successors)
  alignCoordinates(xss, findSmallestWidthAlignment(g, xss))
  balance(xss, g.label.align)
}

let positionY = (g: layoutGraph) => {
  let layering = Util.buildLayerMatrix(g)
  let {ranksep, rankalign} = g.label
  let previousY = ref(0.)
  layering->Array.forEach(layer => {
    let maxHeight = ref(0.)
    layer->Array.forEach(v => {
      let {height} = g->Graph.node(v)
      if !(maxHeight.contents > height) {
        maxHeight := height
      }
    })
    let maxHeight = maxHeight.contents
    layer->Array.forEach(v => {
      let node = g->Graph.node(v)
      node.y = switch rankalign {
      | Top => previousY.contents +. node.height /. 2.
      | Bottom => previousY.contents +. maxHeight -. node.height /. 2.
      | Middle => previousY.contents +. maxHeight /. 2.
      }
    })
    previousY := previousY.contents +. (maxHeight +. ranksep)
  })
}

let run = (g: layoutGraph, corePath) => {
  let g = Util.asNonCompoundGraph(g)
  positionY(g)
  positionX(g, corePath)->Map.forEachWithKey((x, v) => (g->Graph.node(v)).x = x)
}
