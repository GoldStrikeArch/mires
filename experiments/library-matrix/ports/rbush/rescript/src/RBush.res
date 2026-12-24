// rbush 4.0.1. Items and nodes both start with the four fields of a box, so a zero-cost record
// coercion (`:>`) passes either one to the box functions, as the original passes any object.

open Quickselect

type box = {mutable minX: float, mutable minY: float, mutable maxX: float, mutable maxY: float}

type item = {...box, id: int}

type rec node = {...box, height: int, children: children}
and children = Items(array<item>) | Nodes(array<node>)

type t = {maxEntries: int, minEntries: int, mutable data: node}

/** `Array.prototype.splice(start)`: removes and returns the tail. */
@send
external spliceTail: (array<'a>, int) => array<'a> = "splice"

let emptyBox = () => {minX: infinity, minY: infinity, maxX: neg_infinity, maxY: neg_infinity}

let createNode = (children, height) => {
  children,
  height,
  minX: infinity,
  minY: infinity,
  maxX: neg_infinity,
  maxY: neg_infinity,
}

let extend = (a: box, b: box) => {
  a.minX = Math.min(a.minX, b.minX)
  a.minY = Math.min(a.minY, b.minY)
  a.maxX = Math.max(a.maxX, b.maxX)
  a.maxY = Math.max(a.maxY, b.maxY)
}

let compareMinX = (a: item, b: item) => a.minX -. b.minX
let compareMinY = (a: item, b: item) => a.minY -. b.minY
let compareNodeMinX = (a: node, b: node) => a.minX -. b.minX
let compareNodeMinY = (a: node, b: node) => a.minY -. b.minY

let bboxArea = (a: box) => (a.maxX -. a.minX) *. (a.maxY -. a.minY)
let bboxMargin = (a: box) => a.maxX -. a.minX +. (a.maxY -. a.minY)

let enlargedArea = (a: box, b: box) =>
  (Math.max(b.maxX, a.maxX) -. Math.min(b.minX, a.minX)) *.
  (Math.max(b.maxY, a.maxY) -. Math.min(b.minY, a.minY))

let intersectionArea = (a: box, b: box) => {
  let minX = Math.max(a.minX, b.minX)
  let minY = Math.max(a.minY, b.minY)
  let maxX = Math.min(a.maxX, b.maxX)
  let maxY = Math.min(a.maxY, b.maxY)
  Math.max(0., maxX -. minX) *. Math.max(0., maxY -. minY)
}

let contains = (a: box, b: box) =>
  a.minX <= b.minX && a.minY <= b.minY && b.maxX <= a.maxX && b.maxY <= a.maxY

let intersects = (a: box, b: box) =>
  b.minX <= a.maxX && b.minY <= a.maxY && b.maxX >= a.minX && b.maxY >= a.minY

let childCount = node =>
  switch node.children {
  | Items(items) => Array.length(items)
  | Nodes(nodes) => Array.length(nodes)
  }

/** Extends `dest` with the boxes of the node's children from k to p-1. */
let extendRange = (dest, node, k, p) =>
  switch node.children {
  | Items(items) =>
    for i in k to p - 1 {
      extend(dest, (items->Array.getUnsafe(i) :> box))
    }
  | Nodes(nodes) =>
    for i in k to p - 1 {
      extend(dest, (nodes->Array.getUnsafe(i) :> box))
    }
  }

/** Min bounding rectangle of node children from k to p-1. */
let distBBox = (node, k, p) => {
  let dest = emptyBox()
  extendRange(dest, node, k, p)
  dest
}

/** Calculates the node's bbox from bboxes of its children. */
let calcBBox = node => {
  node.minX = infinity
  node.minY = infinity
  node.maxX = neg_infinity
  node.maxY = neg_infinity
  extendRange((node :> box), node, 0, childCount(node))
}

let make = maxEntries => {
  // max entries in a node is 9 by default; min node fill is 40% for best performance
  let maxEntries = Math.Int.max(4, maxEntries)
  {
    maxEntries,
    minEntries: Math.Int.max(2, Math.Int.ceil(Int.toFloat(maxEntries) *. 0.4)),
    data: createNode(Items([]), 1),
  }
}

let clear = tree => tree.data = createNode(Items([]), 1)

let collect = (node, result) => {
  let nodesToSearch = []
  let next = ref(Some(node))
  while next.contents !== None {
    switch (next.contents->Option.getUnsafe).children {
    | Items(items) => result->Array.pushMany(items)
    | Nodes(nodes) => nodesToSearch->Array.pushMany(nodes)
    }
    next := nodesToSearch->Array.pop
  }
}

let all = tree => {
  let result = []
  collect(tree.data, result)
  result
}

let search = (tree, bbox: box) => {
  let result = []
  if intersects(bbox, (tree.data :> box)) {
    let nodesToSearch = []
    let next = ref(Some(tree.data))
    while next.contents !== None {
      switch (next.contents->Option.getUnsafe).children {
      | Items(items) =>
        for i in 0 to Array.length(items) - 1 {
          let child = items->Array.getUnsafe(i)
          if intersects(bbox, (child :> box)) {
            result->Array.push(child)
          }
        }
      | Nodes(nodes) =>
        for i in 0 to Array.length(nodes) - 1 {
          let child = nodes->Array.getUnsafe(i)
          if intersects(bbox, (child :> box)) {
            if contains(bbox, (child :> box)) {
              collect(child, result)
            } else {
              nodesToSearch->Array.push(child)
            }
          }
        }
      }
      next := nodesToSearch->Array.pop
    }
  }
  result
}

let collides = (tree, bbox: box) => {
  let found = ref(false)
  if intersects(bbox, (tree.data :> box)) {
    let nodesToSearch = []
    let next = ref(Some(tree.data))
    while !found.contents && next.contents !== None {
      switch (next.contents->Option.getUnsafe).children {
      | Items(items) =>
        let i = ref(0)
        while !found.contents && i.contents < Array.length(items) {
          found := intersects(bbox, (items->Array.getUnsafe(i.contents) :> box))
          i := i.contents + 1
        }
      | Nodes(nodes) =>
        let i = ref(0)
        while !found.contents && i.contents < Array.length(nodes) {
          let child = nodes->Array.getUnsafe(i.contents)
          if intersects(bbox, (child :> box)) {
            if contains(bbox, (child :> box)) {
              found := true
            } else {
              nodesToSearch->Array.push(child)
            }
          }
          i := i.contents + 1
        }
      }
      next := nodesToSearch->Array.pop
    }
  }
  found.contents
}

let rec build = (tree, items, left, right, height) => {
  let n = right - left + 1
  let m = tree.maxEntries

  if n <= m {
    // reached leaf level; return leaf
    let node = createNode(Items(items->Array.slice(~start=left, ~end=right + 1)), 1)
    calcBBox(node)
    node
  } else {
    let count = Int.toFloat(n)
    let (height, m) = if height === 0 {
      // target height of the bulk-loaded tree
      let base = Int.toFloat(m)
      let height = Math.ceil(Math.log(count) /. Math.log(base))
      // target number of root entries to maximize storage utilization
      (Float.toInt(height), Math.ceil(count /. Math.pow(base, ~exp=height -. 1.)))
    } else {
      (height, Int.toFloat(m))
    }

    let children = []
    let node = createNode(Nodes(children), height)

    // split the items into M mostly square tiles
    let n2 = Math.Int.ceil(count /. m)
    let n1 = n2 * Math.Int.ceil(Math.sqrt(m))

    multiSelect(items, left, right, n1, compareMinX)

    let i = ref(left)
    while i.contents <= right {
      let right2 = Math.Int.min(i.contents + n1 - 1, right)

      multiSelect(items, i.contents, right2, n2, compareMinY)

      let j = ref(i.contents)
      while j.contents <= right2 {
        let right3 = Math.Int.min(j.contents + n2 - 1, right2)

        // pack each entry recursively
        children->Array.push(build(tree, items, j.contents, right3, height - 1))
        j := j.contents + n2
      }
      i := i.contents + n1
    }

    calcBBox(node)
    node
  }
}

/** Descends to `level` (or a leaf), saving all nodes along the way in `path`. */
let chooseSubtree = (bbox: box, node, level, path) => {
  let node = ref(node)
  let descending = ref(true)
  while descending.contents {
    path->Array.push(node.contents)
    switch node.contents.children {
    | Nodes(nodes) if Array.length(path) - 1 !== level =>
      let minArea = ref(infinity)
      let minEnlargement = ref(infinity)
      let target = ref(nodes->Array.getUnsafe(0))

      for i in 0 to Array.length(nodes) - 1 {
        let child = nodes->Array.getUnsafe(i)
        let area = bboxArea((child :> box))
        let enlargement = enlargedArea(bbox, (child :> box)) -. area

        // choose entry with the least area enlargement
        if enlargement < minEnlargement.contents {
          minEnlargement := enlargement
          minArea := (area < minArea.contents ? area : minArea.contents)
          target := child
        } else if enlargement === minEnlargement.contents {
          // otherwise choose one with the smallest area
          if area < minArea.contents {
            minArea := area
            target := child
          }
        }
      }
      node := target.contents
    | _ => descending := false
    }
  }
  node.contents
}

/** Total margin of all possible split distributions where each node is at least m full. */
let allDistMargin = (node, children: array<'a>, m, count, compare, bboxOf: 'a => box) => {
  children->Array.sort(compare)

  let leftBBox = distBBox(node, 0, m)
  let rightBBox = distBBox(node, count - m, count)
  let margin = ref(bboxMargin(leftBBox) +. bboxMargin(rightBBox))

  for i in m to count - m - 1 {
    extend(leftBBox, bboxOf(children->Array.getUnsafe(i)))
    margin := margin.contents +. bboxMargin(leftBBox)
  }

  for i in count - m - 1 downto m {
    extend(rightBBox, bboxOf(children->Array.getUnsafe(i)))
    margin := margin.contents +. bboxMargin(rightBBox)
  }

  margin.contents
}

/** Sorts node children by the best axis for split. */
let chooseSplitAxis = (node, m, count) => {
  let sortBest = (children, compareMinX, compareMinY, bboxOf) => {
    let xMargin = allDistMargin(node, children, m, count, compareMinX, bboxOf)
    let yMargin = allDistMargin(node, children, m, count, compareMinY, bboxOf)

    // if total distributions margin value is minimal for x, sort by minX,
    // otherwise it's already sorted by minY
    if xMargin < yMargin {
      children->Array.sort(compareMinX)
    }
  }
  switch node.children {
  | Items(items) => sortBest(items, compareMinX, compareMinY, item => (item :> box))
  | Nodes(nodes) => sortBest(nodes, compareNodeMinX, compareNodeMinY, node => (node :> box))
  }
}

let chooseSplitIndex = (node, m, count) => {
  let index = ref(0)
  let minOverlap = ref(infinity)
  let minArea = ref(infinity)

  for i in m to count - m {
    let bbox1 = distBBox(node, 0, i)
    let bbox2 = distBBox(node, i, count)

    let overlap = intersectionArea(bbox1, bbox2)
    let area = bboxArea(bbox1) +. bboxArea(bbox2)

    // choose distribution with minimum overlap
    if overlap < minOverlap.contents {
      minOverlap := overlap
      index := i
      minArea := (area < minArea.contents ? area : minArea.contents)
    } else if overlap === minOverlap.contents {
      // otherwise choose distribution with minimum area
      if area < minArea.contents {
        minArea := area
        index := i
      }
    }
  }

  index.contents !== 0 ? index.contents : count - m
}

let splitRoot = (tree, node, newNode) => {
  tree.data = createNode(Nodes([node, newNode]), node.height + 1)
  calcBBox(tree.data)
}

/** Appends a node to the children of an inner node. */
let pushNode = (parent, node) =>
  switch parent.children {
  | Nodes(nodes) => nodes->Array.push(node)
  | Items(_) => JsError.throwWithMessage("a leaf cannot hold a node")
  }

/** Splits an overflowed node into two. */
let split = (tree, insertPath, level) => {
  let node = insertPath->Array.getUnsafe(level)
  let count = childCount(node)
  let m = tree.minEntries

  chooseSplitAxis(node, m, count)

  let splitIndex = chooseSplitIndex(node, m, count)

  let tail = switch node.children {
  | Items(items) => Items(items->spliceTail(splitIndex))
  | Nodes(nodes) => Nodes(nodes->spliceTail(splitIndex))
  }
  let newNode = createNode(tail, node.height)

  calcBBox(node)
  calcBBox(newNode)

  if level > 0 {
    pushNode(insertPath->Array.getUnsafe(level - 1), newNode)
  } else {
    splitRoot(tree, node, newNode)
  }
}

/** Splits on node overflow, propagating upwards, then adjusts bboxes along the insertion path. */
let settle = (tree, bbox: box, insertPath, level) => {
  let level = ref(level)
  while (
    level.contents >= 0 &&
      childCount(insertPath->Array.getUnsafe(level.contents)) > tree.maxEntries
  ) {
    split(tree, insertPath, level.contents)
    level := level.contents - 1
  }

  for i in level.contents downto 0 {
    extend((insertPath->Array.getUnsafe(i) :> box), bbox)
  }
}

let insert = (tree, item: item) => {
  let bbox = (item :> box)
  let level = tree.data.height - 1
  let insertPath = []

  // find the best node for accommodating the item, saving all nodes along the path too
  let node = chooseSubtree(bbox, tree.data, level, insertPath)

  // put the item into the node
  switch node.children {
  | Items(items) => items->Array.push(item)
  | Nodes(_) => JsError.throwWithMessage("an inner node cannot hold an item")
  }
  extend((node :> box), bbox)

  settle(tree, bbox, insertPath, level)
}

let insertNode = (tree, node: node, level) => {
  let bbox = (node :> box)
  let insertPath = []
  let target = chooseSubtree(bbox, tree.data, level, insertPath)
  pushNode(target, node)
  extend((target :> box), bbox)
  settle(tree, bbox, insertPath, level)
}

let load = (tree, data) =>
  if Array.length(data) === 0 {
    ()
  } else if Array.length(data) < tree.minEntries {
    for i in 0 to Array.length(data) - 1 {
      tree->insert(data->Array.getUnsafe(i))
    }
  } else {
    // recursively build the tree with the given data from scratch using OMT algorithm
    let node = build(tree, data->Array.copy, 0, Array.length(data) - 1, 0)

    if childCount(tree.data) === 0 {
      // save as is if tree is empty
      tree.data = node
    } else if tree.data.height === node.height {
      // split root if trees have the same height
      splitRoot(tree, tree.data, node)
    } else {
      let node = if tree.data.height < node.height {
        // swap trees if inserted one is bigger
        let tmpNode = tree.data
        tree.data = node
        tmpNode
      } else {
        node
      }

      // insert the small tree into the large tree at appropriate level
      insertNode(tree, node, tree.data.height - node.height - 1)
    }
  }

/** Goes through the path, removing empty nodes and updating bboxes. */
let condense = (tree, path) =>
  for i in Array.length(path) - 1 downto 0 {
    let node = path->Array.getUnsafe(i)
    if childCount(node) === 0 {
      if i > 0 {
        switch (path->Array.getUnsafe(i - 1)).children {
        | Nodes(siblings) =>
          siblings->Array.splice(~start=siblings->Array.indexOf(node), ~remove=1, ~insert=[])
        | Items(_) => ()
        }
      } else {
        clear(tree)
      }
    } else {
      calcBBox(node)
    }
  }

let remove = (tree, item: item) => {
  let bbox = (item :> box)
  let path = []
  let indexes = []
  let node = ref(Some(tree.data))
  let parent = ref(None)
  let i = ref(0)
  let goingUp = ref(false)
  let removed = ref(false)

  // depth-first iterative tree traversal
  while !removed.contents && (node.contents !== None || Array.length(path) > 0) {
    if node.contents === None {
      // go up
      node := path->Array.pop
      parent := path->Array.get(Array.length(path) - 1)
      i := indexes->Array.pop->Option.getUnsafe
      goingUp := true
    }
    let current = node.contents->Option.getUnsafe

    let goingDown = switch current.children {
    | Items(items) =>
      // check current node
      let index = items->Array.indexOf(item)
      if index !== -1 {
        // item found, remove the item and condense tree upwards
        items->Array.splice(~start=index, ~remove=1, ~insert=[])
        path->Array.push(current)
        condense(tree, path)
        removed := true
      }
      false
    | Nodes(nodes) =>
      if !goingUp.contents && contains((current :> box), bbox) {
        // go down
        path->Array.push(current)
        indexes->Array.push(i.contents)
        i := 0
        parent := Some(current)
        node := nodes->Array.get(0)
        true
      } else {
        false
      }
    }

    if !goingDown && !removed.contents {
      switch parent.contents {
      | Some({children: Nodes(siblings)}) =>
        // go right
        i := i.contents + 1
        node := siblings->Array.get(i.contents)
        goingUp := false
      | _ => node := None // nothing found
      }
    }
  }
}
