// A position with the nodes around it.

open Model

/** An ancestor of a position, the index of the child it points at, and where that child starts. */
type level = {node: node, index: int, offset: int}
type t = {pos: int, path: array<level>, parentOffset: int}

let resolveUncached = (doc, pos) => {
  if pos < 0 || pos > content(doc).size {
    Errors.range(`Position ${pos->Int.toString} out of range`)
  }
  let path = []
  let rec go = (node, start, parentOffset) => {
    let (index, offset) = content(node)->Fragment.findIndex(parentOffset)
    let rest = parentOffset - offset
    path->Array.push({node, index, offset: start + offset})
    switch content(node)->Fragment.maybeChild(index) {
    | Some({body: Children(_)} as child) if rest > 0 => go(child, start + offset + 1, rest - 1)
    | _ => {pos, path, parentOffset}
    }
  }
  go(doc, 0, pos)
}

/** The last positions that were resolved in a document. */
type cache = {positions: array<t>, mutable oldest: int}

let cacheSize = 12
let caches: WeakMap.t<node, cache> = WeakMap.make()

let cacheOf = doc =>
  switch caches->WeakMap.get(doc) {
  | Some(cache) => cache
  | None =>
    let cache = {positions: [], oldest: 0}
    caches->WeakMap.set(doc, cache)->WeakMap.ignore
    cache
  }

let resolve = (doc, pos) => {
  let cache = cacheOf(doc)
  switch cache.positions->Array.find(known => known.pos == pos) {
  | Some(known) => known
  | None =>
    let resolved = doc->resolveUncached(pos)
    cache.positions->Array.set(cache.oldest, resolved)
    cache.oldest = mod(cache.oldest + 1, cacheSize)
    resolved
  }
}

let depth = at => at.path->Array.length - 1
let level = (at, depth) => at.path->Array.getUnsafe(depth)
let node = (at, depth) => level(at, depth).node
let index = (at, depth) => level(at, depth).index
let doc = at => at->node(0)
let parent = at => at->node(depth(at))
let parentIndex = at => at->index(depth(at))
let textOffset = at => at.pos - level(at, depth(at)).offset
let indexAfter = (at, d) => at->index(d) + (d == depth(at) && textOffset(at) == 0 ? 0 : 1)
let start = (at, depth) => depth == 0 ? 0 : level(at, depth - 1).offset + 1
let end = (at, depth) => at->start(depth) + content(at->node(depth)).size

let before = (at, d) =>
  if d == 0 {
    Errors.range("There is no position before the top-level node")
  } else if d == depth(at) + 1 {
    at.pos
  } else {
    level(at, d - 1).offset
  }

let after = (at, d) =>
  if d == 0 {
    Errors.range("There is no position after the top-level node")
  } else if d == depth(at) + 1 {
    at.pos
  } else {
    level(at, d - 1).offset + nodeSize(at->node(d))
  }

let childAt = (at, index) => parent(at)->content->Fragment.maybeChild(index)

let nodeAfter = at => {
  let offset = textOffset(at)
  let child = at->childAt(parentIndex(at))
  offset == 0 ? child : child->Option.map(node => node->Fragment.cutNode(offset, nodeSize(node)))
}

let nodeBefore = at => {
  let offset = textOffset(at)
  offset == 0
    ? at->childAt(parentIndex(at) - 1)
    : at->childAt(parentIndex(at))->Option.map(node => node->Fragment.cutNode(0, offset))
}

/** The marks that text typed here gets. */
let marks = at => {
  let index = parentIndex(at)
  let continuing = (main: node, other: option<node>) =>
    main.marks->Array.filter(mark =>
      mark.markType.spec.inclusive != Some(false) ||
        other->Option.mapOr(false, other => mark->Mark.isInSet(other.marks))
    )
  switch (at->childAt(index - 1), at->childAt(index)) {
  | (_, Some(around)) if textOffset(at) > 0 => around.marks
  | (Some(before), after) => continuing(before, after)
  | (None, Some(after)) => continuing(after, None)
  | (None, None) => noMarks
  }
}

/** The deepest ancestor that `pos` is also in. */
let sharedDepth = (at, pos) => {
  let rec go = depth =>
    depth == 0 || (at->start(depth) <= pos && at->end(depth) >= pos) ? depth : go(depth - 1)
  go(depth(at))
}

let toString = at => {
  let levels =
    at.path
    ->Array.slice(~start=1)
    ->Array.mapWithIndex(({node}, i) => `${node.nodeType.name}_${at->index(i)->Int.toString}`)
  `${levels->Array.join("/")}:${at.parentOffset->Int.toString}`
}
