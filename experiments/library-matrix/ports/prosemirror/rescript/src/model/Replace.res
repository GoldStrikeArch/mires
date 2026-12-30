// Replaces a part of a document by a slice, and joins the nodes that are open on both sides.

open Model

let checkJoin = (main: node, sub: node) =>
  if !ContentMatch.compatibleContent(sub.nodeType, main.nodeType) {
    throw(Errors.ReplaceError(`Cannot join ${sub.nodeType.name} onto ${main.nodeType.name}`))
  }

let joinable = (before, after, depth) => {
  let node = before->ResolvedPos.node(depth)
  checkJoin(node, after->ResolvedPos.node(depth))
  node
}

let close = (node: node, content) => {
  if !(node.nodeType->NodeType.validContent(content)) {
    throw(Errors.ReplaceError(`Invalid content for node ${node.nodeType.name}`))
  }
  node->Fragment.copy(content)
}

let pushSome = (nodes, node) => node->Option.forEach(Fragment.push(nodes, _))

/** Adds the children of the node at `depth` that are after `start` and before `end`. */
let addRange = (nodes, ~start: option<ResolvedPos.t>=?, ~end: option<ResolvedPos.t>=?, depth) =>
  switch end->Option.orElse(start) {
  | None => ()
  | Some(at) =>
    let {nodes: children} = at->ResolvedPos.node(depth)->content
    let startIndex = switch start {
    | None => 0
    | Some(start) =>
      let index = start->ResolvedPos.index(depth)
      if ResolvedPos.depth(start) > depth {
        index + 1
      } else if ResolvedPos.textOffset(start) > 0 {
        nodes->pushSome(ResolvedPos.nodeAfter(start))
        index + 1
      } else {
        index
      }
    }
    let endIndex = end->Option.mapOr(children->Array.length, ResolvedPos.index(_, depth))
    for i in startIndex to endIndex - 1 {
      nodes->Fragment.push(children->Array.getUnsafe(i))
    }
    switch end {
    | Some(end) if ResolvedPos.depth(end) == depth && ResolvedPos.textOffset(end) > 0 =>
      nodes->pushSome(ResolvedPos.nodeBefore(end))
    | _ => ()
    }
  }

let rec replaceTwoWay = (from, to, depth) => {
  let nodes = []
  nodes->addRange(~end=from, depth)
  if ResolvedPos.depth(from) > depth {
    let node = joinable(from, to, depth + 1)
    nodes->Fragment.push(node->close(replaceTwoWay(from, to, depth + 1)))
  }
  nodes->addRange(~start=to, depth)
  Fragment.make(nodes)
}

let rec replaceThreeWay = (from, start, end, to, depth) => {
  let inner = depth + 1
  let openStart = ResolvedPos.depth(from) > depth ? Some(joinable(from, start, inner)) : None
  let openEnd = ResolvedPos.depth(to) > depth ? Some(joinable(end, to, inner)) : None
  let nodes = []
  nodes->addRange(~end=from, depth)
  switch (openStart, openEnd) {
  | (Some(left), Some(right)) if start->ResolvedPos.index(depth) == end->ResolvedPos.index(depth) =>
    checkJoin(left, right)
    nodes->Fragment.push(left->close(replaceThreeWay(from, start, end, to, inner)))
  | _ =>
    openStart->Option.forEach(node =>
      nodes->Fragment.push(node->close(replaceTwoWay(from, start, inner)))
    )
    nodes->addRange(~start, ~end, depth)
    openEnd->Option.forEach(node =>
      nodes->Fragment.push(node->close(replaceTwoWay(end, to, inner)))
    )
  }
  nodes->addRange(~start=to, depth)
  Fragment.make(nodes)
}

/** Wraps the slice in the ancestors it goes into, so that its ends resolve to the same depths. */
let prepareSlice = (slice: Slice.t, along) => {
  let extra = ResolvedPos.depth(along) - slice.openStart
  let node = ref(along->ResolvedPos.node(extra)->Fragment.copy(slice.content))
  for depth in extra - 1 downto 0 {
    node := along->ResolvedPos.node(depth)->Fragment.copy(Fragment.fromNode(node.contents))
  }
  let node = node.contents
  (
    node->ResolvedPos.resolveUncached(slice.openStart + extra),
    node->ResolvedPos.resolveUncached(content(node).size - slice.openEnd - extra),
  )
}

let rec replaceOuter = (from: ResolvedPos.t, to: ResolvedPos.t, slice: Slice.t, depth) => {
  let index = from->ResolvedPos.index(depth)
  let node = from->ResolvedPos.node(depth)
  if index == to->ResolvedPos.index(depth) && depth < ResolvedPos.depth(from) - slice.openStart {
    let inner = replaceOuter(from, to, slice, depth + 1)
    node->Fragment.copy(content(node)->Fragment.replaceChild(index, inner))
  } else if slice.content.size == 0 {
    node->close(replaceTwoWay(from, to, depth))
  } else if (
    slice.openStart == 0 &&
    slice.openEnd == 0 &&
    ResolvedPos.depth(from) == depth &&
    ResolvedPos.depth(to) == depth
  ) {
    let content = content(node)
    node->close(
      content
      ->Fragment.cut(0, ~to=from.parentOffset)
      ->Fragment.append(slice.content)
      ->Fragment.append(content->Fragment.cut(to.parentOffset)),
    )
  } else {
    let (start, end) = slice->prepareSlice(from)
    node->close(replaceThreeWay(from, start, end, to, depth))
  }
}

let replace = (doc, from, to, slice: Slice.t) => {
  let from = doc->ResolvedPos.resolve(from)
  let to = doc->ResolvedPos.resolve(to)
  if slice.openStart > ResolvedPos.depth(from) {
    throw(Errors.ReplaceError("Inserted content deeper than insertion position"))
  }
  if ResolvedPos.depth(from) - slice.openStart != ResolvedPos.depth(to) - slice.openEnd {
    throw(Errors.ReplaceError("Inconsistent open depths"))
  }
  replaceOuter(from, to, slice, 0)
}
