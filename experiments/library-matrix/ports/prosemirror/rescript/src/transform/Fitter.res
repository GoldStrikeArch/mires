// Places the content of a slice into the gap between two positions. The content of each node that is
// open on the left can be placed on its own: `frontier` holds the open nodes at the end of what has
// been `placed`, starting with the ancestors of `from`, and is at last joined to `to`. What does not
// fit yet stays in `unplaced`; there, more nodes are opened, or dropped if that does not help.

open Model

/** An open node on the edge that content is placed at, and what it accepts next. */
type openNode = {parentType: nodeType, mutable match: contentMatch}

type t = {
  from: ResolvedPos.t,
  to: ResolvedPos.t,
  frontier: array<openNode>,
  mutable placed: fragment,
  mutable unplaced: Slice.t,
}

/** What makes content fit in a frontier node: nothing, nodes before it, or wrappers around it. */
type adjustment = Fits | Inject(fragment) | Wrap(array<nodeType>)

/** A place in the frontier for the content at `sliceDepth`. */
type place = {
  sliceDepth: int,
  frontierDepth: int,
  parent: option<node>,
  adjustment: adjustment,
}

let depth = fitter => fitter.frontier->Array.length - 1
let frontierAt = (fitter, depth) => fitter.frontier->Array.getUnsafe(depth)
let top = fitter => fitter->frontierAt(depth(fitter))

let make = (from, to, unplaced) => {
  let frontier = Array.fromInitializer(~length=ResolvedPos.depth(from) + 1, depth => {
    let node = from->ResolvedPos.node(depth)
    let match = node->Node.contentMatchAt(from->ResolvedPos.indexAfter(depth))
    {parentType: node.nodeType, match}
  })
  let placed = ref(Fragment.empty)
  for depth in ResolvedPos.depth(from) downto 1 {
    placed := Fragment.fromNode(from->ResolvedPos.node(depth)->Fragment.copy(placed.contents))
  }
  {from, to, frontier, placed: placed.contents, unplaced}
}

let firstChild = fragment => fragment->Fragment.child(0)

let rec dropFromFragment = (fragment, depth, count) =>
  if depth == 0 {
    fragment->Fragment.cutByIndex(count, Fragment.childCount(fragment))
  } else {
    let first = firstChild(fragment)
    let inner = content(first)->dropFromFragment(depth - 1, count)
    fragment->Fragment.replaceChild(0, first->Fragment.copy(inner))
  }

let rec addToFragment = (fragment, depth, added) =>
  if depth == 0 {
    fragment->Fragment.append(added)
  } else {
    let index = Fragment.childCount(fragment) - 1
    let last = fragment->Fragment.child(index)
    let inner = content(last)->addToFragment(depth - 1, added)
    fragment->Fragment.replaceChild(index, last->Fragment.copy(inner))
  }

let rec contentAt = (fragment, depth) =>
  depth == 0 ? fragment : content(firstChild(fragment))->contentAt(depth - 1)

/** Fills in what is missing before the content of the nodes that are open at the start. */
let rec closeNodeStart = (node: node, openStart, openEnd) =>
  if openStart <= 0 {
    node
  } else {
    let children = content(node)
    let children = if openStart > 1 {
      let openEnd = Fragment.childCount(children) == 1 ? openEnd - 1 : 0
      let first = firstChild(children)->closeNodeStart(openStart - 1, openEnd)
      children->Fragment.replaceChild(0, first)
    } else {
      children
    }
    let start = node.nodeType.contentMatch
    let filled = start->NodeType.fillBefore(children)->Option.getOrThrow->Fragment.append(children)
    if openEnd > 0 {
      node->Fragment.copy(filled)
    } else {
      let match = start->ContentMatch.matchFragment(filled)->Option.getOrThrow
      node->Fragment.copy(filled->Fragment.append(NodeType.fillToEnd(match)))
    }
  }

/** What to add to an open node so that the content of `to` at `depth` can follow, or with `after` only
    what comes after the child that `to` is in. */
let contentAfterFits = (to, depth, {parentType, match}, ~after) => {
  let node = to->ResolvedPos.node(depth)
  let index = after ? to->ResolvedPos.indexAfter(depth) : to->ResolvedPos.index(depth)
  let children = content(node)
  if (
    index == Fragment.childCount(children) &&
      !ContentMatch.compatibleContent(parentType, node.nodeType)
  ) {
    None
  } else {
    let allowsMarks = (node: node, i) => i < index || parentType->NodeType.allowsMarks(node.marks)
    match
    ->NodeType.fillBefore(children, ~toEnd=true, ~start=index)
    ->Option.filter(_ => children.nodes->Array.everyWithIndex(allowsMarks))
  }
}

let openFrontierNode = (fitter, nodeType, ~attrs=?, ~content=?) => {
  let top = top(fitter)

  // While closing there may be no match, as the fitted content was not counted; nothing reads it then.
  top.match = top.match->ContentMatch.matchType(nodeType)->Option.getOr(top.match)
  let node = nodeType->NodeType.create(~attrs?, ~content?)
  fitter.placed = fitter.placed->addToFragment(depth(fitter), Fragment.fromNode(node))
  fitter.frontier->Array.push({parentType: nodeType, match: nodeType.contentMatch})
}

let closeFrontierNode = fitter =>
  fitter.frontier
  ->Array.pop
  ->Option.forEach(({match}) => {
    let added = NodeType.fillToEnd(match)
    if Fragment.childCount(added) > 0 {
      fitter.placed = fitter.placed->addToFragment(fitter.frontier->Array.length, added)
    }
  })

let fitAt = ({parentType, match}, first: option<node>, parent: option<node>, ~wrapping) =>
  switch (first, parent) {
  | (Some(first), _) if wrapping =>
    match->ContentMatch.findWrapping(first.nodeType)->Option.map(types => Wrap(types))
  | (Some(first), _) =>
    match->ContentMatch.matchType(first.nodeType)->Option.isSome
      ? Some(Fits)
      : match->NodeType.fillBefore(Fragment.fromNode(first))->Option.map(fill => Inject(fill))
  | (None, Some(parent))
    if !wrapping && ContentMatch.compatibleContent(parentType, parent.nodeType) =>
    Some(Fits)
  | (None, _) => None
  }

let rec findPlace = (fitter, sliceDepth, ~wrapping) =>
  if sliceDepth < 0 {
    None
  } else {
    let unplaced = fitter.unplaced.content
    let parent = sliceDepth > 0 ? Some(firstChild(unplaced->contentAt(sliceDepth - 1))) : None
    let first = Fragment.firstChild(parent->Option.mapOr(unplaced, content))
    // When the parent itself would fit at a depth, its content does not belong further up.
    let parentFits = match =>
      parent->Option.mapOr(false, parent =>
        match->ContentMatch.matchType(parent.nodeType)->Option.isSome
      )
    let rec search = frontierDepth =>
      if frontierDepth < 0 {
        None
      } else {
        let openNode = fitter->frontierAt(frontierDepth)
        switch openNode->fitAt(first, parent, ~wrapping) {
        | Some(adjustment) => Some({sliceDepth, frontierDepth, parent, adjustment})
        | None if parentFits(openNode.match) => None
        | None => search(frontierDepth - 1)
        }
      }
    switch search(depth(fitter)) {
    | Some(_) as found => found
    | None => fitter->findPlace(sliceDepth - 1, ~wrapping)
    }
  }

/** How deep the slice can be entered without breaking an isolating node. */
let unisolatedDepth = (slice: Slice.t) => {
  let rec go = (depth, fragment, openEnd) =>
    if depth == slice.openStart {
      depth
    } else {
      let node = firstChild(fragment)
      let openEnd = Fragment.childCount(fragment) > 1 ? 0 : openEnd
      isIsolating(node) && openEnd <= depth ? depth : go(depth + 1, content(node), openEnd)
    }
  go(0, slice.content, slice.openEnd)
}

/** Wrapping is only tried when there is no place without it. */
let findFittable = fitter =>
  switch fitter->findPlace(unisolatedDepth(fitter.unplaced), ~wrapping=false) {
  | Some(_) as found => found
  | None => fitter->findPlace(fitter.unplaced.openStart, ~wrapping=true)
  }

/** How many nodes can be opened along one side of a fragment. */
let rec openDepth = (fragment, side) =>
  switch side(fragment) {
  | Some(child) if !isAtom(child.nodeType) => 1 + openDepth(content(child), side)
  | _ => 0
  }

let openMore = fitter => {
  let {content, openStart, openEnd} as slice = fitter.unplaced
  let opens = content->openDepth(Fragment.firstChild) > openStart
  if opens {
    let opensEnd = Slice.size(slice) > 1 && content->openDepth(Fragment.lastChild) > openEnd
    fitter.unplaced = {
      content,
      openStart: openStart + 1,
      openEnd: opensEnd ? openEnd + 1 : openEnd,
    }
  }
  opens
}

let dropNode = fitter => {
  let {content, openStart, openEnd} as slice = fitter.unplaced
  let inner = content->contentAt(openStart)
  fitter.unplaced = if Fragment.childCount(inner) <= 1 && openStart > 0 {
    let openAtEnd = content.size - openStart <= openStart + inner.size
    let depth = openStart - 1
    {
      content: content->dropFromFragment(depth, 1),
      openStart: depth,
      openEnd: openAtEnd ? depth : openEnd,
    }
  } else {
    {...slice, content: content->dropFromFragment(openStart, 1)}
  }
}

/** Opens the last of the added nodes, and `count` - 1 nodes at the end of it. */
let rec openAdded = (fitter, node: option<node>, count) =>
  switch node {
  | Some(node) if count > 0 =>
    let children = content(node)
    let match = node->Node.contentMatchAt(Fragment.childCount(children))
    fitter.frontier->Array.push({parentType: node.nodeType, match})
    fitter->openAdded(Fragment.lastChild(children), count - 1)
  | _ => ()
  }

let placeNodes = (fitter, {sliceDepth, frontierDepth, parent, adjustment}) => {
  while depth(fitter) > frontierDepth {
    closeFrontierNode(fitter)
  }
  let target = fitter->frontierAt(frontierDepth)
  let added = []
  switch adjustment {
  | Fits => ()
  | Wrap(types) => types->Array.forEach(nodeType => fitter->openFrontierNode(nodeType))
  | Inject(fill) =>
    added->Array.pushMany(fill.nodes)
    target.match = target.match->ContentMatch.matchFragment(fill)->Option.getOrThrow
  }

  let slice = fitter.unplaced
  let fragment = parent->Option.mapOr(slice.content, content)
  let count = Fragment.childCount(fragment)
  let openStart = slice.openStart - sliceDepth
  // How many nodes stay open at the end of the fragment: zero for the parent only, less for nothing.
  let openAtEnd = fragment.size + sliceDepth - (slice.content.size - slice.openEnd)
  let rec take = taken => {
    let next =
      fragment
      ->Fragment.maybeChild(taken)
      ->Option.flatMap(node =>
        target.match->ContentMatch.matchType(node.nodeType)->Option.map(match => (node, match))
      )
    switch next {
    | None => taken
    | Some((node, match)) =>
      let taken = taken + 1

      // Drop empty open nodes.
      if taken > 1 || openStart == 0 || content(node).size > 0 {
        target.match = match
        let node = node->Node.withMarks(target.parentType->NodeType.allowedMarks(node.marks))
        added->Array.push(
          node->closeNodeStart(taken == 1 ? openStart : 0, taken == count ? openAtEnd : -1),
        )
      }
      take(taken)
    }
  }
  let taken = take(0)
  let toEnd = taken == count
  let openAtEnd = toEnd ? openAtEnd : -1
  fitter.placed = fitter.placed->addToFragment(frontierDepth, Fragment.fromArray(added))

  // A node that was moved as a whole and is not open closes its frontier node.
  let isTopType = (parent: node) => parent.nodeType === top(fitter).parentType
  if toEnd && openAtEnd < 0 && parent->Option.mapOr(false, isTopType) && depth(fitter) > 0 {
    closeFrontierNode(fitter)
  }
  fitter->openAdded(added->Array.last, openAtEnd)
  fitter.unplaced = if !toEnd {
    {
      ...slice,
      content: slice.content->dropFromFragment(sliceDepth, taken),
      openStart: sliceDepth,
    }
  } else if sliceDepth == 0 {
    Slice.empty
  } else {
    let depth = sliceDepth - 1
    {
      content: slice.content->dropFromFragment(depth, 1),
      openStart: depth,
      openEnd: openAtEnd < 0 ? slice.openEnd : depth,
    }
  }
}

type closeLevel = {depth: int, fit: fragment, move: ResolvedPos.t}

/** The depth at which the frontier can be joined to a position, what to add there, and the position to
    go on from. */
let findCloseLevel = (fitter, to: ResolvedPos.t) => {
  let rec closesAbove = depth =>
    depth < 0 ||
      switch to->contentAfterFits(depth, fitter->frontierAt(depth), ~after=true) {
      | Some(fit) => Fragment.childCount(fit) == 0 && closesAbove(depth - 1)
      | None => false
      }
  let depthTo = ResolvedPos.depth(to)
  let rec search = depth =>
    if depth < 0 {
      None
    } else {
      let inner = depth + 1
      let dropInner = depth < depthTo && to->ResolvedPos.end(inner) == to.pos + (depthTo - inner)
      switch to->contentAfterFits(depth, fitter->frontierAt(depth), ~after=dropInner) {
      | Some(fit) if closesAbove(depth - 1) =>
        let move = dropInner
          ? ResolvedPos.doc(to)->ResolvedPos.resolve(to->ResolvedPos.after(inner))
          : to
        Some({depth, fit, move})
      | _ => search(depth - 1)
      }
    }
  search(Math.Int.min(depth(fitter), depthTo))
}

/** Where the inline content after `to` ends, if it has to move into the frontier's textblock. */
let mustMoveInline = fitter => {
  let {to} = fitter
  let top = top(fitter)
  let depthTo = ResolvedPos.depth(to)
  let joinsTop = () =>
    depthTo == depth(fitter) &&
      fitter->findCloseLevel(to)->Option.mapOr(false, level => level.depth == depth(fitter))
  let moves =
    isTextblock(ResolvedPos.parent(to).nodeType) &&
    isTextblock(top.parentType) &&
    to->contentAfterFits(depthTo, top, ~after=false)->Option.isSome &&
    !joinsTop()
  let rec leave = (depth, after) =>
    depth > 1 && after == to->ResolvedPos.end(depth - 1) ? leave(depth - 1, after + 1) : after
  moves ? Some(leave(depthTo, to->ResolvedPos.after(depthTo))) : None
}

let close = (fitter, to) =>
  fitter
  ->findCloseLevel(to)
  ->Option.map(({depth: level, fit, move}) => {
    while depth(fitter) > level {
      closeFrontierNode(fitter)
    }
    if Fragment.childCount(fit) > 0 {
      fitter.placed = fitter.placed->addToFragment(level, fit)
    }
    for depth in level + 1 to ResolvedPos.depth(move) {
      let node = move->ResolvedPos.node(depth)
      let added =
        node.nodeType.contentMatch
        ->NodeType.fillBefore(content(node), ~toEnd=true, ~start=move->ResolvedPos.index(depth))
        ->Option.getOrThrow
      fitter->openFrontierNode(node.nodeType, ~attrs=node.attrs, ~content=added)
    }
    move
  })

/** Drops the nodes around the content that are open on both sides. */
let rec closeSides = (slice: Slice.t): Slice.t =>
  if slice.openStart > 0 && slice.openEnd > 0 && Fragment.childCount(slice.content) == 1 {
    closeSides({
      content: content(firstChild(slice.content)),
      openStart: slice.openStart - 1,
      openEnd: slice.openEnd - 1,
    })
  } else {
    slice
  }

let fit = fitter => {
  while Slice.size(fitter.unplaced) > 0 {
    switch findFittable(fitter) {
    | Some(place) => fitter->placeNodes(place)
    | None =>
      if !openMore(fitter) {
        dropNode(fitter)
      }
    }
  }
  // Inline content after both the frontier and `to` has to move into the frontier's textblock. The
  // step is then a ReplaceAround, and the fitting goes on to the end of the textblock around `to`.
  let {from, to} = fitter
  let moveInline = mustMoveInline(fitter)
  let depthFrom = ResolvedPos.depth(from)
  let placedSize = fitter.placed.size - depth(fitter) - depthFrom
  let target = moveInline->Option.mapOr(to, ResolvedPos.resolve(ResolvedPos.doc(from), _))
  fitter
  ->close(target)
  ->Option.flatMap(end => {
    let slice = closeSides({
      content: fitter.placed,
      openStart: depthFrom,
      openEnd: ResolvedPos.depth(end),
    })
    switch moveInline {
    | Some(moved) =>
      Some(
        Step.ReplaceAround({
          from: from.pos,
          to: moved,
          gapFrom: to.pos,
          gapTo: to->ResolvedPos.end(ResolvedPos.depth(to)),
          slice,
          insert: placedSize,
          structure: false,
        }),
      )
    | None if Slice.size(slice) > 0 || from.pos != to.pos =>
      Some(Step.replace(from.pos, end.pos, slice))
    | None => None
    }
  })
}

let fitsTrivially = (from, to, slice: Slice.t) => {
  let start = at => at->ResolvedPos.start(ResolvedPos.depth(at))
  slice.openStart == 0 &&
  slice.openEnd == 0 &&
  start(from) == start(to) &&
  ResolvedPos.parent(from)->Node.canReplace(
    ResolvedPos.parentIndex(from),
    ResolvedPos.parentIndex(to),
    ~replacement=slice.content,
  )
}

/** The step that replaces a range by the parts of a slice that fit there. None if nothing changes. */
let replaceStep = (doc, from, to, slice) =>
  if from == to && Slice.size(slice) == 0 {
    None
  } else {
    let start = doc->ResolvedPos.resolve(from)
    let end = doc->ResolvedPos.resolve(to)
    fitsTrivially(start, end, slice)
      ? Some(Step.replace(from, to, slice))
      : fit(make(start, end, slice))
  }
