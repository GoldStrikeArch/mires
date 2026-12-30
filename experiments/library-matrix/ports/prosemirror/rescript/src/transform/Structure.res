// Changes to the block structure of a document, and the checks whether they are possible.

open Model

/** A node to make: its type and attributes. */
type specifier = {nodeType: nodeType, attrs?: attrs}

let depth = ResolvedPos.depth
let childCount = node => Fragment.childCount(content(node))

let around = (tr, ~from, ~to, ~gapFrom, ~gapTo, slice, ~insert=1) =>
  tr->Transform.step(ReplaceAround({from, to, gapFrom, gapTo, slice, insert, structure: true}))

let canCut = (node, start, end) =>
  (start == 0 || node->Node.canReplace(start, childCount(node))) &&
    (end == childCount(node) || node->Node.canReplace(0, end))

/** The depth that the content of a range can be lifted to. */
let liftTarget = (range: NodeRange.t) => {
  let lifted =
    content(NodeRange.parent(range))->Fragment.cutByIndex(
      NodeRange.startIndex(range),
      NodeRange.endIndex(range),
    )
  let rec search = (depth, contentBefore, contentAfter) => {
    let node = range.from->ResolvedPos.node(depth)
    let index = range.from->ResolvedPos.index(depth) + contentBefore
    let endIndex = range.to->ResolvedPos.indexAfter(depth) - contentAfter
    if depth < range.depth && node->Node.canReplace(index, endIndex, ~replacement=lifted) {
      Some(depth)
    } else if depth == 0 || isIsolating(node) || !(node->canCut(index, endIndex)) {
      None
    } else {
      search(
        depth - 1,
        index > 0 ? 1 : contentBefore,
        endIndex < childCount(node) ? 1 : contentAfter,
      )
    }
  }
  search(range.depth, 0, 0)
}

/** Moves the content of a range out of its parents up to depth `target`, splitting them where
    needed. */
let lift = (tr, {from, to, depth} as range: NodeRange.t, target) => {
  let gapFrom = NodeRange.start(range)
  let gapTo = NodeRange.end(range)

  // Returns the copies of the split parents, how many those are, and how many parents end at the
  // range.
  let splitParents = (at, splits) => {
    let copies = ref(Fragment.empty)
    let opened = ref(0)
    let closed = ref(0)
    for d in depth downto target + 1 {
      if opened.contents > 0 || splits(d) {
        copies := Fragment.fromNode(at->ResolvedPos.node(d)->Fragment.copy(copies.contents))
        opened := opened.contents + 1
      } else {
        closed := closed.contents + 1
      }
    }
    (copies.contents, opened.contents, closed.contents)
  }
  let (before, openStart, closedBefore) = from->splitParents(d => from->ResolvedPos.index(d) > 0)
  let (after, openEnd, closedAfter) =
    to->splitParents(d => to->ResolvedPos.after(d + 1) < to->ResolvedPos.end(d))
  tr->around(
    ~from=gapFrom - closedBefore,
    ~to=gapTo + closedAfter,
    ~gapFrom,
    ~gapTo,
    {content: before->Fragment.append(after), openStart, openEnd},
    ~insert=before.size - openStart,
  )
}

let findWrappingOutside = (range, nodeType) => {
  let parent = NodeRange.parent(range)
  let start = NodeRange.startIndex(range)
  parent
  ->Node.contentMatchAt(start)
  ->ContentMatch.findWrapping(nodeType)
  ->Option.filter(around => {
    let outer = around->Array.get(0)->Option.getOr(nodeType)
    parent->Node.canReplaceWith(start, NodeRange.endIndex(range), outer)
  })
}

let findWrappingInside = (range, nodeType) => {
  let children = content(NodeRange.parent(range))
  let start = NodeRange.startIndex(range)
  let end = NodeRange.endIndex(range)
  nodeType.contentMatch
  ->ContentMatch.findWrapping(Fragment.child(children, start).nodeType)
  ->Option.filter(inside => {
    let last = inside->Array.last->Option.getOr(nodeType)
    last.contentMatch->ContentMatch.matchFragment(children, ~start, ~end)->Node.endsValidly
  })
}

/** The wrappers that let a node of type `nodeType` be put around a range, including that node. */
let findWrapping = (range, nodeType, ~attrs=?) =>
  range
  ->findWrappingOutside(nodeType)
  ->Option.flatMap(around =>
    range
    ->findWrappingInside(nodeType)
    ->Option.map(inside => {
      let plain = nodeType => {nodeType: nodeType}
      around->Array.map(plain)->Array.concatMany([[{nodeType, ?attrs}], inside->Array.map(plain)])
    })
  )

let wrap = (tr, range, wrappers) => {
  let content = wrappers->Array.reduceRight(Fragment.empty, (inner, {nodeType, ?attrs}) => {
    if inner.size > 0 {
      let match = nodeType.contentMatch->ContentMatch.matchFragment(inner)
      if !Node.endsValidly(match) {
        Errors.range(
          "Wrapper type given to Transform.wrap does not form valid content of its parent wrapper",
        )
      }
    }
    Fragment.fromNode(nodeType->NodeType.create(~attrs?, ~content=inner))
  })
  let from = NodeRange.start(range)
  let to = NodeRange.end(range)
  let insert = wrappers->Array.length
  tr->around(~from, ~to, ~gapFrom=from, ~gapTo=to, Slice.closed(content), ~insert)
}

/** What happens to line breaks when content moves between nodes that treat them differently. */
type linebreaks = Unchanged | ToNewlines | ToNodes

let linebreaksInto = nodeType =>
  switch nodeType.schema.linebreakReplacement {
  | None => Unchanged
  | Some(replacement) =>
    let isSupported = nodeType.contentMatch->ContentMatch.matchType(replacement)->Option.isSome
    switch whitespace(nodeType) {
    | Pre if !isSupported => ToNewlines
    | Normal if isSupported => ToNodes
    | Pre | Normal => Unchanged
    }
  }

let isLinebreak = nodeType =>
  nodeType.schema.linebreakReplacement->Option.mapOr(false, replacement => replacement === nodeType)

let forEachChild = (node, f) => {
  let offset = ref(0)
  content(node).nodes->Array.forEach(child => {
    f(child, offset.contents)
    offset := offset.contents + nodeSize(child)
  })
}

let isNewline = unit => unit == 10 || unit == 13

let replaceNewlines = (tr: Transform.t, node: node, pos, mapFrom) => {
  let linebreak = node.nodeType.schema.linebreakReplacement->Option.getOrThrow
  node->forEachChild((child, offset) =>
    switch child.body {
    | Children(_) => ()
    | Text(text) =>
      for i in 0 to text->String.length - 1 {
        if isNewline(text->String.charCodeAtUnsafe(i)) {
          let start = tr.mapping->Mapping.slice(mapFrom)->Mapping.map(pos + 1 + offset + i)
          tr->Transform.replaceWith(start, start + 1, NodeType.create(linebreak))
        }
      }
    }
  )
}

let replaceLinebreaks = (tr: Transform.t, node: node, pos, mapFrom) =>
  node->forEachChild((child, offset) =>
    if isLinebreak(child.nodeType) {
      let start = tr.mapping->Mapping.slice(mapFrom)->Mapping.map(pos + 1 + offset)
      let newline = node.nodeType.schema->Schema.text("\n")
      tr->Transform.replaceWith(start, start + 1, newline)
    }
  )

/** Puts the content between two positions in `updated`, instead of in the node that it is in. */
let replaceMarkup = (tr, from, to, updated) =>
  tr->around(~from, ~to, ~gapFrom=from + 1, ~gapTo=to - 1, Slice.fromNode(updated))

let canChangeType = (doc, pos, nodeType) => {
  let at = doc->ResolvedPos.resolve(pos)
  let index = ResolvedPos.parentIndex(at)
  ResolvedPos.parent(at)->Node.canReplaceWith(index, index + 1, nodeType)
}

let changeBlockType = (tr: Transform.t, node: node, pos, nodeType, attrs, mapFrom) => {
  let linebreaks = linebreaksInto(nodeType)
  if linebreaks == ToNewlines {
    tr->replaceLinebreaks(node, pos, mapFrom)
  }
  tr->MarkRange.clearIncompatible(
    tr.mapping->Mapping.slice(mapFrom)->Mapping.map(pos),
    nodeType,
    nodeType.contentMatch,
    ~clearNewlines=linebreaks == Unchanged,
  )
  let mapping = tr.mapping->Mapping.slice(mapFrom)
  let updated = nodeType->NodeType.create(~attrs?, ~marks=node.marks)
  tr->replaceMarkup(mapping->Mapping.map(pos), mapping->Mapping.map(pos + nodeSize(node)), updated)
  if linebreaks == ToNodes {
    tr->replaceNewlines(node, pos, mapFrom)
  }
}

/** Changes the textblocks in a range to another type of textblock. */
let setBlockType = (tr: Transform.t, from, to, nodeType, ~attrs=?) => {
  if !isTextblock(nodeType) {
    Errors.range("Type given to setBlockType should be a textblock")
  }
  let mapFrom = tr.steps->Array.length
  tr.doc->Node.nodesBetween(~from, ~to, (node, pos, _) => {
    let changes =
      isTextblock(node.nodeType) &&
      !(node->Fragment.hasMarkup(nodeType, ~attrs?)) &&
      tr.doc->canChangeType(tr.mapping->Mapping.slice(mapFrom)->Mapping.map(pos), nodeType)
    if changes {
      tr->changeBlockType(node, pos, nodeType, attrs, mapFrom)
    }
    !changes
  })
}

/** Changes the type and attributes of the node at `pos`. */
let setNodeMarkup = (tr: Transform.t, pos, nodeType, ~attrs=?) =>
  switch tr.doc->Node.nodeAt(pos) {
  | None => Errors.range("No node at given position")
  | Some(node) =>
    let updated = nodeType->NodeType.create(~attrs?, ~marks=node.marks)
    let end = pos + nodeSize(node)
    if isLeaf(node.nodeType) {
      tr->Transform.replaceWith(pos, end, updated)
    } else if !(nodeType->NodeType.validContent(content(node))) {
      Errors.range(`Invalid content for node type ${nodeType.name}`)
    } else {
      tr->replaceMarkup(pos, end, updated)
    }
  }

/** The types that the parts after a split get, the outermost first; None keeps the type. */
type typesAfter = array<option<specifier>>

let typeAfter = (typesAfter: typesAfter, level) =>
  typesAfter->Array.get(level)->Option.flatMap(x => x)
let typeOr = (specifier, nodeType) =>
  specifier->Option.mapOr(nodeType, specifier => specifier.nodeType)

/** Whether the node at `pos` can be split `levels` levels up. */
let canSplit = (doc, pos, ~levels=1, ~typesAfter: typesAfter=[]) => {
  let at = doc->ResolvedPos.resolve(pos)
  let base = depth(at) - levels
  let rest = (node, index) => content(node)->Fragment.cutByIndex(index, childCount(node))
  let splitsInner = () => {
    let parent = ResolvedPos.parent(at)
    let index = ResolvedPos.parentIndex(at)
    let after = typesAfter->Array.last->Option.flatMap(x => x)->typeOr(parent.nodeType)
    !isIsolating(parent) &&
    parent->Node.canReplace(index, childCount(parent)) &&
    after->NodeType.validContent(parent->rest(index))
  }
  let rec splitsAt = d =>
    d == base || {
        let node = at->ResolvedPos.node(d)
        let index = at->ResolvedPos.index(d)
        let level = d - base - 1
        !isIsolating(node) && {
          let rest = switch typesAfter->typeAfter(level + 1) {
          | Some({nodeType, ?attrs}) =>
            node->rest(index)->Fragment.replaceChild(0, nodeType->NodeType.create(~attrs?))
          | None => node->rest(index)
          }
          let after = typesAfter->typeAfter(level)->typeOr(node.nodeType)
          node->Node.canReplace(index + 1, childCount(node)) &&
          after->NodeType.validContent(rest) &&
          splitsAt(d - 1)
        }
      }
  let splitsBase = () => {
    let index = at->ResolvedPos.indexAfter(base)
    let inner = ResolvedPos.node(at, base + 1).nodeType
    at
    ->ResolvedPos.node(base)
    ->Node.canReplaceWith(index, index, typesAfter->typeAfter(0)->typeOr(inner))
  }
  base >= 0 && splitsInner() && splitsAt(depth(at) - 1) && splitsBase()
}

let split = (tr: Transform.t, pos, ~levels=1, ~typesAfter: typesAfter=[]) => {
  let at = tr.doc->ResolvedPos.resolve(pos)
  let before = ref(Fragment.empty)
  let after = ref(Fragment.empty)
  for level in levels - 1 downto 0 {
    let node = at->ResolvedPos.node(depth(at) - levels + 1 + level)
    before := Fragment.fromNode(node->Fragment.copy(before.contents))
    after :=
      Fragment.fromNode(
        switch typesAfter->typeAfter(level) {
        | Some({nodeType, ?attrs}) => nodeType->NodeType.create(~attrs?, ~content=after.contents)
        | None => node->Fragment.copy(after.contents)
        },
      )
  }
  let content = before.contents->Fragment.append(after.contents)
  let slice: Slice.t = {content, openStart: levels, openEnd: levels}
  tr->Transform.step(Step.replace(pos, pos, slice, ~structure=true))
}

let canAppendWithLinebreaks = (a: node, b) => {
  let textType = a.nodeType.schema->Schema.nodeType("text")
  let append = (match, child: node) => {
    let childType = isLinebreak(child.nodeType) ? textType : child.nodeType
    match
    ->Option.flatMap(ContentMatch.matchType(_, childType))
    ->Option.filter(_ => a.nodeType->NodeType.allowsMarks(child.marks))
  }
  content(b).nodes
  ->Array.reduce(Some(a->Node.contentMatchAt(childCount(a))), append)
  ->Node.endsValidly
}

let joinable = (before: option<node>, after) =>
  switch (before, after) {
  | (Some(before), Some(after)) =>
    !isLeaf(before.nodeType) && before->canAppendWithLinebreaks(after)
  | _ => false
  }

let canJoin = (doc, pos) => {
  let at = doc->ResolvedPos.resolve(pos)
  let index = ResolvedPos.parentIndex(at)
  joinable(ResolvedPos.nodeBefore(at), ResolvedPos.nodeAfter(at)) &&
  ResolvedPos.parent(at)->Node.canReplace(index, index + 1)
}

type direction = Before | After

/** The nearest position at or above `pos` where two blocks that are not textblocks can be joined:
    before the ancestors or after them. */
let joinPoint = (doc, pos, direction) => {
  let at = doc->ResolvedPos.resolve(pos)
  let rec search = (d, point) => {
    let node = at->ResolvedPos.node(d)
    let index = at->ResolvedPos.index(d)
    let child = Fragment.maybeChild(content(node), _)
    let (before, after, index) = if d == depth(at) {
      (ResolvedPos.nodeBefore(at), ResolvedPos.nodeAfter(at), index)
    } else {
      let inner = Some(at->ResolvedPos.node(d + 1))
      switch direction {
      | After => (inner, child(index + 1), index + 1)
      | Before => (child(index - 1), inner, index)
      }
    }
    if (
      before->Option.mapOr(false, before => !isTextblock(before.nodeType)) &&
      joinable(before, after) &&
      node->Node.canReplace(index, index + 1)
    ) {
      Some(point)
    } else if d == 0 {
      None
    } else {
      search(d - 1, direction == Before ? at->ResolvedPos.before(d) : at->ResolvedPos.after(d))
    }
  }
  search(depth(at), pos)
}

/** Joins the blocks around `pos`. */
let join = (tr: Transform.t, pos) => {
  let before = tr.doc->ResolvedPos.resolve(pos - 1)
  let parent = ResolvedPos.parent(before)
  let {nodeType} = parent
  let linebreaks = nodeType.inlineContent ? linebreaksInto(nodeType) : Unchanged
  let beforeParent = at => at->ResolvedPos.before(depth(at))
  let mapFrom = tr.steps->Array.length
  if linebreaks == ToNewlines {
    let after = tr.doc->ResolvedPos.resolve(pos + 1)
    tr->replaceLinebreaks(ResolvedPos.parent(after), beforeParent(after), mapFrom)
  }
  if nodeType.inlineContent {
    let match = parent->Node.contentMatchAt(ResolvedPos.parentIndex(before))
    tr->MarkRange.clearIncompatible(pos, nodeType, match, ~clearNewlines=linebreaks == Unchanged)
  }
  let mapping = tr.mapping->Mapping.slice(mapFrom)
  let start = mapping->Mapping.map(pos - 1)
  let end = mapping->Mapping.map(pos + 1, ~assoc=-1)
  tr->Transform.step(Step.replace(start, end, Slice.empty, ~structure=true))
  if linebreaks == ToNodes {
    let full = tr.doc->ResolvedPos.resolve(start)
    tr->replaceNewlines(ResolvedPos.parent(full), beforeParent(full), tr.steps->Array.length)
  }
}

type search = Found(int) | Blocked | Exhausted

/** A position near `pos` where a node of type `nodeType` can be inserted, searching upwards at the
    edge of parents. */
let insertPoint = (doc, pos, nodeType) => {
  let at = doc->ResolvedPos.resolve(pos)
  let fits = (d, index) => at->ResolvedPos.node(d)->Node.canReplaceWith(index, index, nodeType)
  let rec before = d =>
    if d < 0 {
      Exhausted
    } else {
      let index = at->ResolvedPos.index(d)
      if fits(d, index) {
        Found(at->ResolvedPos.before(d + 1))
      } else if index > 0 {
        Blocked
      } else {
        before(d - 1)
      }
    }
  let rec after = d =>
    if d < 0 {
      Exhausted
    } else {
      let index = at->ResolvedPos.indexAfter(d)
      if fits(d, index) {
        Found(at->ResolvedPos.after(d + 1))
      } else if index < childCount(at->ResolvedPos.node(d)) {
        Blocked
      } else {
        after(d - 1)
      }
    }
  let d = depth(at)
  if fits(d, at->ResolvedPos.index(d)) {
    Some(pos)
  } else {
    let fromStart = at.parentOffset == 0 ? before(d - 1) : Exhausted
    let isAtEnd = at.parentOffset == content(ResolvedPos.parent(at)).size
    switch fromStart == Exhausted && isAtEnd ? after(d - 1) : fromStart {
    | Found(point) => Some(point)
    | Blocked | Exhausted => None
    }
  }
}

/** Where a dropped slice goes: the closest position around `pos` that accepts it, if necessary
    wrapped. */
let dropPoint = (doc, pos, slice: Slice.t) => {
  let at = doc->ResolvedPos.resolve(pos)
  let dropped = slice.content->Fitter.contentAt(slice.openStart)
  let fits = (node, index, ~wrapping) =>
    if wrapping {
      node
      ->Node.contentMatchAt(index)
      ->ContentMatch.findWrapping(Fitter.firstChild(dropped).nodeType)
      ->Option.flatMap(Array.get(_, 0))
      ->Option.mapOr(false, Node.canReplaceWith(node, index, index, _))
    } else {
      node->Node.canReplace(index, index, ~replacement=dropped)
    }
  let rec search = (d, ~wrapping) =>
    if d < 0 {
      None
    } else {
      let node = at->ResolvedPos.node(d)
      let index = at->ResolvedPos.index(d)
      let isBefore =
        d < depth(at) && at.pos * 2 <= at->ResolvedPos.start(d + 1) + at->ResolvedPos.end(d + 1)
      let before = () => node->fits(index, ~wrapping) ? Some(at->ResolvedPos.before(d + 1)) : None
      let after = () => node->fits(index + 1, ~wrapping) ? Some(at->ResolvedPos.after(d + 1)) : None
      let tryBoth = (first, second) =>
        switch first() {
        | Some(_) as found => found
        | None => second()
        }
      let found = if d == depth(at) {
        before()
      } else if isBefore {
        tryBoth(before, after)
      } else {
        tryBoth(after, before)
      }
      switch found {
      | Some(_) => found
      | None => search(d - 1, ~wrapping)
      }
    }
  if slice.content.size == 0 {
    Some(pos)
  } else {
    switch search(depth(at), ~wrapping=false) {
    | None if slice.openStart == 0 && Slice.size(slice) > 0 => search(depth(at), ~wrapping=true)
    | found => found
    }
  }
}
