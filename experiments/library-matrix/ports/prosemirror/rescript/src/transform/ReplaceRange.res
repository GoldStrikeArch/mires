// Replacements that can cover more than the given range, the way a user expects from an editor.

open Model

/** How far a replacement can reach out from the given range: over the whole nodes at a depth, or from
    before the node at a depth to the end of the range. */
type target = Covering(int) | From(int)

let depthOf = target =>
  switch target {
  | Covering(depth) | From(depth) => depth
  }

let definesContent = ({spec}: nodeType) =>
  spec.defining == Some(true) || spec.definingForContent == Some(true)

/** The depths at which the range covers the whole content of the nodes, the deepest first. */
let coveredDepths = (from: ResolvedPos.t, to: ResolvedPos.t) => {
  let depthFrom = ResolvedPos.depth(from)
  let depthTo = ResolvedPos.depth(to)
  let hasInline = at => ResolvedPos.parent(at).nodeType.inlineContent
  let covered = []
  let rec go = d =>
    if d >= 0 {
      let start = from->ResolvedPos.start(d)
      let isEdge =
        start < from.pos - (depthFrom - d) ||
        to->ResolvedPos.end(d) > to.pos + (depthTo - d) ||
        isIsolating(from->ResolvedPos.node(d)) ||
        isIsolating(to->ResolvedPos.node(d))
      if !isEdge {
        let areSiblings = () =>
          d == depthFrom &&
          d == depthTo &&
          hasInline(from) &&
          hasInline(to) &&
          d > 0 &&
          to->ResolvedPos.start(d - 1) == start - 1
        if start == to->ResolvedPos.start(d) || areSiblings() {
          covered->Array.push(d)
        }
        go(d - 1)
      }
    }
  go(Math.Int.min(depthFrom, depthTo))
  covered
}

let isIsolated = (at, below) => {
  let rec go = d => d > below && (isIsolating(at->ResolvedPos.node(d)) || go(d - 1))
  go(ResolvedPos.depth(at))
}

/** The position before all nodes that a position is at the start of. */
let leaveStarts = (at: ResolvedPos.t) => {
  let rec go = (d, pos) =>
    d > 0 && pos == at->ResolvedPos.start(d) ? go(d - 1, at->ResolvedPos.before(d)) : pos
  go(ResolvedPos.depth(at), at.pos)
}

let deleteCovered = (tr, from: ResolvedPos.t, to: ResolvedPos.t) => {
  let node = ResolvedPos.node(from, _)
  let index = ResolvedPos.index
  let covered = coveredDepths(from, to)
  let rec findCovered = i =>
    switch covered->Array.get(i) {
    | None => None
    | Some(d) =>
      let isLast = i == covered->Array.length - 1
      let above = d - 1
      if (isLast && d == 0) || node(d).nodeType.contentMatch.validEnd {
        Some((from->ResolvedPos.start(d), to->ResolvedPos.end(d)))
      } else if (
        d > 0 &&
          (isLast ||
          node(above)->Node.canReplace(from->index(above), to->ResolvedPos.indexAfter(above)))
      ) {
        Some((from->ResolvedPos.before(d), to->ResolvedPos.after(d)))
      } else {
        findCovered(i + 1)
      }
    }
  let depthFrom = ResolvedPos.depth(from)
  let depthTo = ResolvedPos.depth(to)
  let rec findOpened = d =>
    if d > Math.Int.min(depthFrom, depthTo) {
      None
    } else if (
      from.pos - from->ResolvedPos.start(d) == depthFrom - d &&
      to.pos > from->ResolvedPos.end(d) &&
      to->ResolvedPos.end(d) - to.pos != depthTo - d &&
      from->ResolvedPos.start(d - 1) == to->ResolvedPos.start(d - 1) &&
      node(d - 1)->Node.canReplace(from->index(d - 1), to->index(d - 1))
    ) {
      Some((from->ResolvedPos.before(d), to.pos))
    } else {
      findOpened(d + 1)
    }
  let (start, end) = switch findCovered(0) {
  | Some(range) => range
  | None => findOpened(1)->Option.getOr((from.pos, to.pos))
  }
  tr->Transform.delete(start, end)
}

/** Deletes a range, and the nodes around it that it covers. */
let deleteRange = (tr: Transform.t, from, to) => {
  let start = tr.doc->ResolvedPos.resolve(from)
  let end = tr.doc->ResolvedPos.resolve(to)
  let isAtTextblockStart = (at: ResolvedPos.t) =>
    isTextblock(ResolvedPos.parent(at).nodeType) && at.parentOffset == 0
  let innerStart = at => at->ResolvedPos.start(ResolvedPos.depth(at))
  let leavesStarts =
    isAtTextblockStart(start) &&
    isAtTextblockStart(end) &&
    innerStart(start) != innerStart(end) && {
      let shared = start->ResolvedPos.sharedDepth(to)
      !(start->isIsolated(shared) || end->isIsolated(shared))
    }
  if leavesStarts {
    // From the start of one textblock to the start of another: move out of the start of both.
    let resolveOutside = at => tr.doc->ResolvedPos.resolve(leaveStarts(at))
    tr->deleteCovered(resolveOutside(start), resolveOutside(end))
  } else {
    tr->deleteCovered(start, end)
  }
}

let rec closeFragment = (fragment, depth, oldOpen, newOpen, ~parent=?) => {
  let fragment = if depth < oldOpen {
    let first = Fitter.firstChild(fragment)
    let inner = content(first)->closeFragment(depth + 1, oldOpen, newOpen, ~parent=first)
    fragment->Fragment.replaceChild(0, first->Fragment.copy(inner))
  } else {
    fragment
  }
  switch parent {
  | Some(parent) if depth > newOpen =>
    let match = parent->Node.contentMatchAt(0)
    let fill = match->NodeType.fillBefore(fragment)->Option.getOrThrow
    let filled = fill->Fragment.append(fragment)
    let match = match->ContentMatch.matchFragment(filled)->Option.getOrThrow
    filled->Fragment.append(NodeType.fillToEnd(match))
  | _ => fragment
  }
}

/** The targets of a replacement, and the preferred one: a covering depth that is not outside of a
    defining node. */
let findTargets = (from: ResolvedPos.t, to) => {
  let depthFrom = ResolvedPos.depth(from)
  let covered = coveredDepths(from, to)->Array.filter(depth => depth > 0)
  // The depths that `from` is at the start of, the outermost first.
  let starts = []
  let rec go = (depth, pos, preferred) => {
    let {spec} = ResolvedPos.node(from, depth).nodeType
    let bounds =
      spec.defining == Some(true) ||
      spec.definingAsContext == Some(true) ||
      spec.isolating == Some(true)
    if depth == 0 || bounds {
      preferred
    } else if covered->Array.includes(depth) {
      go(depth - 1, pos - 1, Covering(depth))
    } else {
      if from->ResolvedPos.before(depth) == pos {
        starts->Array.unshift(From(depth))
      }
      go(depth - 1, pos - 1, preferred)
    }
  }
  let outside = From(depthFrom + 1)
  let preferred = go(depthFrom, from.pos - 1, outside)
  let covering = covered->Array.map(depth => Covering(depth))
  ([outside]->Array.concatMany([starts, covering]), preferred)
}

/** The first nodes at each depth of the slice, and the depth to open it to: that of the defining
    textblocks directly above, possibly past a textblock that is not defining. */
let findPreferredDepth = (slice: Slice.t, context) => {
  let leftNodes = []
  let fragment = ref(slice.content)
  for _ in 0 to slice.openStart {
    let node = Fragment.firstChild(fragment.contents)
    leftNodes->Array.push(node)
    fragment := node->Option.mapOr(fragment.contents, content)
  }
  let rec search = (depth, preferred) =>
    switch leftNodes->Array.get(depth)->Option.flatMap(node => node) {
    | None => preferred
    | Some(node) =>
      let defines = definesContent(node.nodeType)
      if defines && !(node->Fragment.sameMarkup(context)) {
        search(depth - 1, depth)
      } else if defines || !isTextblock(node.nodeType) {
        preferred
      } else {
        search(depth - 1, preferred)
      }
    }
  (leftNodes, search(slice.openStart - 1, slice.openStart))
}

/** Replaces larger and larger ranges, until something changes. */
let replaceGrowing = (tr: Transform.t, from: ResolvedPos.t, to: ResolvedPos.t, slice, targets) => {
  let startSteps = tr.steps->Array.length
  let rec attempt = (i, start, end) =>
    if i >= 0 {
      tr->Transform.replace(start, end, ~slice)
      if tr.steps->Array.length == startSteps {
        switch targets->Array.getUnsafe(i) {
        | Covering(d) => attempt(i - 1, from->ResolvedPos.before(d), to->ResolvedPos.after(d))
        | From(_) => attempt(i - 1, start, end)
        }
      }
    }
  attempt(targets->Array.length - 1, from.pos, to.pos)
}

let replaceTargets = (tr, from: ResolvedPos.t, to: ResolvedPos.t, slice: Slice.t) => {
  let (targets, preferred) = findTargets(from, to)
  let context = from->ResolvedPos.node(depthOf(preferred) - 1)
  let (leftNodes, preferredDepth) = findPreferredDepth(slice, context)
  let count = targets->Array.length
  let preferredIndex = targets->Array.findIndex(target => target == preferred)
  let accepts = (insert: node, target) => {
    let depth = depthOf(target) - 1
    let index = from->ResolvedPos.index(depth)
    from
    ->ResolvedPos.node(depth)
    ->Node.canReplaceWith(index, index, insert.nodeType, ~marks=insert.marks)
  }
  let rec findTarget = (insert, i) =>
    if i == count {
      None
    } else {
      let target = targets->Array.getUnsafe(mod(i + preferredIndex, count))
      insert->accepts(target) ? Some(target) : insert->findTarget(i + 1)
    }
  // Try each depth of the slice at each target, starting with the preferred ones.
  let rec findDepth = i =>
    if i < 0 {
      None
    } else {
      let depth = mod(i + preferredDepth + 1, slice.openStart + 1)
      switch leftNodes->Array.getUnsafe(depth)->Option.flatMap(findTarget(_, 0)) {
      | Some(target) => Some((depth, target))
      | None => findDepth(i - 1)
      }
    }
  switch findDepth(slice.openStart) {
  | None => tr->replaceGrowing(from, to, slice, targets)
  | Some((openStart, target)) =>
    let content = slice.content->closeFragment(0, slice.openStart, openStart)
    let end = switch target {
    | Covering(depth) => to->ResolvedPos.after(depth)
    | From(_) => to.pos
    }
    let slice = {...slice, content, openStart}
    tr->Transform.replace(from->ResolvedPos.before(depthOf(target)), end, ~slice)
  }
}

let replaceRange = (tr: Transform.t, from, to, slice) =>
  if Slice.size(slice) == 0 {
    tr->deleteRange(from, to)
  } else {
    let start = tr.doc->ResolvedPos.resolve(from)
    let end = tr.doc->ResolvedPos.resolve(to)
    if Fitter.fitsTrivially(start, end, slice) {
      tr->Transform.step(Step.replace(from, to, slice))
    } else {
      tr->replaceTargets(start, end, slice)
    }
  }

/** Replaces a range by a node, which goes next to its parent when `from` is at the edge of it. */
let replaceRangeWith = (tr: Transform.t, from, to, node: node) => {
  let isInContent = () => content(ResolvedPos.parent(tr.doc->ResolvedPos.resolve(from))).size > 0
  let point =
    node.nodeType.isBlock && from == to && isInContent()
      ? tr.doc->Structure.insertPoint(from, node.nodeType)
      : None
  let (from, to) = point->Option.mapOr((from, to), point => (point, point))
  tr->replaceRange(from, to, Slice.fromNode(node))
}
