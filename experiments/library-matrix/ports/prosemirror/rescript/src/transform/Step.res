// Atomic changes of a document that can be inverted, mapped through other changes and serialized.

open Model

type markChange = Add | Remove

/** Changes one mark on the inline content of a range. */
type inlineMark = {change: markChange, from: int, to: int, mark: mark}

/** With `structure`, a step fails when it would overwrite content, rather than only open and close
    tokens. */
type t =
  | Replace({from: int, to: int, slice: Slice.t, structure: bool})
  /** Replaces a range but keeps the part between `gapFrom` and `gapTo`, which moves to `insert` in
      the slice. */
  | ReplaceAround({
      from: int,
      to: int,
      gapFrom: int,
      gapTo: int,
      slice: Slice.t,
      insert: int,
      structure: bool,
    })
  | InlineMark(inlineMark)
  /** Several mark steps that are applied as one. None of them moves a position. */
  | MarkSet(array<inlineMark>)
  | NodeMark({change: markChange, pos: int, mark: mark})
  | Attr({pos: int, attr: string, value: JSON.t})
  /** Sets an attribute of the document node itself. */
  | DocAttr({attr: string, value: JSON.t})

/** The new document, or why the step does not apply. */
type outcome = result<node, string>

let replace = (from, to, slice, ~structure=false) => Replace({from, to, slice, structure})

let id = step =>
  switch step {
  | Replace(_) => "replace"
  | ReplaceAround(_) => "replaceAround"
  | InlineMark({change: Add}) => "addMark"
  | InlineMark({change: Remove}) => "removeMark"
  | MarkSet(_) => "markSet"
  | NodeMark({change: Add}) => "addNodeMark"
  | NodeMark({change: Remove}) => "removeNodeMark"
  | Attr(_) => "attr"
  | DocAttr(_) => "docAttr"
  }

let applyReplace = (doc, from, to, slice): outcome =>
  try Ok(doc->Replace.replace(from, to, slice)) catch {
  | Errors.ReplaceError(message) => Error(message)
  }

/** Whether there is more than closing and opening tokens between two positions. */
let contentBetween = (doc, from, to) => {
  let start = doc->ResolvedPos.resolve(from)
  let children = depth => start->ResolvedPos.node(depth)->content
  let rec leave = (depth, distance) =>
    distance > 0 &&
    depth > 0 &&
    start->ResolvedPos.indexAfter(depth) == Fragment.childCount(children(depth))
      ? leave(depth - 1, distance - 1)
      : (depth, distance)
  let rec enter = (next, distance) =>
    distance > 0 &&
      switch next {
      | Some(node) if !isLeaf(node.nodeType) =>
        enter(Fragment.firstChild(content(node)), distance - 1)
      | _ => true
      }
  let (depth, distance) = leave(ResolvedPos.depth(start), to - from)
  children(depth)->Fragment.maybeChild(start->ResolvedPos.indexAfter(depth))->enter(distance)
}

/** Replaces the inline nodes of a fragment, at any depth, by what `f` makes of them. */
let rec mapInline = (fragment, f, parent) =>
  fragment.nodes
  ->Array.map(node => {
    let inner = content(node)
    let node = inner.size > 0 ? node->Fragment.copy(inner->mapInline(f, node)) : node
    isInline(node.nodeType) ? f(node, parent) : node
  })
  ->Fragment.fromArray

let changeMarks = (marks, change, mark) =>
  switch change {
  | Add => mark->Mark.addToSet(marks)
  | Remove => mark->Mark.removeFromSet(marks)
  }

let applyInlineMark = (doc, {change, from, to, mark}) => {
  let old = doc->Slice.between(from, to)
  let start = doc->ResolvedPos.resolve(from)
  let applies = (node: node, parent: node) =>
    switch change {
    | Add => isAtom(node.nodeType) && parent.nodeType->NodeType.allowsMarkType(mark.markType)
    | Remove => true
    }
  let update = (node: node, parent) =>
    applies(node, parent) ? node->Node.withMarks(node.marks->changeMarks(change, mark)) : node
  let parent = start->ResolvedPos.node(start->ResolvedPos.sharedDepth(to))
  doc->applyReplace(from, to, {...old, content: old.content->mapInline(update, parent)})
}

/** Replaces a node by `updated` without content; the content stays as the open end of the slice. */
let replaceNode = (doc, pos, updated: node) =>
  doc->applyReplace(
    pos,
    pos + 1,
    {...Slice.fromNode(updated), openEnd: isLeaf(updated.nodeType) ? 0 : 1},
  )

let withAttr = ({nodeType, attrs, marks}: node, attr, value, ~content=?) => {
  let attrs = attrs->Dict.copy
  attrs->Dict.set(attr, value)
  try Ok(nodeType->NodeType.create(~attrs, ~content?, ~marks)) catch {
  | Errors.ValidationError(message) => Error(message)
  }
}

let rec apply = (doc, step): outcome =>
  switch step {
  | Replace({from, to, slice, structure}) =>
    structure && doc->contentBetween(from, to)
      ? Error("Structure replace would overwrite content")
      : doc->applyReplace(from, to, slice)
  | ReplaceAround({from, to, gapFrom, gapTo, slice, insert, structure}) =>
    if structure && (doc->contentBetween(from, gapFrom) || doc->contentBetween(gapTo, to)) {
      Error("Structure gap-replace would overwrite content")
    } else {
      let gap = doc->Slice.between(gapFrom, gapTo)
      if gap.openStart > 0 || gap.openEnd > 0 {
        Error("Gap is not a flat range")
      } else {
        switch slice->Slice.insertAt(insert, gap.content) {
        | Some(inserted) => doc->applyReplace(from, to, inserted)
        | None => Error("Content does not fit in gap")
        }
      }
    }
  | InlineMark(step) => doc->applyInlineMark(step)
  | MarkSet(steps) =>
    steps->Array.reduce(Ok(doc), (outcome, step) =>
      outcome->Result.flatMap(apply(_, InlineMark(step)))
    )
  | NodeMark({change, pos, mark}) =>
    switch doc->Node.nodeAt(pos) {
    | None => Error("No node at mark step's position")
    | Some({nodeType, attrs, marks}) =>
      let marks = marks->changeMarks(change, mark)
      doc->replaceNode(pos, nodeType->NodeType.create(~attrs, ~marks))
    }
  | Attr({pos, attr, value}) =>
    switch doc->Node.nodeAt(pos) {
    | None => Error("No node at attribute step's position")
    | Some(node) => node->withAttr(attr, value)->Result.flatMap(replaceNode(doc, pos, _))
    }
  | DocAttr({attr, value}) => doc->withAttr(attr, value, ~content=content(doc))
  }

let getMap = step =>
  switch step {
  | Replace({from, to, slice}) =>
    StepMap.make([{start: from, oldSize: to - from, newSize: Slice.size(slice)}])
  | ReplaceAround({from, to, gapFrom, gapTo, slice, insert}) =>
    StepMap.make([
      {start: from, oldSize: gapFrom - from, newSize: insert},
      {start: gapTo, oldSize: to - gapTo, newSize: Slice.size(slice) - insert},
    ])
  | InlineMark(_) | MarkSet(_) | NodeMark(_) | Attr(_) | DocAttr(_) => StepMap.empty
  }

/** Adds a mark step, or extends the last one when the new one is of the same kind and starts at its
    end. */
let pushMark = (steps, step) =>
  switch steps->Array.last {
  | Some(last)
    if last.to == step.from && last.change == step.change && Mark.equal(last.mark, step.mark) =>
    steps->Array.setUnsafe(steps->Array.length - 1, {...step, from: last.from})
  | _ => steps->Array.push(step)
  }

let invertInlineMark = (doc, {change, from, to, mark}) => {
  let steps = []
  doc->Node.nodesBetween(~from, ~to, (node, pos, _) => {
    if isInline(node.nodeType) && isAtom(node.nodeType) {
      let from = Math.Int.max(from, pos)
      let to = Math.Int.min(to, pos + nodeSize(node))
      switch change {
      | Remove =>
        if mark->Mark.isInSet(node.marks) {
          steps->pushMark({change: Add, from, to, mark})
        }
      | Add =>
        let added = mark->Mark.addToSet(node.marks)
        if !Mark.sameSet(added, node.marks) {
          steps->pushMark({change: Remove, from, to, mark})
          node.marks->Array.forEach(old =>
            if !(old->Mark.isInSet(added)) {
              steps->pushMark({change: Add, from, to, mark: old})
            }
          )
        }
      }
    }
    true
  })
  steps
}

let invertNodeMark = (doc, change, pos, mark) => {
  let marks = doc->Node.nodeAt(pos)->Option.mapOr(noMarks, node => node.marks)
  switch change {
  | Add =>
    let added = mark->Mark.addToSet(marks)
    if added->Array.length == marks->Array.length {
      let replaced = marks->Array.find(old => !(old->Mark.isInSet(added)))
      NodeMark({change: Add, pos, mark: replaced->Option.getOr(mark)})
    } else {
      NodeMark({change: Remove, pos, mark})
    }
  | Remove => NodeMark({change: mark->Mark.isInSet(marks) ? Add : Remove, pos, mark})
  }
}

/** The step that undoes a step; `doc` is the document before it. */
let invert = (step, doc) => {
  let attrOf = (node: node, attr) => node.attrs->Dict.get(attr)->Option.getOrThrow
  switch step {
  | Replace({from, to, slice}) =>
    replace(from, from + Slice.size(slice), doc->Slice.between(from, to))
  | ReplaceAround({from, to, gapFrom, gapTo, slice, insert, structure}) =>
    let gap = gapTo - gapFrom
    ReplaceAround({
      from,
      to: from + Slice.size(slice) + gap,
      gapFrom: from + insert,
      gapTo: from + insert + gap,
      slice: doc->Slice.between(from, to)->Slice.removeBetween(gapFrom - from, gapTo - from),
      insert: gapFrom - from,
      structure,
    })
  | InlineMark(step) =>
    switch doc->invertInlineMark(step) {
    | [only] => InlineMark(only)
    | steps => MarkSet(steps)
    }
  | MarkSet(steps) => MarkSet(steps->Array.flatMap(invertInlineMark(doc, _)))
  | NodeMark({change, pos, mark}) => doc->invertNodeMark(change, pos, mark)
  | Attr({pos, attr}) =>
    let node = doc->Node.nodeAt(pos)->Option.getOrThrow
    Attr({pos, attr, value: node->attrOf(attr)})
  | DocAttr({attr}) => DocAttr({attr, value: doc->attrOf(attr)})
  }
}

let mapInlineMark = (step, mapping) => {
  let from = mapping->Mapping.map(step.from)
  let to = mapping->Mapping.map(step.to, ~assoc=-1)
  from < to ? Some({...step, from, to}) : None
}

/** Maps the two ends of a replaced range. None if the content around both was deleted. */
let mapRange = (mapping, from, to) => {
  let to = mapping->Mapping.mapResult(to, ~assoc=-1)
  let from = mapping->Mapping.mapResult(from)
  from.deletion.across && to.deletion.across ? None : Some((from.pos, to.pos))
}

/** Maps the position of a node. None if the node was deleted. */
let mapNodePosition = (mapping, pos) => {
  let {pos, deletion} = mapping->Mapping.mapResult(pos)
  StepMap.deletedAfter(deletion) ? None : Some(pos)
}

/** The step with its positions mapped, or None if its content was deleted. */
let map = (step, mapping) =>
  switch step {
  | Replace({from, to, slice, structure}) =>
    mapping
    ->mapRange(from, to)
    ->Option.map(((from, to)) => Replace({from, to: Math.Int.max(from, to), slice, structure}))
  | ReplaceAround({from, to, gapFrom, gapTo, slice, insert, structure}) =>
    mapping
    ->mapRange(from, to)
    ->Option.flatMap(((mappedFrom, mappedTo)) => {
      let gapFrom = from == gapFrom ? mappedFrom : mapping->Mapping.map(gapFrom, ~assoc=-1)
      let gapTo = to == gapTo ? mappedTo : mapping->Mapping.map(gapTo)
      gapFrom < mappedFrom || gapTo > mappedTo || gapFrom > gapTo
        ? None
        : Some(
            ReplaceAround({
              from: mappedFrom,
              to: mappedTo,
              gapFrom,
              gapTo,
              slice,
              insert,
              structure,
            }),
          )
    })
  | InlineMark(step) => step->mapInlineMark(mapping)->Option.map(step => InlineMark(step))
  | MarkSet(steps) =>
    switch steps->Array.filterMap(mapInlineMark(_, mapping)) {
    | [] => None
    | steps => Some(MarkSet(steps))
    }
  | NodeMark({change, pos, mark}) =>
    mapping->mapNodePosition(pos)->Option.map(pos => NodeMark({change, pos, mark}))
  | Attr({pos, attr, value}) =>
    mapping->mapNodePosition(pos)->Option.map(pos => Attr({pos, attr, value}))
  | DocAttr(_) => Some(step)
  }

let joinSlices = (before: Slice.t, after: Slice.t): Slice.t =>
  Slice.size(before) + Slice.size(after) == 0
    ? Slice.empty
    : {
        content: before.content->Fragment.append(after.content),
        openStart: before.openStart,
        openEnd: after.openEnd,
      }

/** One step with the effect of `a` and `b` after it, where that is simple. */
let merge = (a, b) =>
  switch (a, b) {
  | (Replace({structure: false} as a), Replace({structure: false} as b)) =>
    if a.from + Slice.size(a.slice) == b.from && a.slice.openEnd == 0 && b.slice.openStart == 0 {
      Some(replace(a.from, a.to + (b.to - b.from), joinSlices(a.slice, b.slice)))
    } else if b.to == a.from && a.slice.openStart == 0 && b.slice.openEnd == 0 {
      Some(replace(b.from, a.to, joinSlices(b.slice, a.slice)))
    } else {
      None
    }
  | (InlineMark(a), InlineMark(b))
    if a.change == b.change && Mark.equal(a.mark, b.mark) && a.from <= b.to && a.to >= b.from =>
    Some(InlineMark({...a, from: Math.Int.min(a.from, b.from), to: Math.Int.max(a.to, b.to)}))
  | _ => None
  }
