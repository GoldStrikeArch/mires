// What the user does. Each command edits the transform, or leaves it alone when it does not apply.

open Model

/** The random choices of one edit. */
type choice = {from: int, to: int, span: float, far: float, pick: int}

type t = (Generator.t, Transform.t, choice) => unit

let has = (pick, bit) => pick->Int.bitwiseAnd(bit) != 0
let size = doc => content(doc).size
let hasType = (generator, node: node, name) => node.nodeType === generator->Generator.nodeType(name)

/** Never splits a surrogate pair, like the selections an editor gets from the browser. */
let settle = (doc, pos) => {
  let at = doc->ResolvedPos.resolve(pos)
  let offset = ResolvedPos.textOffset(at)
  switch at->ResolvedPos.childAt(ResolvedPos.parentIndex(at)) {
  | Some({body: Text(text)})
    if offset > 0 && Diff.isLowSurrogate(text->String.charCodeAtUnsafe(offset)) =>
    pos - 1
  | _ => pos
  }
}

let after = (doc, from, distance) =>
  doc->settle(Math.Int.min(size(doc), from + Float.toInt(distance)))
let anywhere = (doc, at) => doc->settle(Float.toInt(at *. Int.toFloat(size(doc) + 1)))

/** A text selection starts and ends in textblocks. */
let copy = (doc, from, to, ~includeParents=?) => {
  let isInTextblock = pos =>
    ResolvedPos.parent(doc->ResolvedPos.resolve(pos)).nodeType.inlineContent
  isInTextblock(from) && isInTextblock(to)
    ? doc->Slice.between(from, to, ~includeParents?)
    : Slice.empty
}

let typeText: t = (generator, tr, {from, to, pick}) => {
  let at = tr.doc->ResolvedPos.resolve(from)
  let {nodeType} = ResolvedPos.parent(at)
  let text = generator->Generator.write(1 + mod(pick, 20), ~lines=isCode(nodeType))
  if nodeType.inlineContent {
    let node = generator->Generator.text(text, ~marks=ResolvedPos.marks(at))
    tr->Transform.replaceWith(from, mod(pick, 4) != 0 ? from : to, node)
  } else {
    tr->Transform.insert(
      from,
      generator->Generator.node("paragraph", [generator->Generator.text(text)]),
    )
  }
}

let backspace: t = (_, tr, {from, to}) => tr->Transform.delete(from, to)

let deleteRange: t = (_, tr, {from, to, far}) =>
  tr->ReplaceRange.deleteRange(from, tr.doc->after(to, far *. far *. 120.))

let toggleMark: t = (generator, tr, {from, to, pick}) => {
  let toggle = (mark: mark) =>
    if !(tr.doc->Node.rangeHasMark(~from, ~to, mark.markType)) {
      tr->MarkRange.add(from, to, mark)
    } else if pick->has(64) {
      tr->MarkRange.remove(from, to, other => other.markType === mark.markType)
    } else {
      tr->MarkRange.remove(from, to, Mark.equal(mark, _))
    }
  switch mod(pick, 6) {
  | 0 => toggle(generator->Generator.link(pick))
  | 1 => toggle(generator->Generator.comment(pick))
  | 2 => toggle(generator->Generator.mark("em"))
  | 3 => toggle(generator->Generator.mark("strong"))
  | 4 => toggle(generator->Generator.mark("code"))
  | _ => tr->MarkRange.remove(from, to, _ => true)
  }
}

let split: t = (generator, tr, {from, pick}) => {
  let at = tr.doc->ResolvedPos.resolve(from)
  let parent = ResolvedPos.parent(at)
  let levels = 1 + mod(pick, 2)
  let typesAfter = if at.parentOffset == size(parent) && generator->hasType(parent, "heading") {
    let paragraph: Structure.specifier = {nodeType: generator->Generator.nodeType("paragraph")}
    levels == 1 ? [Some(paragraph)] : [None, Some(paragraph)]
  } else {
    []
  }
  if tr.doc->Structure.canSplit(from, ~levels, ~typesAfter) {
    tr->Structure.split(from, ~levels, ~typesAfter)
  }
}

let join: t = (_, tr, {from, pick}) =>
  if mod(pick, 3) != 0 {
    tr.doc
    ->Structure.joinPoint(from, pick->has(8) ? After : Before)
    ->Option.forEach(Structure.join(tr, _))
  } else {
    let at = tr.doc->ResolvedPos.resolve(from)
    let depth = ResolvedPos.depth(at)
    if depth > 0 {
      let start = at->ResolvedPos.before(depth)
      if tr.doc->Structure.canJoin(start) {
        tr->Structure.join(start)
      }
    }
  }

let blockRange = (tr: Transform.t, from, to, ~accept=?) =>
  tr.doc
  ->ResolvedPos.resolve(from)
  ->NodeRange.around(tr.doc->ResolvedPos.resolve(to), ~accept?)

let wrap: t = (generator, tr, {from, to, pick}) =>
  tr
  ->blockRange(from, to)
  ->Option.forEach(range => {
    let find = (name, ~attrs=?) =>
      range->Structure.findWrapping(generator->Generator.nodeType(name), ~attrs?)
    let wrapping = switch mod(pick, 3) {
    | 0 => find("blockquote")
    | 1 => find("bullet_list")
    | _ => find("ordered_list", ~attrs=Generator.order(1 + mod(pick, 9)))
    }
    wrapping->Option.forEach(Structure.wrap(tr, range, _))
  })

let lift: t = (generator, tr, {from, to, pick}) => {
  let isList = node =>
    Fragment.firstChild(content(node))->Option.mapOr(false, hasType(generator, _, "list_item"))
  tr
  ->blockRange(from, to, ~accept=?mod(pick, 4) == 0 ? Some(isList) : None)
  ->Option.forEach(range =>
    Structure.liftTarget(range)->Option.forEach(Structure.lift(tr, range, _))
  )
}

let setBlockType: t = (generator, tr, {from, to, pick}) => {
  let set = (name, ~attrs=?) =>
    tr->Structure.setBlockType(from, to, generator->Generator.nodeType(name), ~attrs?)
  switch mod(pick, 3) {
  | 0 => set("paragraph")
  | 1 => set("heading", ~attrs=Generator.level(1 + mod(pick, 4)))
  | _ => set("code_block")
  }
}

let paste: t = (_, tr, {from, to, span, far, pick}) => {
  let start = tr.doc->anywhere(far)
  let end = tr.doc->after(start, span *. 160.)
  let slice = tr.doc->copy(start, end, ~includeParents=mod(pick, 8) == 0)
  if Slice.size(slice) > 0 {
    if pick->has(16) {
      tr->Transform.replace(from, to, ~slice)
    } else {
      tr->ReplaceRange.replaceRange(from, to, slice)
    }
  }
}

let insertNode: t = (generator, tr, {from, to, pick}) => {
  let node = switch mod(pick, 4) {
  | 0 => generator->Generator.nodeType("horizontal_rule")->NodeType.create
  | 1 => Generator.image(generator)
  | 2 => generator->Generator.nodeType("table")->NodeType.createAndFill->Option.getOrThrow
  | _ =>
    let text = generator->Generator.text(generator->Generator.write(5))
    generator->Generator.node("heading", ~attrs=Generator.level(2), [text])
  }
  tr->ReplaceRange.replaceRangeWith(from, pick->has(16) ? to : from, node)
}

let setAttrs: t = (generator, tr, {from, pick}) => {
  let at = tr.doc->ResolvedPos.resolve(from)
  let value = 1 + mod(pick, 9)
  let setType = (depth, name, ~attrs=?) => {
    let nodeType = generator->Generator.nodeType(name)
    tr->Structure.setNodeMarkup(at->ResolvedPos.before(depth), nodeType, ~attrs?)
  }
  let update = (depth, attr, otherType) =>
    if pick->has(16) {
      let pos = at->ResolvedPos.before(depth)
      tr->Transform.setNodeAttribute(pos, attr, StepJson.number(value))
    } else {
      setType(depth, otherType)
    }
  let rec search = depth =>
    if depth > 0 {
      let node = at->ResolvedPos.node(depth)
      if generator->hasType(node, "heading") {
        update(depth, "level", "paragraph")
      } else if generator->hasType(node, "ordered_list") {
        update(depth, "order", "bullet_list")
      } else {
        search(depth - 1)
      }
    } else if ResolvedPos.depth(at) > 0 && pick->has(32) {
      setType(ResolvedPos.depth(at), "heading", ~attrs=Generator.level(value))
    } else {
      tr->Transform.setDocAttribute(
        "version",
        pick->has(64) ? StepJson.number(value) : String(`x${value->Int.toString}`),
      )
    }
  search(ResolvedPos.depth(at))
}

let markNode: t = (generator, tr, {from, pick}) => {
  let found = ref(None)
  let to = Math.Int.min(size(tr.doc), from + 400)
  tr.doc->Node.nodesBetween(~from, ~to, (node, pos, _) => {
    if found.contents->Option.isNone && pos >= from && generator->hasType(node, "image") {
      found := Some((node, pos))
    }
    found.contents->Option.isNone
  })
  found.contents->Option.forEach(((node, pos)) => {
    let mark =
      mod(pick, 3) != 0 ? generator->Generator.comment(pick) : generator->Generator.mark("em")
    if !(mark->Mark.isInSet(node.marks)) {
      tr->Transform.addNodeMark(pos, mark)
    } else if pick->has(64) {
      tr->Transform.removeNodeMarks(pos, other => other.markType === mark.markType)
    } else {
      tr->Transform.removeNodeMark(pos, mark)
    }
  })
}

let move: t = (_, tr, {from, to, far}) => {
  let slice = tr.doc->copy(from, to)
  let target = tr.doc->anywhere(far)
  if Slice.size(slice) > 0 {
    let point = tr.doc->Structure.dropPoint(target, slice)->Option.getOr(target)
    tr->ReplaceRange.deleteRange(from, to)
    let pos = tr.mapping->Mapping.map(point)
    switch slice {
    | {content: {nodes: [node]}, openStart: 0, openEnd: 0} =>
      tr->ReplaceRange.replaceRangeWith(pos, pos, node)
    | _ => tr->ReplaceRange.replaceRange(pos, pos, slice)
    }
  }
}

/** Steps that no command has checked, as a faulty or malicious peer would send them. */
let raw: t = (generator, tr, {from, to, far, pick}) => {
  let structure = pick->has(16)
  switch mod(pick, 4) {
  | 0 =>
    let start = tr.doc->anywhere(far)
    let slice = tr.doc->Slice.between(start, tr.doc->after(start, 30.))
    tr->Transform.step(Step.replace(from, to, slice, ~structure))
  | 1 =>
    let end = tr.doc->after(to, far *. 40.)
    let slice = generator->Generator.nodeType("blockquote")->NodeType.create->Slice.fromNode
    tr->Transform.step(
      ReplaceAround({from, to: end, gapFrom: from, gapTo: to, slice, insert: 1, structure}),
    )
  | 2 =>
    let depth = ResolvedPos.depth(tr.doc->ResolvedPos.resolve(from))
    tr->Structure.split(from, ~levels=Math.Int.min(depth, 1 + mod(pick / 16, 3)))
  | _ =>
    let applies = switch tr.doc->Node.nodeAt(from) {
    | None | Some({body: Text(_)}) => true
    | Some(node) => generator->hasType(node, "heading")
    }
    if applies {
      tr->Transform.setNodeAttribute(from, "level", String("x"))
    }
  }
}
