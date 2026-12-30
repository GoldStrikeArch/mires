// Changes the marks on a range, and clears what a new parent does not allow.

open Model

let add = (tr: Transform.t, from, to, mark: mark) => {
  let added = []
  tr.doc->Node.nodesBetween(~from, ~to, (node, pos, parent) => {
    let isAllowed = (parent: node) => parent.nodeType->NodeType.allowsMarkType(mark.markType)
    if (
      isInline(node.nodeType) &&
      !(mark->Mark.isInSet(node.marks)) &&
      parent->Option.mapOr(false, isAllowed)
    ) {
      let from = Math.Int.max(pos, from)
      let to = Math.Int.min(pos + nodeSize(node), to)
      added->Step.pushMark({change: Add, from, to, mark})
    }
    true
  })
  added->Array.forEach(step => tr->Transform.step(InlineMark(step)))
}

/** A mark on a run of nodes. `last` numbers the last node of the run. */
type run = {style: mark, from: int, mutable to: int, mutable last: int}

/** Removes the marks that `select` chooses. A run of nodes with the same mark becomes one step. */
let remove = (tr: Transform.t, from, to, select) => {
  let runs = []
  let count = ref(0)
  tr.doc->Node.nodesBetween(~from, ~to, (node, pos, _) => {
    if isInline(node.nodeType) && isAtom(node.nodeType) {
      count := count.contents + 1
      let last = count.contents
      let end = Math.Int.min(pos + nodeSize(node), to)
      node.marks
      ->Array.filter(select)
      ->Array.forEach(style =>
        switch runs->Array.find(run => run.last == last - 1 && Mark.equal(style, run.style)) {
        | Some(run) =>
          run.to = end
          run.last = last
        | None => runs->Array.push({style, from: Math.Int.max(pos, from), to: end, last})
        }
      )
    }
    true
  })
  runs->Array.forEach(({style, from, to}) =>
    tr->Transform.step(InlineMark({change: Remove, from, to, mark: style}))
  )
}

/** The line breaks in a text, with CR LF as one, as starts and ends. */
let newlines = text => {
  let pattern = /\r?\n|\r/g
  let found = []
  let rec go = () =>
    switch pattern->RegExp.exec(text) {
    | None => found
    | Some(match) =>
      let start = match->RegExp.Result.index
      found->Array.push((start, start + match->RegExp.Result.fullMatch->String.length))
      go()
    }
  go()
}

/** Removes what a node of type `nodeType` cannot hold from the node at `pos`, whose content is to match
    from `start`. */
let clearIncompatible = (tr: Transform.t, pos, nodeType: nodeType, start, ~clearNewlines) => {
  let node = tr.doc->Node.nodeAt(pos)->Option.getOrThrow
  let replacements = []
  let match = ref(start)
  let from = ref(pos + 1)
  content(node).nodes->Array.forEach(child => {
    let start = from.contents
    let end = start + nodeSize(child)
    switch match.contents->ContentMatch.matchType(child.nodeType) {
    | None => replacements->Array.push(Step.replace(start, end, Slice.empty))
    | Some(next) =>
      match := next
      child.marks->Array.forEach(mark =>
        if !(nodeType->NodeType.allowsMarkType(mark.markType)) {
          tr->Transform.step(InlineMark({change: Remove, from: start, to: end, mark}))
        }
      )
      switch child.body {
      | Text(text) if clearNewlines && whitespace(nodeType) != Pre =>
        switch newlines(text) {
        | [] => ()
        | found =>
          let marks = nodeType->NodeType.allowedMarks(child.marks)
          let space = Slice.fromNode(nodeType.schema->Schema.text(" ", ~marks))
          found->Array.forEach(((from, to)) =>
            replacements->Array.push(Step.replace(start + from, start + to, space))
          )
        }
      | _ => ()
      }
    }
    from := end
  })
  if !match.contents.validEnd {
    let fill = Slice.closed(NodeType.fillToEnd(match.contents))
    tr->Transform.replace(from.contents, from.contents, ~slice=fill)
  }
  replacements->Array.toReversed->Array.forEach(step => tr->Transform.step(step))
}
