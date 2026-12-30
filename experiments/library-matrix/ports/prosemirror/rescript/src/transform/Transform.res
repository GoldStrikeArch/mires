// A document with the steps that made it from an earlier one.

open Model

type t = {
  mutable doc: node,
  steps: array<Step.t>,
  /** The documents before each step. */
  docs: array<node>,
  mapping: Mapping.t,
}

let make = doc => {doc, steps: [], docs: [], mapping: Mapping.make()}
let isChanged = tr => tr.steps->Array.length > 0

let maybeStep = (tr, step) => {
  let outcome = tr.doc->Step.apply(step)
  outcome->Result.forEach(doc => {
    tr.docs->Array.push(tr.doc)
    tr.steps->Array.push(step)
    tr.mapping->Mapping.appendMap(Step.getMap(step))
    tr.doc = doc
  })
  outcome
}

/** Applies a step that must not fail. */
let step = (tr, step) =>
  switch tr->maybeStep(step) {
  | Ok(_) => ()
  | Error(message) => throw(Errors.TransformError(message))
  }

/** The smallest range of the current document that covers all changes. */
let changedRange = tr =>
  tr.mapping.maps->Array.reduce(None, (range, map) => {
    let range = ref(
      range->Option.map(((from, to)) => (map->StepMap.map(from), map->StepMap.map(to, ~assoc=-1))),
    )
    map->StepMap.forEach((~oldStart as _, ~oldEnd as _, ~newStart, ~newEnd) =>
      range :=
        switch range.contents {
        | Some((from, to)) => Some((Math.Int.min(from, newStart), Math.Int.max(to, newEnd)))
        | None => Some((newStart, newEnd))
        }
    )
    range.contents
  })

let replace = (tr, from, to, ~slice=Slice.empty) =>
  tr.doc->Fitter.replaceStep(from, to, slice)->Option.forEach(step(tr, _))

let replaceWith = (tr, from, to, node) => tr->replace(from, to, ~slice=Slice.fromNode(node))
let delete = (tr, from, to) => tr->replace(from, to)
let insert = (tr, pos, node) => tr->replaceWith(pos, pos, node)
let setNodeAttribute = (tr, pos, attr, value) => tr->step(Attr({pos, attr, value}))
let setDocAttribute = (tr, attr, value) => tr->step(DocAttr({attr, value}))
let addNodeMark = (tr, pos, mark) => tr->step(NodeMark({change: Add, pos, mark}))
let removeNodeMark = (tr, pos, mark) => tr->step(NodeMark({change: Remove, pos, mark}))

/** Removes the marks of the node at `pos` that `select` chooses, the last first. */
let removeNodeMarks = (tr, pos, select) =>
  switch tr.doc->Node.nodeAt(pos) {
  | Some(node) =>
    node.marks->Array.filter(select)->Array.toReversed->Array.forEach(removeNodeMark(tr, pos, _))
  | None => Errors.range(`No node at position ${pos->Int.toString}`)
  }
