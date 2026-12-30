// An author's copy of the document, with a log of all its steps and a history that can be undone.

/** A step with the step that undoes it. */
type entry = {step: Step.t, inverted: Step.t}

type t = {
  mutable doc: Model.node,
  mutable cursor: int,
  mutable anchors: array<int>,
  log: array<entry>,
  mutable undoable: array<entry>,
  mutable redoable: array<entry>,
}

let make = doc => {
  doc,
  cursor: 0,
  anchors: [0, 0, 0, 0],
  log: [],
  undoable: [],
  redoable: [],
}

let stepOf = entry => entry.step
let inverseOf = entry => entry.inverted

/** Applies the last `count` entries of a history, the latest first, and returns them in that order. */
let replay = (tr, history, count, direction) => {
  let start = Math.Int.max(0, history->Array.length - count)
  let entries = history->Array.slice(~start)->Array.toReversed
  entries->Array.forEach(entry => tr->Transform.step(direction(entry)))
  entries
}
