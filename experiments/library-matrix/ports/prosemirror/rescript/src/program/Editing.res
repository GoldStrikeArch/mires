// Makes random edits, and keeps the running hash and the counts.

/** How often an operation was applied, had nothing to do, and was rejected. */
type tally = {mutable applied: int, mutable idle: int, mutable rejected: int}

type t = {
  generator: Generator.t,
  mutable hash: int,
  rejections: array<string>,
  tallies: array<tally>,
}

type operation = Command(Commands.t) | Undo | Redo

/** The operations of an edit and their weights, in percent. */
let operations = [
  (Command(Commands.typeText), 26),
  (Command(Commands.backspace), 12),
  (Command(Commands.deleteRange), 6),
  (Command(Commands.toggleMark), 10),
  (Command(Commands.split), 8),
  (Command(Commands.join), 6),
  (Command(Commands.wrap), 5),
  (Command(Commands.lift), 5),
  (Command(Commands.setBlockType), 5),
  (Command(Commands.paste), 5),
  (Command(Commands.insertNode), 3),
  (Command(Commands.setAttrs), 3),
  (Command(Commands.markNode), 1),
  (Command(Commands.move), 1),
  (Command(Commands.raw), 2),
  (Undo, 1),
  (Redo, 1),
]

let make = generator => {
  generator,
  hash: 0,
  rejections: [],
  tallies: operations->Array.map(_ => {applied: 0, idle: 0, rejected: 0}),
}

let addToHash = (editing, value) => editing.hash = editing.hash->Hash.mix(value)

/** The library checks the nodes along the edges of a replacement only. When it closes an open node of
    a slice, the result can have invalid content, and undoing that step would fail later. */
let validate = (doc, (from, to)) =>
  doc->Node.nodesBetween(~from, ~to, (node, _, _) => {
    node.nodeType->NodeType.checkContent(Model.content(node))
    true
  })

let mapAnchor = (editing, mapping, from, anchor, i) => {
  let {pos, deletion} = mapping->Mapping.mapResult(anchor, ~assoc=mod(i, 2) == 1 ? 1 : -1)
  let flag = (bit, isSet) => isSet ? bit : 0
  editing->addToHash(pos)
  editing->addToHash(
    flag(1, deletion.side) +
    flag(2, StepMap.deletedBefore(deletion)) +
    flag(4, StepMap.deletedAfter(deletion)) +
    flag(8, deletion.across),
  )
  deletion.side ? from : pos
}

/** Makes the result of a transform the author's document, and returns the entries of its steps. */
let commit = (editing, author: Author.t, tr: Transform.t, from) => {
  let range = Transform.changedRange(tr)
  range->Option.forEach(validate(tr.doc, _))
  let entries = tr.steps->Array.mapWithIndex((step, i): Author.entry => {
    step,
    inverted: step->Step.invert(tr.docs->Array.getUnsafe(i)),
  })
  entries->Array.forEach(({step, inverted}) =>
    editing.hash = editing.hash->Hash.step(step)->Hash.step(inverted)
  )
  author.log->Array.pushMany(entries)
  tr.mapping.maps
  ->Array.reduce(StepMap.empty, StepMap.compose)
  ->StepMap.forEach((~oldStart, ~oldEnd, ~newStart, ~newEnd) =>
    [oldStart, oldEnd, newStart, newEnd]->Array.forEach(addToHash(editing, _))
  )
  author.anchors =
    author.anchors->Array.mapWithIndex((anchor, i) =>
      editing->mapAnchor(tr.mapping, from, anchor, i)
    )
  author.cursor = range->Option.mapOr(from, ((_, to)) => to)
  editing->addToHash(Mapping.invert(tr.mapping)->Mapping.map(author.cursor, ~assoc=-1))
  editing->addToHash(Commands.size(tr.doc))
  author.doc = tr.doc
  entries
}

/** Runs an operation, and returns whether it did anything. */
let run = (editing, author: Author.t, operation, choice: Commands.choice) => {
  let tr = Transform.make(author.doc)
  let count = 1 + mod(choice.pick, 16)
  let without = (history, entries) =>
    history->Array.slice(~start=0, ~end=history->Array.length - entries->Array.length)
  switch operation {
  | Command(command) =>
    editing.generator->command(tr, choice)
    let isChanged = Transform.isChanged(tr)
    if isChanged {
      author.undoable->Array.pushMany(editing->commit(author, tr, choice.from))
      author.redoable = []
    }
    isChanged
  | Undo =>
    let entries = tr->Author.replay(author.undoable, count, Author.inverseOf)
    editing->commit(author, tr, choice.from)->Array.ignore
    author.undoable = author.undoable->without(entries)
    author.redoable->Array.pushMany(entries)
    entries->Array.length > 0
  | Redo =>
    let entries = tr->Author.replay(author.redoable, count, Author.stepOf)
    editing->commit(author, tr, choice.from)->Array.ignore
    author.redoable = author.redoable->without(entries)
    author.undoable->Array.pushMany(entries)
    entries->Array.length > 0
  }
}

let rec pickOperation = (roll, index) => {
  let (_, weight) = operations->Array.getUnsafe(index)
  roll < weight ? index : pickOperation(roll - weight, index + 1)
}

let edit = (editing, author: Author.t) => {
  let {generator: {random}} = editing
  let index = pickOperation(random->Random.below(100), 0)
  let (operation, _) = operations->Array.getUnsafe(index)
  let jump = Random.next(random)
  let at = Random.next(random)
  let span = Random.next(random)
  let far = Random.next(random)
  let pick = random->Random.below(0x10000)
  let {doc} = author
  let near = author.cursor + Float.toInt(at *. 41.) - 20
  let from =
    jump < 0.2
      ? doc->Commands.anywhere(at)
      : doc->Commands.settle(Math.Int.max(0, Math.Int.min(Commands.size(doc), near)))
  let to = doc->Commands.after(from, span *. span *. 24.)
  let tally = editing.tallies->Array.getUnsafe(index)
  try {
    if editing->run(author, operation, {from, to, span, far, pick}) {
      tally.applied = tally.applied + 1
    } else {
      tally.idle = tally.idle + 1
    }
  } catch {
  | Errors.RangeError(message)
  | Errors.ReplaceError(message)
  | Errors.ValidationError(message)
  | Errors.TransformError(message) =>
    tally.rejected = tally.rejected + 1
    editing.hash = editing.hash->Hash.string(message)
    editing.rejections->Array.push(message)
  }
}
