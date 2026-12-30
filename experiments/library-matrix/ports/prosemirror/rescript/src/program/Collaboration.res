// Two authors who edit the same document at the same time.

/** Merges the steps that can be merged with the one before them. */
let compress = steps => {
  let merged = []
  steps->Array.forEach(step =>
    switch merged->Array.last->Option.flatMap(Step.merge(_, step)) {
    | Some(both) => merged->Array.setUnsafe(merged->Array.length - 1, both)
    | None => merged->Array.push(step)
    }
  )
  merged
}

/** Moves the steps of one author over those of another, as prosemirror-collab does: undo them, apply
    the other steps, and apply what is left of them after mapping. A step mirrors the map that undid
    it. */
let rebase = (tr: Transform.t, entries, over) => {
  entries->Array.toReversed->Array.forEach(entry => tr->Transform.step(Author.inverseOf(entry)))
  over->Array.forEach(step => tr->Transform.step(step))
  entries->Array.filterMapWithIndex((entry, i) => {
    let mapFrom = entries->Array.length - i
    Author.stepOf(entry)
    ->Step.map(tr.mapping->Mapping.slice(mapFrom))
    ->Option.filter(step => tr->Transform.maybeStep(step)->Result.isOk)
    ->Option.map(step => {
      tr.mapping->Mapping.setMirror(mapFrom - 1, tr.steps->Array.length - 1)
      step
    })
  })
}

/** What one round of concurrent editing did. */
type round = {
  first: int,
  sent: int,
  second: int,
  rebased: array<Step.t>,
  cursor: int,
  doc: Model.node,
  equal: bool,
}

/** The steps of the second author are rebased over those of the first. */
let collaborate = (schema, editing: Editing.t, base, burst) => {
  let first = Author.make(base)
  let second = Author.make(base)
  for _ in 1 to burst {
    editing->Editing.edit(first)
  }
  for _ in 1 to burst {
    editing->Editing.edit(second)
  }
  let sent =
    first.log
    ->Array.map(Author.stepOf)
    ->compress
    ->Array.map(step => schema->StepJson.fromJson(StepJson.toJson(step)))
  let tr = Transform.make(second.doc)
  let rebased = tr->rebase(second.log, sent)
  editing.hash = rebased->Array.reduce(editing.hash, Hash.step)
  let received = Transform.make(first.doc)
  rebased->Array.forEach(step => received->Transform.step(step))
  {
    first: first.log->Array.length,
    sent: sent->Array.length,
    second: second.log->Array.length,
    rebased,
    cursor: tr.mapping->Mapping.map(second.cursor),
    doc: tr.doc,
    equal: Fragment.equalNodes(received.doc, tr.doc),
  }
}
