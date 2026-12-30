// Undo and redo over the element deltas, as in history.mjs of the reference, and the snapshots of
// element/store.ts that the deltas are made from.

type t = {
  scene: Scene.t,
  mutable snapshot: Map.t<string, Element.t>,
  undoStack: array<Delta.changes>,
  redoStack: array<Delta.changes>,
}

/** A snapshot of the elements that shares the copies of unchanged ones with the previous snapshot;
    the previous snapshot itself if nothing changed. */
let capture = (previous, elements) => {
  let changed = Map.make()
  previous->Map.forEach((element: Element.t) =>
    if !(elements->Map.has(element.id)) {
      changed->Map.set(element.id, element->Element.with({isDeleted: true}))
    }
  )
  elements->Map.forEach((element: Element.t) =>
    switch previous->Map.get(element.id) {
    | Some(before) if before.Element.version >= element.version => ()
    | _ => changed->Map.set(element.id, element)
    }
  )
  if Map.size(changed) == 0 {
    previous
  } else {
    let snapshot = Map.make()
    previous->Map.forEach(element => snapshot->Map.set(element.id, element))
    changed->Map.forEach(element => snapshot->Map.set(element.id, Element.deepCopy(element)))
    snapshot
  }
}

let make = scene => {
  scene,
  snapshot: capture(Map.make(), scene.Scene.byId),
  undoStack: [],
  redoStack: [],
}

let record = history => {
  let next = capture(history.snapshot, history.scene.byId)
  if next !== history.snapshot {
    let changes = Delta.calculate(history.snapshot, next)
    history.snapshot = next
    if !Delta.isEmpty(changes) {
      history.undoStack->Array.push(Delta.inverse(changes))
      history.redoStack->Array.splice(
        ~start=0,
        ~remove=Array.length(history.redoStack),
        ~insert=[],
      )
    }
  }
}

/** Goes through the entries of one stack until something shows, and puts their inverse on the other
    stack. */
let travel = (history, from, to) => {
  let rec go = elements =>
    switch from->Array.pop {
    | None => elements
    | Some(changes) =>
      let (next, visible) = changes->Delta.applyTo(elements)
      let snapshot = capture(history.snapshot, next)
      let latest = changes->Delta.applyLatest(history.snapshot, snapshot)
      to->Array.push(Delta.inverse(Delta.isEmpty(latest) ? changes : latest))
      history.snapshot = snapshot
      visible ? next : go(next)
    }
  if Array.length(from) == 0 {
    false
  } else {
    let elements = go(history.scene.byId)
    history.scene->Scene.replaceAll(elements->Map.values->Array.fromIterator)
    true
  }
}

let undo = history => history->travel(history.undoStack, history.redoStack)
let redo = history => history->travel(history.redoStack, history.undoStack)
