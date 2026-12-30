// The element half of element/delta.ts: what changed between two states of the scene, in both
// directions, and how to apply it to a later state.

type side = Element.update

/** The properties before and after a change. */
type t = {deleted: side, inserted: side}

/** Deltas by element. Which map an element is in depends on what happens to `isDeleted`. */
type changes = {
  added: Map.t<string, t>,
  removed: Map.t<string, t>,
  updated: Map.t<string, t>,
}

let sameRoundPoints = (a: array<Point.t>, b: array<Point.t>) =>
  Array.length(a) == Array.length(b) &&
    a->Array.everyWithIndex((p, i) => {
      let q = b->Array.getUnsafe(i)
      p.x == q.x && p.y == q.y
    })

let sameStrings = (a: array<string>, b: array<string>) =>
  Array.length(a) == Array.length(b) &&
    a->Array.everyWithIndex((text, i) => text == b->Array.getUnsafe(i))

/** All properties of an element. */
let everything = (element: Element.t): side => {
  x: element.x,
  y: element.y,
  width: element.width,
  height: element.height,
  angle: element.angle,
  points: element.points,
  backgroundColor: element.backgroundColor,
  strokeWidth: element.strokeWidth,
  roundness: element.roundness,
  groupIds: element.groupIds,
  index: ?element.index,
  isDeleted: element.isDeleted,
  version: element.version,
  versionNonce: element.versionNonce,
}

/** The properties of `element` that are different in `other`. */
let differences = (element: Element.t, other: Element.t): side => {
  let unless = (same, value) => same ? None : Some(value)
  {
    x: ?unless(element.x == other.x, element.x),
    y: ?unless(element.y == other.y, element.y),
    width: ?unless(element.width == other.width, element.width),
    height: ?unless(element.height == other.height, element.height),
    angle: ?unless(element.angle == other.angle, element.angle),
    points: ?unless(sameRoundPoints(element.points, other.points), element.points),
    backgroundColor: ?unless(
      element.backgroundColor == other.backgroundColor,
      element.backgroundColor,
    ),
    strokeWidth: ?unless(element.strokeWidth == other.strokeWidth, element.strokeWidth),
    roundness: ?unless(element.roundness == other.roundness, element.roundness),
    groupIds: ?unless(sameStrings(element.groupIds, other.groupIds), element.groupIds),
    index: ?(element.index === other.index ? None : element.index),
    isDeleted: ?unless(element.isDeleted == other.isDeleted, element.isDeleted),
    version: ?unless(element.version == other.version, element.version),
    versionNonce: ?unless(element.versionNonce == other.versionNonce, element.versionNonce),
  }
}

/** The same properties as `side` has, with the values of `element`. */
let refresh = (side: side, element: Element.t): side => {
  let current = (property, value) => property->Option.map(_ => value)
  {
    x: ?current(side.x, element.x),
    y: ?current(side.y, element.y),
    width: ?current(side.width, element.width),
    height: ?current(side.height, element.height),
    angle: ?current(side.angle, element.angle),
    points: ?current(side.points, element.points),
    backgroundColor: ?current(side.backgroundColor, element.backgroundColor),
    strokeWidth: ?current(side.strokeWidth, element.strokeWidth),
    roundness: ?current(side.roundness, element.roundness),
    groupIds: ?current(side.groupIds, element.groupIds),
    index: ?(side.index->Option.isSome ? element.index : None),
    isDeleted: ?current(side.isDeleted, element.isDeleted),
    version: ?current(side.version, element.version),
    versionNonce: ?current(side.versionNonce, element.versionNonce),
  }
}

/** Does any property that both sides have differ? */
let isInnerDifferent = (a: side, b: side) => {
  let differs = (a, b, same) =>
    switch (a, b) {
    | (Some(a), Some(b)) => !same(a, b)
    | _ => false
    }
  let equal = (a, b) => a === b
  differs(a.x, b.x, equal) ||
  differs(a.y, b.y, equal) ||
  differs(a.width, b.width, equal) ||
  differs(a.height, b.height, equal) ||
  differs(a.angle, b.angle, equal) ||
  differs(a.points, b.points, sameRoundPoints) ||
  differs(a.backgroundColor, b.backgroundColor, equal) ||
  differs(a.strokeWidth, b.strokeWidth, equal) ||
  differs(a.roundness, b.roundness, equal) ||
  differs(a.groupIds, b.groupIds, sameStrings) ||
  differs(a.index, b.index, equal) ||
  differs(a.isDeleted, b.isDeleted, equal) ||
  differs(a.version, b.version, equal) ||
  differs(a.versionNonce, b.versionNonce, equal)
}

let none = () => {added: Map.make(), removed: Map.make(), updated: Map.make()}

let isEmpty = ({added, removed, updated}) =>
  Map.size(added) == 0 && Map.size(removed) == 0 && Map.size(updated) == 0

let calculate = (previous, next) => {
  let changes = none()
  previous->Map.forEach((element: Element.t) =>
    if !(next->Map.has(element.id)) {
      let inserted: side = {
        isDeleted: true,
        version: element.version + 1,
        versionNonce: Seeded.integer(),
      }
      let deleted = {...everything(element), isDeleted: false}
      changes.removed->Map.set(element.id, {deleted, inserted})
    }
  )
  next->Map.forEach((element: Element.t) =>
    switch previous->Map.get(element.id) {
    | None =>
      let deleted: side = {
        isDeleted: true,
        version: element.version - 1,
        versionNonce: Seeded.integer(),
      }
      let inserted = {...everything(element), isDeleted: false}
      changes.added->Map.set(element.id, {deleted, inserted})
    | Some(before) if before.Element.versionNonce != element.versionNonce =>
      let delta = {deleted: differences(before, element), inserted: differences(element, before)}
      let kind = switch (before.isDeleted, element.isDeleted) {
      | (true, false) => changes.added
      | (false, true) => changes.removed
      | _ => changes.updated
      }
      kind->Map.set(element.id, delta)
    | Some(_) => ()
    }
  )
  changes
}

let mapDeltas = (deltas, change) => {
  let changed = Map.make()
  deltas->Map.forEachWithKey((delta, id) => changed->Map.set(id, change(delta)))
  changed
}

/** The changes that lead back. */
let inverse = ({added, removed, updated}) => {
  let swap = ({deleted, inserted}) => {deleted: inserted, inserted: deleted}
  {
    added: removed->mapDeltas(swap),
    removed: added->mapDeltas(swap),
    updated: updated->mapDeltas(swap),
  }
}

/** Updates both sides of each delta to the elements before and after it was applied. */
let applyLatest = ({added, removed, updated}, previous, next) => {
  let changes = none()
  let refreshed = (side, elements, id) =>
    elements->Map.get(id)->Option.mapOr(side, element => side->refresh(element))
  [added, removed, updated]->Array.forEach(deltas =>
    deltas->Map.forEachWithKey(({deleted, inserted}, id) => {
      let delta = {
        deleted: deleted->refreshed(previous, id),
        inserted: inserted->refreshed(next, id),
      }
      if isInnerDifferent(delta.deleted, delta.inserted) {
        let wasDeleted = delta.deleted.isDeleted == Some(true)
        let isDeleted = delta.inserted.isDeleted == Some(true)
        let kind = if wasDeleted && !isDeleted {
          changes.added
        } else if !wasDeleted && isDeleted {
          changes.removed
        } else {
          changes.updated
        }
        kind->Map.set(id, delta)
      }
    })
  )
  changes
}

type flags = {mutable visible: bool, mutable order: bool}

/** Would the change show? A new index alone does not. */
let isVisible = (element: Element.t, side: side) =>
  switch (element.isDeleted, side.isDeleted) {
  | (true, Some(false)) => true
  | (true, _) => false
  | (false, Some(true)) => true
  | (false, _) => isInnerDifferent(everything(element), {...side, index: ?None})
  }

let applyDelta = (element, {deleted, inserted}, flags) => {
  // A change that is undone is a new change, so it gets a version of its own.
  let side = {...inserted, version: ?None, versionNonce: ?None}
  if !flags.visible {
    flags.visible = isVisible(element, side)
  }
  if !flags.order {
    flags.order = deleted.index !== inserted.index
  }
  element->Element.with(side)
}

/** Sorts the elements by their index and repairs the indices of the changed ones that moved. */
let reorder = (elements, changed, flags) =>
  if !flags.order {
    elements
  } else {
    let unordered = elements->Map.values->Array.fromIterator
    let ordered = unordered->Array.toSorted(Order.compare)
    let moved = Map.make()
    unordered->Array.forEachWithIndex((element, position) =>
      if element !== ordered->Array.getUnsafe(position) && changed->Set.has(element.Element.id) {
        moved->Map.set(element.id, element)
      }
    )
    if Map.size(moved) > 0 {
      flags.visible = true
    }
    ordered->Order.syncMoved(moved)
    Element.toMap(ordered)
  }

/** Applies the changes to new versions of the elements. Also tells whether anything shows. The scene
    keeps its deleted elements, so every element of a delta is there. */
let applyTo = ({added, removed, updated}, elements) => {
  let next = elements->Map.entries->Map.fromIterator
  let flags = {visible: false, order: false}
  let changed = Set.make()
  [added, removed, updated]->Array.forEach(deltas =>
    deltas->Map.forEachWithKey((delta, id) =>
      switch next->Map.get(id) {
      | Some(element) =>
        let element = element->applyDelta(delta, flags)
        next->Map.set(id, element)
        changed->Set.add(id)
      | None => ()
      }
    )
  )
  let next = next->reorder(changed, flags)
  // The package makes a scene here to update bindings with. There are none, but it also checks all
  // indices and takes a random number for its nonce.
  let _ = Scene.make(next->Map.values->Array.fromIterator)
  (next, flags.visible)
}
