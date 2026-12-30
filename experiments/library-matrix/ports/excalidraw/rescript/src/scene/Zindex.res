// element/zindex.ts: moves the selected elements through the z-order.

type direction = Left | Right

let positionOf = (elements, element) => elements->Array.findIndex(other => other === element)

/** The positions of the elements to move, and of deleted elements between two of them. */
let positionsToMove = (elements, toMove) => {
  let ids = Element.toMap(toMove)
  let positions = []
  let deleted = ref([])
  let deletedFrom = ref(-1)
  elements->Array.forEachWithIndex((element, position) =>
    if ids->Map.has(element.Element.id) {
      positions->Array.pushMany(deleted.contents)
      positions->Array.push(position)
      deleted := []
      deletedFrom := position + 1
    } else if element.isDeleted && deletedFrom.contents == position {
      deleted.contents->Array.push(position)
      deletedFrom := position + 1
    } else {
      deleted := []
    }
  )
  positions
}

let elementsAt = (elements, positions) => {
  let targets = Map.make()
  positions->Array.forEach(position => {
    let element = elements->Array.getUnsafe(position)
    targets->Map.set(element.Element.id, element)
  })
  targets
}

let contiguousRuns = positions => {
  let runs = []
  positions->Array.forEachWithIndex((position, i) =>
    switch runs->Array.at(-1) {
    | Some(run) if positions->Array.get(i - 1) == Some(position - 1) => run->Array.push(position)
    | _ => runs->Array.push([position])
    }
  )
  runs
}

/** The position that a run moves to: past the next visible element, or past its whole group. */
let targetPosition = (elements, boundary, direction) => {
  let count = Array.length(elements)
  let isVisible = position => !(elements->Array.getUnsafe(position)).Element.isDeleted
  let rec searchLeft = position =>
    position < 0 || isVisible(position) ? position : searchLeft(position - 1)
  let rec searchRight = position =>
    if position >= count {
      -1
    } else {
      isVisible(position) ? position : searchRight(position + 1)
    }
  let candidate = switch direction {
  | Left => searchLeft(Math.Int.max(0, boundary - 1))
  | Right => searchRight(boundary + 1)
  }
  switch elements->Array.get(candidate)->Option.flatMap(next => next.groupIds->Array.at(-1)) {
  | None => candidate
  | Some(groupId) =>
    let siblings = elements->Selection.elementsInGroup(groupId)
    switch direction {
    | Left => siblings->Array.at(0)
    | Right => siblings->Array.at(-1)
    }->Option.mapOr(candidate, positionOf(elements, _))
  }
}

let moveByOne = (all, elementIds, direction) => {
  let positions = all->positionsToMove(Selection.elements(all, elementIds))
  let targets = all->elementsAt(positions)
  let runs = contiguousRuns(positions)
  if direction == Right {
    runs->Array.reverse
  }
  let elements = runs->Array.reduce(all, (elements, run) => {
    let leading = run->Array.getUnsafe(0)
    let trailing = run->Array.getUnsafe(Array.length(run) - 1)
    let boundary = direction == Left ? leading : trailing
    let target = elements->targetPosition(boundary, direction)
    let part = (start, end) => elements->Array.slice(~start, ~end)
    let count = Array.length(elements)
    if target == -1 || target == boundary {
      elements
    } else {
      let moving = part(leading, trailing + 1)
      switch direction {
      | Left => [
          ...part(0, target),
          ...moving,
          ...part(target, leading),
          ...part(trailing + 1, count),
        ]
      | Right => [
          ...part(0, leading),
          ...part(trailing + 1, target + 1),
          ...moving,
          ...part(target + 1, count),
        ]
      }
    }
  })
  elements->Order.syncMoved(targets)
  elements
}

let moveToEnd = (elements, elementIds, direction) => {
  let selected = Element.toMap(Selection.elements(elements, elementIds))
  let toMove = elements->Array.filter(element => selected->Map.has(element.id))
  let positions = elements->positionsToMove(toMove)
  let targets = elements->elementsAt(positions)
  let count = Array.length(elements)
  let (leading, trailing) = switch direction {
  | Left => (0, positions->Array.at(-1)->Option.getOr(-1))
  | Right => (positions->Array.at(0)->Option.getOr(0), count - 1)
  }
  let displaced = []
  for position in leading to trailing {
    if !(positions->Array.includes(position)) {
      displaced->Array.push(elements->Array.getUnsafe(position))
    }
  }
  let moving = targets->Map.values->Array.fromIterator
  let before = elements->Array.slice(~start=0, ~end=leading)
  let after = elements->Array.slice(~start=trailing + 1)
  let moved = switch direction {
  | Left => [...before, ...moving, ...displaced, ...after]
  | Right => [...before, ...displaced, ...moving, ...after]
  }
  moved->Order.syncMoved(targets)
  moved
}
