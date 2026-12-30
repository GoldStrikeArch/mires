// core/compaction/classic and core/compactors.
open Model
open Geometry

type context = {
  layout: layout,
  firstIndices: Map.t<string, int>,
  hasStatics: bool,
  pending: option<LaneIndex.t>,
}

let firstPositions = (layout: layout, key) => {
  let positions = Map.make()
  layout->Array.forEachWithIndex((item, index) => {
    let key = key(item)
    if !(positions->Map.has(key)) {
      positions->Map.set(key, index)
    }
  })
  positions
}
let indexOf = (context, item: layoutItem) =>
  context.firstIndices->Map.get(item.i)->Option.getOr(-1)

// Puts `item` at `moveTo` after pushing the later items it would hit out of the way. Those are
// items of the input layout, which are compacted after this one.
let rec resolveCollision = (context, item, moveTo, axis, itemIndex) => {
  let {layout, pending} = context
  let tracked = switch (pending, layout[itemIndex]) {
  | (Some(pending), Some(slot)) if slot === item => Some(pending)
  | _ => None
  }
  tracked->Option.forEach(pending => pending->LaneIndex.remove(itemIndex))
  axis.setPos(item, axis.pos(item) +. 1.)
  let visit = (other: layoutItem) =>
    if collides(item, other) {
      resolveCollision(context, other, moveTo +. axis.size(item), axis, indexOf(context, other))
    }
  switch pending {
  | Some(pending) =>
    pending
    ->LaneIndex.collisionsAfter(item, itemIndex)
    ->Array.forEach(index => {
      let other = layout->Array.getUnsafe(index)
      if !other.static {
        visit(other)
      }
    })
  | None =>
    let k = ref(itemIndex + 1)
    while k.contents < layout->Array.length {
      let other = layout->Array.getUnsafe(k.contents)
      if !other.static && !context.hasStatics && other.y > item.y +. item.h {
        k := layout->Array.length
      } else {
        if !other.static {
          visit(other)
        }
        k := k.contents + 1
      }
    }
  }
  axis.setPos(item, moveTo)
  tracked->Option.forEach(pending => pending->LaneIndex.add(itemIndex))
}

let blockerOf = (compareWith, item, placed) =>
  switch placed {
  | Some(placed) => placed->LaneIndex.firstCollision(item)
  | None => firstCollision(compareWith, item)
  }

let reachSteps = (item: layoutItem, other: layoutItem, axis, start, steps) =>
  if (
    other.i === item.i ||
    axis.cross(item) +. axis.crossSize(item) <= axis.cross(other) ||
    axis.cross(item) >= axis.cross(other) +. axis.crossSize(other)
  ) {
    steps
  } else {
    let distance = Math.max(1., Math.floor(start -. (axis.pos(other) +. axis.size(other))) +. 1.)
    let position = start -. distance
    if (
      distance >= steps ||
      position +. axis.size(item) <= axis.pos(other) ||
      position >= axis.pos(other) +. axis.size(other)
    ) {
      steps
    } else {
      distance
    }
  }

// Moves the item one unit at a time towards 0 until it collides.
let moveTowardOrigin = (compareWith: layout, item, axis, placed) => {
  let start = axis.pos(item)
  if start > 0. && blockerOf(compareWith, item, placed) === None {
    switch placed {
    | Some(placed) => axis.setPos(item, placed->LaneIndex.stopPosition(item))
    | None =>
      let steps =
        compareWith->Array.reduce(Math.ceil(start), (steps, other) =>
          reachSteps(item, other, axis, start, steps)
        )
      axis.setPos(item, start -. steps)
    }
  }
}

let rowPast = (y, blocker: layoutItem) => {
  let end = blocker.y +. blocker.h
  let steps = ref(Math.max(1., Math.ceil(end -. y)))
  while (
    steps.contents > 1. &&
    steps.contents -. 1. < steps.contents &&
    advanceRows(y, steps.contents -. 1.) >= end
  ) {
    steps := steps.contents -. 1.
  }
  let next = advanceRows(y, steps.contents)
  next > y ? next : end
}

// The last row the item can go to before it pushes a later one.
let pushRow = (context, item: layoutItem) => {
  let {layout, hasStatics} = context
  let left = item.x +. 1.
  let right = left +. item.w
  let stop = ref(infinity)
  let barrier = ref(-.infinity)
  for i in indexOf(context, item) + 1 to layout->Array.length - 1 {
    let other = layout->Array.getUnsafe(i)
    if !other.static {
      let from = Math.max(other.y, barrier.contents) -. item.h
      if !hasStatics {
        barrier := Math.max(barrier.contents, other.y)
      }
      if (
        !(other.i === item.i || other.x >= right || other.x +. other.w <= left) &&
        other.y +. other.h > Math.max(from, item.y)
      ) {
        stop := Math.min(stop.contents, from)
      }
    }
  }
  if stop.contents === infinity {
    infinity
  } else if !(stop.contents > item.y) {
    item.y
  } else {
    advanceRows(item.y, Math.max(0., Math.floor(stop.contents -. item.y) -. 1.))
  }
}

// Wraps an item that no longer fits its row to a later one.
let wrapOverflow = (compareWith, item: layoutItem, cols, context, placed) =>
  if item.x +. item.w > cols {
    item.x = cols -. item.w
    let previous = item.y
    item.y = item.y +. 1.
    let blocker = ref(blockerOf(compareWith, item, placed))
    if blocker.contents !== None {
      let rawStop = pushRow(context, item)
      let stop = rawStop +. 1. > rawStop ? rawStop : infinity
      let searching = ref(true)
      while searching.contents {
        switch blocker.contents {
        | Some(hit) if item.y < stop && hit.x +. hit.w +. item.w > cols =>
          let next = Math.min(stop, rowPast(item.y, hit))
          if next > item.y {
            item.y = next
            blocker := blockerOf(compareWith, item, placed)
          } else {
            searching := false
          }
        | _ => searching := false
        }
      }
    }
    switch blocker.contents {
    | Some(hit) if item.y === previous =>
      let past = rowPast(item.y, hit)
      if past > item.y {
        item.y = past
      }
    | _ => ()
    }
    moveTowardOrigin(compareWith, item, horizontal, placed)
  }

let compactItem = (compareWith, item: layoutItem, axis, cols, maxY, context, placed) => {
  item.x = Math.max(item.x, 0.)
  item.y = Math.max(item.y, 0.)
  if axis.isVertical {
    item.y = Math.min(maxY, item.y)
  }
  moveTowardOrigin(compareWith, item, axis, placed)
  let rec resolve = () =>
    switch blockerOf(compareWith, item, placed) {
    | None => ()
    | Some(hit) =>
      let moveTo = axis.pos(hit) +. axis.size(hit)
      resolveCollision(context, item, moveTo, axis, indexOf(context, item))
      if !axis.isVertical {
        wrapOverflow(compareWith, item, cols, context, placed)
      }
      resolve()
    }
  resolve()
  axis.setPos(item, Math.max(axis.pos(item), 0.))
}

let compactAlong = axis => (layout, cols) => {
  let layout = normalize(layout)
  let compareWith = statics(layout)
  let hasStatics = compareWith->Array.length > 0
  let maxY = ref(axis.isVertical ? bottom(compareWith) : 0.)
  let sorted = layout->Array.toSorted(axis.compare)
  let count = sorted->Array.length
  let originalIndices = firstPositions(layout, item => item)
  let indexed = LaneIndex.indexable(sorted, cols) && LaneIndex.isWorthwhile(sorted, axis)
  let placed = indexed ? Some(LaneIndex.make(compareWith, axis, count)) : None
  let pending = indexed && hasStatics ? Some(LaneIndex.make(sorted, axis, count)) : None
  placed->Option.forEach(placed =>
    compareWith->Array.forEachWithIndex((_, index) => placed->LaneIndex.add(index))
  )
  pending->Option.forEach(pending =>
    sorted->Array.forEachWithIndex((item, index) =>
      if !item.static {
        pending->LaneIndex.add(index)
      }
    )
  )
  let context = {
    layout: sorted,
    firstIndices: firstPositions(sorted, item => item.i),
    hasStatics,
    pending,
  }
  let out = layout->Array.copy
  sorted->Array.forEach(original => {
    let item = cloneItem(original)
    if !item.static {
      compactItem(compareWith, item, axis, cols, maxY.contents, context, placed)
      if axis.isVertical {
        maxY := Math.max(maxY.contents, item.y +. item.h)
      }
      compareWith->Array.push(item)
      placed->Option.forEach(placed => placed->LaneIndex.add(compareWith->Array.length - 1))
    }
    originalIndices->Map.get(original)->Option.forEach(index => out->Array.setUnsafe(index, item))
    item.moved = false
  })
  out
}

let compactVertical = compactAlong(vertical)
let compactHorizontal = compactAlong(horizontal)
let keepPlaces = (layout, _cols) => clone(normalize(layout))

let compactorFor = (compactType, ~allowOverlap=false, ~preventCollision=false) => {
  compactType,
  allowOverlap,
  preventCollision,
  compact: switch compactType {
  | Vertical if !allowOverlap => compactVertical
  | Horizontal if !allowOverlap => compactHorizontal
  | _ => keepPlaces
  },
}
let default = compactorFor(Vertical)
let isSame = (a, b) =>
  a === b ||
    (a.compactType === b.compactType &&
    a.allowOverlap === b.allowOverlap &&
    a.preventCollision === b.preventCollision &&
    a.compact === b.compact)
