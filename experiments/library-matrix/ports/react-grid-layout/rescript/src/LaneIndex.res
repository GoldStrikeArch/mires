// core/compaction/cellIndex: the items of each column (or row), sorted by position.
open Model
open Geometry

let maxColumns = 48.
let minIndexedItems = 32
let maxLanesPerItem = 32.
@val @scope("Number") external isSafeInteger: float => bool = "isSafeInteger"

// Whether the index covers this layout: whole, unique and not too wide.
let indexable = (layout: layout, cols) =>
  layout->Array.length >= minIndexedItems &&
  isInteger(cols) &&
  cols >= 1. &&
  cols <= maxColumns && {
    let ids = Set.make()
    let maxBottom = ref(0.)
    let totalH = ref(0.)
    layout->Array.every(({i, x, y, w, h}) =>
      if ids->Set.has(i) {
        false
      } else {
        ids->Set.add(i)
        if !(isInteger(x) && isInteger(y) && isInteger(w) && isInteger(h)) {
          false
        } else if x < 0. || y < 0. || w < 1. || h < 1. || w > cols || x +. w > maxColumns {
          false
        } else {
          let itemBottom = y +. h
          isSafeInteger(itemBottom) && {
            maxBottom := Math.max(maxBottom.contents, itemBottom)
            totalH := totalH.contents +. h
            isSafeInteger(maxBottom.contents +. 2. *. totalH.contents)
          }
        }
      }
    )
  }

let isWorthwhile = (layout: layout, axis) => {
  let lanes = ref(0.)
  let movable = ref(0.)
  layout->Array.forEach(item => {
    if !item.static {
      movable := movable.contents +. 1.
    }
    lanes := lanes.contents +. axis.crossSize(item)
  })
  lanes.contents <= maxLanesPerItem *. movable.contents
}

type t = {
  items: layout,
  axis: axis,
  lanes: Map.t<float, array<int>>,
  // The longest item added: how far before a query an overlap can start.
  mutable longest: float,
  mutable stamp: int,
  stamps: Int32Array.t,
}

let make = (items, axis, capacity) => {
  items,
  axis,
  lanes: Map.make(),
  longest: 0.,
  stamp: 0,
  stamps: Int32Array.fromLength(capacity),
}

let item = (t, index) => t.items->Array.getUnsafe(index)

let forEachLane = (t, item, visit) => {
  let unit = ref(t.axis.cross(item))
  while unit.contents < t.axis.cross(item) +. t.axis.crossSize(item) {
    visit(unit.contents)
    unit := unit.contents +. 1.
  }
}

// The first slot of the lane whose item starts at or after `from`.
let lowerBound = (t, lane, from) => {
  let low = ref(0)
  let high = ref(lane->Array.length)
  while low.contents < high.contents {
    let mid = (low.contents + high.contents) / 2
    if t.axis.pos(t->item(lane->Array.getUnsafe(mid))) < from {
      low := mid + 1
    } else {
      high := mid
    }
  }
  low.contents
}

let add = (t, index) => {
  let added = t->item(index)
  t.longest = Math.max(t.longest, t.axis.size(added))
  t->forEachLane(added, unit => {
    let lane = switch t.lanes->Map.get(unit) {
    | Some(lane) => lane
    | None =>
      let lane = []
      t.lanes->Map.set(unit, lane)
      lane
    }
    let start = t->lowerBound(lane, t.axis.pos(added) +. 1.)
    lane->Array.splice(~start, ~remove=0, ~insert=[index])
  })
}

let remove = (t, index) => {
  let removed = t->item(index)
  t->forEachLane(removed, unit =>
    t.lanes
    ->Map.get(unit)
    ->Option.forEach(lane => {
      let k = ref(t->lowerBound(lane, t.axis.pos(removed)))
      while k.contents < lane->Array.length && lane->Array.getUnsafe(k.contents) !== index {
        k := k.contents + 1
      }
      if k.contents < lane->Array.length {
        lane->Array.splice(~start=k.contents, ~remove=1, ~insert=[])
      }
    })
  )
}

let overlapping = (t, query, visit) => {
  let {pos, size} = t.axis
  let from = pos(query)
  let to = from +. size(query)
  t->forEachLane(query, unit =>
    t.lanes
    ->Map.get(unit)
    ->Option.forEach(lane => {
      let k = ref(t->lowerBound(lane, from -. t.longest +. 1.))
      while k.contents < lane->Array.length {
        let index = lane->Array.getUnsafe(k.contents)
        let other = t->item(index)
        if pos(other) >= to {
          k := lane->Array.length
        } else {
          if pos(other) +. size(other) > from {
            visit(index)
          }
          k := k.contents + 1
        }
      }
    })
  )
}

// The colliding item with the lowest index.
let firstCollision = (t, query) => {
  let first = ref(None)
  t->overlapping(query, index =>
    switch first.contents {
    | Some(lowest) if lowest <= index => ()
    | _ => first := Some(index)
    }
  )
  first.contents->Option.map(index => t->item(index))
}

// The indices after `after` of the items that collide with `query`, in order.
let collisionsAfter = (t, query, after) => {
  t.stamp = t.stamp + 1
  let {stamp, stamps} = t
  let found = []
  t->overlapping(query, index =>
    if index > after && stamps->TypedArray.get(index) !== Some(stamp) {
      stamps->TypedArray.set(index, stamp)
      found->Array.push(index)
    }
  )
  found->Array.sort((a, b) => Int.toFloat(a - b))
  found
}

// Where `query`, which collides with nothing, stops on its way to 0: the first position that
// collides, so that the caller resolves it and pushes later items.
let stopPosition = (t, query) => {
  let {pos, size} = t.axis
  let best = ref(0.)
  t->forEachLane(query, unit =>
    t.lanes
    ->Map.get(unit)
    ->Option.forEach(lane => {
      let k = ref(t->lowerBound(lane, pos(query)) - 1)
      while k.contents >= 0 {
        let other = t->item(lane->Array.getUnsafe(k.contents))
        if pos(other) +. t.longest <= best.contents {
          k := -1
        } else {
          best := Math.max(best.contents, pos(other) +. size(other))
          k := k.contents - 1
        }
      }
    })
  )
  best.contents > 0. ? best.contents -. 1. : 0.
}
