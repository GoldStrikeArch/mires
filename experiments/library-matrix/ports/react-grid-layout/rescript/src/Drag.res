// core/interaction: moving an item and pushing the ones it hits.
open Model
open Geometry

type entry = {mutable item: layoutItem, order: int, mutable index: int, mutable maxEnd: float}

// The items sorted along the compaction axis, with the largest end up to each of them, so that a
// search can start behind the items that end too early.
module CollisionIndex = {
  type t = {
    axis: axis,
    sorted: bool,
    entries: array<entry>,
    byItem: Map.t<layoutItem, array<entry>>,
    mutable searchable: bool,
  }

  // A coordinate that is not finite breaks the order binary search needs.
  let checkCoordinates = (t, item: layoutItem) =>
    if !Float.isFinite(item.x) || !Float.isFinite(item.y) {
      t.searchable = false
    }

  // Recomputes from `start`; past `shifted`, stops once the maxima agree.
  let refresh = (t, start, shifted) => {
    let maxEnd = ref(
      switch t.entries[start - 1] {
      | Some(entry) => entry.maxEnd
      | None => -.infinity
      },
    )
    let i = ref(start)
    let count = t.entries->Array.length
    while i.contents < count {
      let entry = t.entries->Array.getUnsafe(i.contents)
      let end = t.axis.pos(entry.item) +. t.axis.size(entry.item)
      if !(end <= maxEnd.contents) {
        maxEnd := (Float.isNaN(end) ? infinity : end)
      }
      if i.contents > shifted && entry.maxEnd === maxEnd.contents {
        i := count
      } else {
        entry.maxEnd = maxEnd.contents
        entry.index = i.contents
        i := i.contents + 1
      }
    }
  }

  let make = (layout: layout, compactType) => {
    let t = {
      axis: compactType === Horizontal ? horizontal : vertical,
      sorted: compactType !== Free,
      entries: [],
      byItem: Map.make(),
      searchable: compactType !== Free,
    }
    layout->Array.forEachWithIndex((item, order) => {
      let entry = {item, order, index: order, maxEnd: 0.}
      t.entries->Array.push(entry)
      switch t.byItem->Map.get(item) {
      | None => t.byItem->Map.set(item, [entry])
      | Some(occurrences) => occurrences->Array.push(entry)
      }
      checkCoordinates(t, item)
    })
    if t.sorted {
      t.entries->Array.sort((a, b) => t.axis.compare(a.item, b.item))
    }
    refresh(t, 0, t.entries->Array.length)
    t
  }

  let replace = (t, item, copy, slots: layout) =>
    switch t.byItem->Map.get(item) {
    | None => ()
    | Some(occurrences) =>
      occurrences->Array.forEach(entry => {
        entry.item = copy
        slots->Array.setUnsafe(entry.order, copy)
      })
      t.byItem->Map.delete(item)->ignore
      t.byItem->Map.set(copy, occurrences)
    }

  let update = (t, item) => {
    checkCoordinates(t, item)
    switch t.byItem->Map.get(item) {
    | Some(occurrences) if t.sorted =>
      let {compare} = t.axis
      if !t.searchable {
        t.entries->Array.sort((a, b) => Int.toFloat(a.order - b.order))
        t.entries->Array.sort((a, b) => compare(a.item, b.item))
        refresh(t, 0, t.entries->Array.length)
      } else {
        let start = ref(t.entries->Array.length)
        let end = ref(0)
        for i in occurrences->Array.length - 1 downto 0 {
          let {index} = occurrences->Array.getUnsafe(i)
          start := Math.Int.min(start.contents, index)
          end := Math.Int.max(end.contents, index)
          t.entries->Array.splice(~start=index, ~remove=1, ~insert=[])
        }
        occurrences->Array.forEach(entry => {
          let low = ref(0)
          let high = ref(t.entries->Array.length)
          while low.contents < high.contents {
            let mid = (low.contents + high.contents) / 2
            let other = t.entries->Array.getUnsafe(mid)
            let order = compare(other.item, item)
            if (order !== 0. ? order : Int.toFloat(other.order - entry.order)) < 0. {
              low := mid + 1
            } else {
              high := mid
            }
          }
          t.entries->Array.splice(~start=low.contents, ~remove=0, ~insert=[entry])
          start := Math.Int.min(start.contents, low.contents)
          end := Math.Int.max(end.contents, low.contents)
        })
        refresh(t, start.contents, end.contents + occurrences->Array.length)
      }
    | _ => ()
    }
  }

  let scan = (t, item: layoutItem, visit) => {
    let count = t.entries->Array.length
    let low = ref(0)
    let high = ref(count)
    let start = t.axis.pos(item)
    let end = start +. t.axis.size(item)
    if t.searchable && Float.isFinite(start) && !Float.isNaN(end) {
      while low.contents < high.contents {
        let mid = (low.contents + high.contents) / 2
        if (t.entries->Array.getUnsafe(mid)).maxEnd <= start {
          low := mid + 1
        } else {
          high := mid
        }
      }
    }
    let i = ref(low.contents)
    while i.contents < count {
      let entry = t.entries->Array.getUnsafe(i.contents)
      if t.searchable && t.axis.pos(entry.item) >= end {
        i := count
      } else {
        if collides(entry.item, item) {
          visit(entry)
        }
        i := i.contents + 1
      }
    }
  }

  // A snapshot in sorted order; later moves only repair the index.
  let collisions = (t, item, ~reverse) => {
    let found = []
    scan(t, item, entry => found->Array.push(entry.item))
    if reverse {
      found->Array.reverse
    }
    found
  }

  // The first collision in the order of the layout.
  let first = (t, item) => {
    let first = ref(None)
    scan(t, item, entry =>
      switch first.contents {
      | Some({order}) if order <= entry.order => ()
      | _ => first := Some(entry)
      }
    )
    first.contents->Option.map(entry => entry.item)
  }
}

type outcome = Moved | Overlapped | Rejected

// Moves items of a working layout. Writes go to private copies, made on the first write.
type resolver = {
  compactType: compactType,
  slots: layout,
  originals: Map.t<layoutItem, layoutItem>,
  copies: Map.t<layoutItem, layoutItem>,
  mutable index: option<CollisionIndex.t>,
}

let latest = (t, item) => t.copies->Map.get(item)->Option.getOr(item)
let writable = (t, item: layoutItem) =>
  if t.originals->Map.has(item) {
    item
  } else {
    switch t.copies->Map.get(item) {
    | Some(copy) => copy
    | None =>
      let copy = {...item, i: item.i}
      t.copies->Map.set(item, copy)
      t.originals->Map.set(copy, item)
      switch t.index {
      | Some(index) => index->CollisionIndex.replace(item, copy, t.slots)
      | None =>
        t.slots->Array.forEachWithIndex((slot, n) =>
          if slot === item {
            t.slots->Array.setUnsafe(n, copy)
          }
        )
      }
      copy
    }
  }
let collisionIndex = t =>
  switch t.index {
  | Some(index) => index
  | None =>
    let index = CollisionIndex.make(t.slots, t.compactType)
    t.index = Some(index)
    index
  }
let isFixed = (item: layoutItem) => item.static && item.isDraggable !== Some(true)

let rec step = (t, item, ~x, ~y, ~isUserAction, ~preventCollision, ~allowOverlap=false) => {
  let item = latest(t, item)
  if isFixed(item) || (y === Some(item.y) && x === Some(item.x)) {
    Moved
  } else {
    let item = writable(t, item)
    let oldX = item.x
    let oldY = item.y
    x->Option.forEach(x => item.x = x)
    y->Option.forEach(y => item.y = y)
    item.moved = true
    let built = t.index !== None
    let index = collisionIndex(t)
    if built {
      index->CollisionIndex.update(item)
    }
    let reverse = switch (t.compactType, x, y) {
    | (Vertical, _, Some(y)) => oldY >= y
    | (Horizontal, Some(x), _) => oldX >= x
    | _ => false
    }
    let collisions = index->CollisionIndex.collisions(item, ~reverse)
    if collisions->Array.length > 0 && allowOverlap {
      Overlapped
    } else if collisions->Array.length > 0 && preventCollision {
      item.x = oldX
      item.y = oldY
      item.moved = false
      index->CollisionIndex.update(item)
      Rejected
    } else {
      collisions->Array.forEach(collision => {
        let collision = latest(t, collision)
        if !collision.moved {
          if collision.static {
            pushAway(t, collision, item, ~isUserAction)
          } else {
            pushAway(t, item, collision, ~isUserAction)
          }
        }
      })
      Moved
    }
  }
}
and pushAway = (t, collidesWith: layoutItem, item: layoutItem, ~isUserAction) => {
  let isHorizontal = t.compactType === Horizontal
  let isVertical = t.compactType === Vertical
  let preventCollision = collidesWith.static
  let pushOne = () =>
    if isHorizontal || isVertical {
      step(
        t,
        item,
        ~x=isHorizontal ? Some(item.x +. 1.) : None,
        ~y=isVertical ? Some(item.y +. 1.) : None,
        ~isUserAction=false,
        ~preventCollision,
      )->ignore
    }
  if isUserAction {
    // Is there room on the other side?
    let probe = newItem(
      "-1",
      ~x=isHorizontal ? Math.max(collidesWith.x -. item.w, 0.) : item.x,
      ~y=isVertical ? Math.max(collidesWith.y -. item.h, 0.) : item.y,
      ~w=item.w,
      ~h=item.h,
    )
    switch collisionIndex(t)->CollisionIndex.first(probe) {
    | None =>
      step(
        t,
        item,
        ~x=isHorizontal ? Some(probe.x) : None,
        ~y=isVertical ? Some(probe.y) : None,
        ~isUserAction=false,
        ~preventCollision,
      )->ignore
    | Some(first) if t.compactType === Free && first.y +. first.h > collidesWith.y =>
      let above = writable(t, collidesWith)
      let below = writable(t, item)
      above.y = below.y
      below.y = below.y +. above.h
    | Some(first) if isHorizontal && collidesWith.x +. collidesWith.w > first.x =>
      step(
        t,
        collidesWith,
        ~x=Some(item.x),
        ~y=None,
        ~isUserAction=false,
        ~preventCollision,
      )->ignore
    | Some(_) => pushOne()
    }
  } else {
    pushOne()
  }
}

let isShallowEqual = (a: layoutItem, b: layoutItem) =>
  a.i === b.i &&
  Object.is(a.x, b.x) &&
  Object.is(a.y, b.y) &&
  Object.is(a.w, b.w) &&
  Object.is(a.h, b.h) &&
  a.minW === b.minW &&
  a.maxW === b.maxW &&
  a.minH === b.minH &&
  a.maxH === b.maxH &&
  a.moved === b.moved &&
  a.static === b.static &&
  a.isDraggable === b.isDraggable &&
  a.isResizable === b.isResizable &&
  a.resizeHandles === b.resizeHandles &&
  a.constraints === b.constraints &&
  a.isBounded === b.isBounded

// Moves an item as the user does. Shares unchanged items with `layout`, which stays as it is, and
// returns `layout` itself when nothing changed.
let moveWithoutMutation = (
  layout: layout,
  item,
  ~compactType,
  ~x,
  ~y,
  ~preventCollision,
  ~allowOverlap,
) => {
  let entry = layout->Array.includes(item) ? item : findById(layout, item.i)->Option.getOr(item)
  if isFixed(entry) || (entry.y === y && entry.x === x) {
    layout->Array.copy
  } else {
    let working = layout->Array.copy
    let resolver = {
      compactType,
      slots: working,
      originals: Map.make(),
      copies: Map.make(),
      index: None,
    }
    let outcome =
      resolver->step(
        entry,
        ~x=Some(x),
        ~y=Some(y),
        ~isUserAction=true,
        ~preventCollision,
        ~allowOverlap,
      )
    let result = switch outcome {
    | Rejected => working
    | Overlapped => clone(working)
    | Moved => working->Array.copy
    }
    let unchanged = ref(outcome === Rejected)
    result->Array.forEachWithIndex((moved, n) =>
      switch resolver.originals->Map.get(moved) {
      | None => ()
      | Some(original) if isShallowEqual(moved, original) => result->Array.setUnsafe(n, original)
      | Some(_) => unchanged := false
      }
    )
    unchanged.contents ? layout : result
  }
}

// A horizontal drag resolves every step against the layout it started from, without the item.
type horizontalBase = {
  oldLayout: layout,
  oldItem: layoutItem,
  slot: int,
  cols: float,
  compactor: compactor,
  restCompacted: layout,
  owned: WeakSet.t<layout>,
}
type resolved = {newLayout: layout, compacted: layout, moved: layoutItem}

let createHorizontalBase = (layout: layout, item, compactor: compactor, ~cols) =>
  if (
    compactor.compactType !== Horizontal ||
    compactor.allowOverlap ||
    compactor.preventCollision ||
    isFixed(item)
  ) {
    None
  } else {
    switch layout->Array.indexOf(item) {
    | -1 => None
    | slot =>
      let rest = layout->Array.filterWithIndex((_, n) => n !== slot)
      Some({
        oldLayout: layout,
        oldItem: cloneItem(item),
        slot,
        cols,
        compactor,
        restCompacted: compactor.compact(clone(rest), cols),
        owned: WeakSet.make()->WeakSet.add(layout),
      })
    }
  }

let resolveHorizontal = (base, ~x, ~y, compactor: compactor, ~cols) =>
  if x === base.oldItem.x && y === base.oldItem.y {
    {
      newLayout: base.oldLayout,
      compacted: base.oldLayout,
      moved: base.oldLayout[base.slot]->Option.getOr(base.oldItem),
    }
  } else {
    let placed = {...base.oldItem, x: Math.max(cols, x) +. 100., y}
    let working = Array.concatMany(
      base.restCompacted->Array.slice(~start=0, ~end=base.slot),
      [[placed], base.restCompacted->Array.slice(~start=base.slot)],
    )
    let newLayout = moveWithoutMutation(
      working,
      placed,
      ~compactType=compactor.compactType,
      ~x,
      ~y,
      ~preventCollision=false,
      ~allowOverlap=false,
    )
    let compacted = compactor.compact(clone(newLayout), cols)
    base.owned->WeakSet.add(compacted)->ignore
    {newLayout, compacted, moved: newLayout[base.slot]->Option.getOr(placed)}
  }
