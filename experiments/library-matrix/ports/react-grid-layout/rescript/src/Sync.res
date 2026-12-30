// react/utils: comparing layouts and keeping one in step with the grid's children.
open Model
open Geometry

let isSameNumber = (a: float, b: float) => a === b || (Float.isNaN(a) && Float.isNaN(b))
let isSameHandles = (a: option<array<handle>>, b) =>
  switch (a, b) {
  | (Some(a), Some(b)) =>
    a === b ||
      (a->Array.length === b->Array.length && a->Array.everyWithIndex((handle, n) => Some(handle) === b[n]))
  | _ => a === b
  }
let isSameItem = (a: layoutItem, b: layoutItem, ~ignoreMoved=false) =>
  a === b ||
    (a.i === b.i &&
    isSameNumber(a.x, b.x) &&
    isSameNumber(a.y, b.y) &&
    isSameNumber(a.w, b.w) &&
    isSameNumber(a.h, b.h) &&
    a.minW === b.minW &&
    a.maxW === b.maxW &&
    a.minH === b.minH &&
    a.maxH === b.maxH &&
    (ignoreMoved || a.moved === b.moved) &&
    a.static === b.static &&
    a.isDraggable === b.isDraggable &&
    a.isResizable === b.isResizable &&
    isSameHandles(a.resizeHandles, b.resizeHandles) &&
    a.constraints === b.constraints &&
    a.isBounded === b.isBounded)

let pairwise = (a: layout, b: layout, isSame) =>
  a === b ||
    (a->Array.length === b->Array.length &&
      a->Array.everyWithIndex((item, n) => isSame(item, b->Array.getUnsafe(n))))
let isEqual = (a, b) => pairwise(a, b, (a, b) => isSameItem(a, b))
let isSameLayout = (a, b) => pairwise(a, b, (a, b) => isSameItem(a, b, ~ignoreMoved=true))
let isSamePositions = (a, b) =>
  pairwise(a, b, (a: layoutItem, b: layoutItem) =>
    a.i === b.i &&
    a.x === b.x &&
    a.y === b.y &&
    a.w === b.w &&
    a.h === b.h &&
    a.moved === b.moved &&
    a.static === b.static
  )
let isSameChildren = (a, b) => {
  let a = React.Children.toArray(a)
  let b = React.Children.toArray(b)
  a->Array.length === b->Array.length &&
    a->Array.everyWithIndex((child, n) =>
      child->Page.keyOf === b->Array.getUnsafe(n)->Page.keyOf
    )
}

let indexById = (layout: layout) => {
  let map = Map.make()
  layout->Array.forEach(item =>
    if !(map->Map.has(item.i)) {
      map->Map.set(item.i, item)
    }
  )
  map
}
let eachChild = (children, visit) =>
  React.Children.forEach(children, child =>
    if React.isValidElement(child) {
      child->Page.keyOf->Null.forEach(key => visit(key, child))
    }
  )

// The items of `initial` in the order of the children. A child without one is placed by its
// `data-grid`, or below the others.
let synchronize = (initial, children, ~cols, ~maxRows, compactor) => {
  let existing = indexById(initial)
  let layout: layout = []
  eachChild(children, (i, child) =>
    layout->Array.push(
      switch (existing->Map.get(i), child->Page.dataGrid) {
      | (Some(found), _) => cloneItem(found)
      | (None, Some({x, y, w, h, minW, maxW, minH, maxH})) =>
        let item = {...newItem(i, ~x, ~y, ~w, ~h), minW, maxW, minH, maxH}
        Constraints.boundLayout([item], ~cols, ~maxRows)->Array.getUnsafe(0)
      | (None, None) => newItem(i, ~x=0., ~y=bottom(layout), ~w=1., ~h=1.)
      },
    )
  )
  compactor.compact(correctBounds(layout, ~cols), cols)
}

// The current layout within new bounds, with the size limits its items were authored with.
let rebound = (state: layout, authored, children, ~cols, ~maxRows) => {
  let fromProps = indexById(authored)
  let fromChildren = Map.make()
  eachChild(children, (key, child) =>
    child->Page.dataGrid->Option.forEach(grid => fromChildren->Map.set(key, grid))
  )
  state
  ->Array.map(item =>
    switch (fromProps->Map.get(item.i), fromChildren->Map.get(item.i)) {
    | (Some({minW, maxW, minH, maxH}), _) => {...item, minW, maxW, minH, maxH}
    | (None, Some({minW, maxW, minH, maxH})) => {...item, minW, maxW, minH, maxH}
    | (None, None) => item
    }
  )
  ->Constraints.boundLayout(~cols, ~maxRows)
}
