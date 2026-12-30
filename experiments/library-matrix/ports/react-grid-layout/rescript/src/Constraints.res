// core/constraints and core/validation.
open Model
open Positions

let clampPosition = (item: layoutItem, x, y, cols, rows) => {
  x: clamp(x, 0., Math.max(0., cols -. item.w)),
  y: clamp(y, 0., Math.max(0., rows -. item.h)),
}
let clampSize = (item: layoutItem, w, h, handle, cols, rows) => {
  let maxW = isWest(handle) ? item.x +. item.w : cols -. item.x
  let maxH = isNorth(handle) ? item.y +. item.h : rows -. item.y
  {w: clamp(w, 1., Math.max(1., maxW)), h: clamp(h, 1., Math.max(1., maxH))}
}

let gridBounds = {
  name: "gridBounds",
  constrainPosition: (item, x, y, {cols, maxRows}) => clampPosition(item, x, y, cols, maxRows),
  constrainSize: (item, w, h, handle, {cols, maxRows}) =>
    clampSize(item, w, h, handle, cols, maxRows),
}
let minMaxSize = {
  name: "minMaxSize",
  constrainSize: (item, w, h, _, _) => {
    w: clamp(w, item.minW->Option.getOr(1.), item.maxW->Option.getOr(infinity)),
    h: clamp(h, item.minH->Option.getOr(1.), item.maxH->Option.getOr(infinity)),
  },
}
let visibleRows = ({maxRows, containerHeight, rowHeight, margin: (_, marginY)}) => {
  let height = containerHeight()
  height > 0. ? Math.floor((height +. marginY) /. (rowHeight +. marginY)) : maxRows
}
let containerBounds = {
  name: "containerBounds",
  constrainPosition: (item, x, y, context) =>
    clampPosition(item, x, y, context.cols, visibleRows(context)),
  constrainSize: (item, w, h, handle, context) =>
    clampSize(item, w, h, handle, context.cols, visibleRows(context)),
}
let aspectRatio = ratio => {
  name: `aspectRatio(${Float.toString(ratio)})`,
  constrainSize: (_, w, _, _, {cols, containerWidth, rowHeight, margin, maxRows}) => {
    let (marginX, marginY) = margin
    let colWidth = columnWidth({
      cols,
      containerWidth,
      rowHeight,
      margin,
      containerPadding: (0., 0.),
      maxRows,
      direction: Ltr,
    })
    let pixelHeight = (colWidth *. w +. marginX *. Math.max(0., w -. 1.)) /. ratio
    {w, h: Math.max(1., Math.round((pixelHeight +. marginY) /. (rowHeight +. marginY)))}
  },
}

exception InvalidStep(string)
let snapToGrid = (stepX, stepY) => {
  let label = `${Float.toString(stepX)}, stepY=${Float.toString(stepY)}`
  if stepX <= 0. || stepY <= 0. {
    throw(InvalidStep(`snapToGrid: step values must be positive (got stepX=${label})`))
  }
  {
    name: `snapToGrid(${Float.toString(stepX)}, ${Float.toString(stepY)})`,
    constrainPosition: (_, x, y, _) => {
      x: Math.round(x /. stepX) *. stepX,
      y: Math.round(y /. stepY) *. stepY,
    },
  }
}
let default = [gridBounds, minMaxSize]

let applyPosition = (constraints, item, cell, context) => {
  let applyAll = (cell, list) => list->Array.reduce(cell, ({x, y} as cell: cell, constraint_) =>
      switch constraint_.constrainPosition {
      | Some(constrain) => constrain(item, x, y, context)
      | None => cell
      }
    )
  cell->applyAll(constraints)->applyAll(item.constraints->Option.getOr([]))
}
let applySize = (constraints, item, size, handle, context) => {
  let applyAll = (size, list) => list->Array.reduce(size, ({w, h} as size: size, constraint_) =>
      switch constraint_.constrainSize {
      | Some(constrain) => constrain(item, w, h, handle, context)
      | None => size
      }
    )
  size->applyAll(constraints)->applyAll(item.constraints->Option.getOr([]))
}

let maxGridRows = 10000.
let bounded = (value, lower, upper) =>
  if value === infinity {
    upper
  } else if !Float.isFinite(value) {
    lower
  } else {
    Math.max(lower, Math.min(value, upper))
  }
let length = (value, upper) =>
  if value === infinity {
    upper
  } else if !Float.isFinite(value) || value <= 0. {
    1.
  } else {
    Math.min(value, upper)
  }
let minimum = (value, upper) =>
  if value === infinity {
    upper
  } else {
    Float.isFinite(value) ? Math.min(value, upper) : 1.
  }
let maximum = (value, min) => {
  let lower = min->Option.getOr(0.)
  let raised = Float.isNaN(value) || value < lower ? lower : value
  raised > 0. ? raised : Math.max(1., min->Option.getOr(1.))
}

// The layout within the bounds of the grid, or the layout itself when it is already.
let boundLayout = (layout: layout, ~cols, ~maxRows) => {
  let widthLimit = Float.isFinite(cols) ? Math.max(1., cols) : 1.
  let rowLimit = Float.isFinite(maxRows)
    ? Math.max(1., Math.min(maxGridRows, maxRows))
    : maxGridRows
  let output = ref(None)
  layout->Array.forEachWithIndex((item, index) => {
    let w = length(item.w, widthLimit)
    let h = length(item.h, rowLimit)
    let x = bounded(item.x, 0., widthLimit -. w)
    let y = item.y === infinity ? infinity : bounded(item.y, 0., rowLimit)
    let minW = item.minW->Option.map(value => minimum(value, widthLimit))
    let maxW = item.maxW->Option.map(value => maximum(value, minW))
    let minH = item.minH->Option.map(value => minimum(value, rowLimit))
    let maxH = item.maxH->Option.map(value => maximum(value, minH))
    let isWithin =
      x === item.x &&
      y === item.y &&
      w === item.w &&
      h === item.h &&
      minW === item.minW &&
      maxW === item.maxW &&
      minH === item.minH &&
      maxH === item.maxH
    if !isWithin {
      let copy = output.contents->Option.getOr(layout->Array.copy)
      output := Some(copy)
      copy->Array.setUnsafe(index, {...item, x, y, w, h, minW, maxW, minH, maxH})
    }
  })
  output.contents->Option.getOr(layout)
}
