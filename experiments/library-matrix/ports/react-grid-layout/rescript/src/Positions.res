// core/calculate and core/position: between grid units and pixels.
open Model

let clamp = (value, lower, upper) => Math.max(Math.min(value, upper), lower)

let columnWidth = ({containerWidth, margin: (marginX, _), containerPadding: (paddingX, _), cols}) =>
  (containerWidth -. marginX *. (cols -. 1.) -. paddingX *. 2.) /. cols

let unitsToPixels = (units, unitSize, margin) =>
  Float.isFinite(units)
    ? Math.round(unitSize *. units +. Math.max(0., units -. 1.) *. margin)
    : units

// Where an item is while nothing moves it. A gap between neighbours is always one margin wide,
// whatever the rounding.
let restingRect = (geometry, x, y, w, h) => {
  let {margin: (marginX, marginY), containerPadding: (paddingX, paddingY), rowHeight} = geometry
  let colWidth = columnWidth(geometry)
  let span = (units, start, length, unitSize, margin, padding) => {
    let size = unitsToPixels(length, unitSize, margin)
    if Float.isFinite(length) {
      let next = Math.round((unitSize +. margin) *. (units +. length) +. padding)
      let gap = next -. start -. size
      gap !== margin ? size +. (gap -. margin) : size
    } else {
      size
    }
  }
  let top = Math.round((rowHeight +. marginY) *. y +. paddingY)
  let left = Math.round((colWidth +. marginX) *. x +. paddingX)
  let width = span(x, left, w, colWidth, marginX, paddingX)
  let height = span(y, top, h, rowHeight, marginY, paddingY)
  let left =
    geometry.direction === Rtl ? Math.round(geometry.containerWidth) -. left -. width : left
  {top, left, width, height}
}

let itemRect = (geometry, x, y, w, h, ~drag: option<point>, ~resize: option<rect>) =>
  switch (drag, resize) {
  | (None, None) => restingRect(geometry, x, y, w, h)
  | _ =>
    let {margin: (marginX, marginY), rowHeight} = geometry
    let colWidth = columnWidth(geometry)
    let (width, height) = switch resize {
    | Some({width, height}) => (Math.round(width), Math.round(height))
    | None => (unitsToPixels(w, colWidth, marginX), unitsToPixels(h, rowHeight, marginY))
    }
    let (left, top) = switch (drag, resize) {
    | (Some({left, top}), _) | (None, Some({left, top})) => (left, top)
    | (None, None) => (0., 0.)
    }
    {top: Math.round(top), left: Math.round(left), width, height}
  }

let cellAt = (geometry, ~top, ~left, ~w) => {
  let {margin: (marginX, marginY), containerPadding: (paddingX, paddingY), rowHeight} = geometry
  let colWidth = columnWidth(geometry)
  let logicalLeft = switch geometry.direction {
  | Rtl => geometry.containerWidth -. left -. unitsToPixels(w, colWidth, marginX)
  | Ltr => left
  }
  {
    x: Math.round((logicalLeft -. paddingX) /. (colWidth +. marginX)),
    y: Math.round((top -. paddingY) /. (rowHeight +. marginY)),
  }
}

let sizeOf = (geometry, ~width, ~height) => {
  let {margin: (marginX, marginY), rowHeight} = geometry
  let colWidth = columnWidth(geometry)
  {
    w: Math.max(1., Math.round((width +. marginX) /. (colWidth +. marginX))),
    h: Math.max(1., Math.round((height +. marginY) /. (rowHeight +. marginY))),
  }
}

let resizeInDirection = (handle, current: rect, size: extent, containerWidth) => {
  let {left, top} = current
  let {width, height} = size
  let (left, width) = if isEast(handle) {
    (Math.max(0., left), current.left +. width > containerWidth ? current.width : width)
  } else if isWest(handle) {
    let right = current.left +. current.width
    let left = right -. width
    left < 0. ? (0., right) : (left, width)
  } else {
    (left, width)
  }
  let top = isWest(handle) ? Math.max(0., top) : top
  let top = isNorth(handle) ? current.top -. (height -. current.height) : top
  let (top, height) = if isNorth(handle) || isSouth(handle) {
    (Math.max(0., top), top < 0. ? current.height : height)
  } else {
    (top, height)
  }
  {left, top, width, height}
}

// Inline styles by property name.
type style = dict<string>
type strategyType = Transform | Absolute
type strategy = {
  strategyType: strategyType,
  scale: float,
  calcStyle: rect => style,
  calcDragPosition: option<
    (~clientX: float, ~clientY: float, ~offsetX: float, ~offsetY: float) => point,
  >,
}

let pixels = value => `${Float.toString(value)}px`
let transformStyle = ({left, top, width, height}: rect) => {
  let translate = `translate(${pixels(left)},${pixels(top)})`
  dict{
    "transform": translate,
    "WebkitTransform": translate,
    "MozTransform": translate,
    "msTransform": translate,
    "OTransform": translate,
    "width": pixels(width),
    "height": pixels(height),
    "position": "absolute",
  }
}
let topLeftStyle = ({left, top, width, height}: rect) =>
  dict{
    "top": pixels(top),
    "left": pixels(left),
    "width": pixels(width),
    "height": pixels(height),
    "position": "absolute",
  }

let transformStrategy = {
  strategyType: Transform,
  scale: 1.,
  calcStyle: transformStyle,
  calcDragPosition: None,
}
let absoluteStrategy = {...transformStrategy, strategyType: Absolute, calcStyle: topLeftStyle}
let scaledStrategy = scale => {
  ...transformStrategy,
  scale,
  calcDragPosition: Some(
    (~clientX, ~clientY, ~offsetX, ~offsetY) => {
      left: (clientX -. offsetX) /. scale,
      top: (clientY -. offsetY) /. scale,
    },
  ),
}
