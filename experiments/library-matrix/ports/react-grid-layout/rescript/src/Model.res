// The types of react-grid-layout. Grid units are floats: `y` may be infinite and authored geometry
// may be fractional.
type handle =
  | @as("n") N
  | @as("s") S
  | @as("e") E
  | @as("w") W
  | @as("ne") NE
  | @as("nw") NW
  | @as("se") SE
  | @as("sw") SW

let isNorth = handle =>
  switch handle {
  | N | NE | NW => true
  | _ => false
  }
let isSouth = handle =>
  switch handle {
  | S | SE | SW => true
  | _ => false
  }
let isEast = handle =>
  switch handle {
  | E | NE | SE => true
  | _ => false
  }
let isWest = handle =>
  switch handle {
  | W | NW | SW => true
  | _ => false
  }
let mirror = handle =>
  switch handle {
  | N => N
  | S => S
  | E => W
  | W => E
  | NE => NW
  | NW => NE
  | SE => SW
  | SW => SE
  }

type cell = {x: float, y: float}
type size = {w: float, h: float}

// Shared and mutable, as in the original: compaction moves the items of its input.
type rec layoutItem = {
  i: string,
  mutable x: float,
  mutable y: float,
  mutable w: float,
  mutable h: float,
  minW: option<float>,
  maxW: option<float>,
  minH: option<float>,
  maxH: option<float>,
  mutable moved: bool,
  static: bool,
  isDraggable: option<bool>,
  isResizable: option<bool>,
  resizeHandles: option<array<handle>>,
  constraints: option<array<constraint_>>,
  isBounded: option<bool>,
}
and layout = array<layoutItem>
and constraint_ = {
  name: string,
  constrainPosition?: (layoutItem, float, float, constraintContext) => cell,
  constrainSize?: (layoutItem, float, float, handle, constraintContext) => size,
}
and constraintContext = {
  cols: float,
  maxRows: float,
  containerWidth: float,
  containerHeight: unit => float,
  rowHeight: float,
  margin: (float, float),
}

let newItem = (i, ~x, ~y, ~w, ~h) => {
  i,
  x,
  y,
  w,
  h,
  minW: None,
  maxW: None,
  minH: None,
  maxH: None,
  moved: false,
  static: false,
  isDraggable: None,
  isResizable: None,
  resizeHandles: None,
  constraints: None,
  isBounded: None,
}

// The `data-grid` prop of a child.
type dataGrid = {
  x: float,
  y: float,
  w: float,
  h: float,
  minW: option<float>,
  maxW: option<float>,
  minH: option<float>,
  maxH: option<float>,
}

type compactType = Vertical | Horizontal | Free
type compactor = {
  compactType: compactType,
  allowOverlap: bool,
  preventCollision: bool,
  compact: (layout, float) => layout,
}

type direction = | @as("ltr") Ltr | @as("rtl") Rtl
type geometry = {
  cols: float,
  margin: (float, float),
  maxRows: float,
  rowHeight: float,
  containerWidth: float,
  containerPadding: (float, float),
  direction: direction,
}

// Pixels.
type point = {left: float, top: float}
type rect = {left: float, top: float, width: float, height: float}
type extent = {width: float, height: float}

type placeholder = {i: string, x: float, y: float, w: float, h: float}
