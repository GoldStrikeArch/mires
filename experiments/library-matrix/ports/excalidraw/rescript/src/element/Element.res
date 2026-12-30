// Elements, and the two ways to change one: in place, and as a new version.

type kind =
  | @as("rectangle") Rectangle
  | @as("diamond") Diamond
  | @as("ellipse") Ellipse
  | @as("line") Line
  | @as("arrow") Arrow
  | @as("freedraw") Freedraw
  | @as("selection") Selection

type strokeStyle = | @as("solid") Solid | @as("dashed") Dashed | @as("dotted") Dotted

/** The values are the package's roundness types; `Sharp` is its null. */
type roundness = | @as(0) Sharp | @as(2) Proportional | @as(3) Adaptive

/** Some properties of an element: a change to it, or one side of a delta. */
type update = {
  x?: float,
  y?: float,
  width?: float,
  height?: float,
  angle?: float,
  points?: array<Point.t>,
  backgroundColor?: string,
  strokeWidth?: int,
  roundness?: roundness,
  groupIds?: array<string>,
  index?: string,
  isDeleted?: bool,
  version?: int,
  versionNonce?: int,
}

type t = {
  id: string,
  kind: kind,
  mutable x: float,
  mutable y: float,
  mutable width: float,
  mutable height: float,
  mutable angle: float,
  strokeColor: string,
  backgroundColor: string,
  fillStyle: string,
  strokeWidth: int,
  strokeStyle: strokeStyle,
  roughness: int,
  opacity: int,
  roundness: roundness,
  groupIds: array<string>,
  mutable index: option<string>,
  seed: int,
  mutable version: int,
  mutable versionNonce: int,
  isDeleted: bool,
  /** Relative to the position; empty for boxes. */
  mutable points: array<Point.t>,
}

let make = (
  ~id,
  ~kind,
  ~x,
  ~y,
  ~width,
  ~height,
  ~angle=0.,
  ~backgroundColor="transparent",
  ~strokeWidth=2,
  ~strokeStyle=Solid,
  ~roughness=1,
  ~roundness=Sharp,
  ~points=[],
) => {
  id,
  kind,
  x,
  y,
  width,
  height,
  angle,
  strokeColor: "#1e1e1e",
  backgroundColor,
  fillStyle: "solid",
  strokeWidth,
  strokeStyle,
  roughness,
  opacity: 100,
  roundness,
  groupIds: [],
  index: None,
  seed: Seeded.integer(),
  version: 1,
  versionNonce: 0,
  isDeleted: false,
  points,
}

let isLinear = element => element.kind == Line || element.kind == Arrow
let hasPoints = element => isLinear(element) || element.kind == Freedraw

let sizeOfPoints = points => {
  let xs = points->Array.map(({Point.x: x}) => x)
  let ys = points->Array.map(({Point.y: y}) => y)
  (Math.maxMany(xs) -. Math.minMany(xs), Math.maxMany(ys) -. Math.minMany(ys))
}

// Like the package, never looks at the first point.
let samePoints = (a, b) => {
  let rec same = i =>
    i <= 0 || {
        let p = a->Array.getUnsafe(i)
        let q = b->Array.getUnsafe(i)
        p.Point.x == q.Point.x && p.y == q.y && same(i - 1)
      }
  Array.length(a) == Array.length(b) && same(Array.length(a) - 1)
}

/** `mutateElement`: changes the element itself, and its version if anything is different. Only
    gestures and the order use it, and they change nothing else than these properties. */
let mutate = (element: t, update: update) => {
  let update = switch update.points {
  | Some(points) =>
    let (width, height) = sizeOfPoints(points)
    {
      ...update,
      width: update.width->Option.getOr(width),
      height: update.height->Option.getOr(height),
    }
  | None => update
  }
  let changed = ref(false)
  let set = (value, current, assign) =>
    switch value {
    | Some(value) if value !== current =>
      assign(value)
      changed := true
    | _ => ()
    }
  set(update.x, element.x, x => element.x = x)
  set(update.y, element.y, y => element.y = y)
  set(update.width, element.width, width => element.width = width)
  set(update.height, element.height, height => element.height = height)
  set(update.angle, element.angle, angle => element.angle = angle)
  switch update.points {
  | Some(points) if !samePoints(element.points, points) =>
    element.points = points
    changed := true
  | _ => ()
  }
  switch update.index {
  | Some(_) as index if index !== element.index =>
    element.index = index
    changed := true
  | _ => ()
  }
  if changed.contents {
    element.version = element.version + 1
    element.versionNonce = Seeded.integer()
  }
}

// Arrays and a roundness count as a change even when they are equal, as objects do in the package.
let isChange = (element: t, update: update) => {
  let differs = (value, current) =>
    switch value {
    | Some(value) => value !== current
    | None => false
    }
  differs(update.x, element.x) ||
  differs(update.y, element.y) ||
  differs(update.width, element.width) ||
  differs(update.height, element.height) ||
  differs(update.angle, element.angle) ||
  Option.isSome(update.points) ||
  differs(update.backgroundColor, element.backgroundColor) ||
  differs(update.strokeWidth, element.strokeWidth) ||
  switch update.roundness {
  | Some(roundness) => roundness != Sharp || element.roundness != Sharp
  | None => false
  } ||
  Option.isSome(update.groupIds) ||
  (Option.isSome(update.index) && update.index !== element.index) ||
  differs(update.isDeleted, element.isDeleted) ||
  differs(update.version, element.version) ||
  differs(update.versionNonce, element.versionNonce)
}

/** `newElementWith`: a new version of the element, or the element itself without a change. */
let with = (element: t, update: update) =>
  if !isChange(element, update) {
    element
  } else {
    {
      ...element,
      x: update.x->Option.getOr(element.x),
      y: update.y->Option.getOr(element.y),
      width: update.width->Option.getOr(element.width),
      height: update.height->Option.getOr(element.height),
      angle: update.angle->Option.getOr(element.angle),
      points: update.points->Option.getOr(element.points),
      backgroundColor: update.backgroundColor->Option.getOr(element.backgroundColor),
      strokeWidth: update.strokeWidth->Option.getOr(element.strokeWidth),
      roundness: update.roundness->Option.getOr(element.roundness),
      groupIds: update.groupIds->Option.getOr(element.groupIds),
      index: update.index->Option.orElse(element.index),
      isDeleted: update.isDeleted->Option.getOr(element.isDeleted),
      version: update.version->Option.getOr(element.version + 1),
      versionNonce: switch update.versionNonce {
      | Some(nonce) => nonce
      | None => Seeded.integer()
      },
    }
  }

let deepCopy = element => {
  ...element,
  groupIds: element.groupIds->Array.copy,
  points: element.points->Array.map(({x, y}) => {Point.x, y}),
}

let toMap = elements => {
  let map = Map.make()
  elements->Array.forEach(element => map->Map.set(element.id, element))
  map
}

let isTransparent = color =>
  (String.length(color) == 5 && String.charAt(color, 4) == "0") ||
  (String.length(color) == 9 && color->String.slice(~start=7) == "00") ||
  color == "transparent"
