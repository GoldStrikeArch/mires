// Axis-aligned boxes.

type t = {minX: float, minY: float, maxX: float, maxY: float}

let empty = {minX: infinity, minY: infinity, maxX: neg_infinity, maxY: neg_infinity}

let extend = (box, {Point.x: x, y}) => {
  minX: Math.min(box.minX, x),
  minY: Math.min(box.minY, y),
  maxX: Math.max(box.maxX, x),
  maxY: Math.max(box.maxY, y),
}

let union = (a, b) => {
  minX: Math.min(a.minX, b.minX),
  minY: Math.min(a.minY, b.minY),
  maxX: Math.max(a.maxX, b.maxX),
  maxY: Math.max(a.maxY, b.maxY),
}

let ofPoints = points => points->Array.reduce(empty, extend)

let translate = (box, x, y) => {
  minX: box.minX +. x,
  minY: box.minY +. y,
  maxX: box.maxX +. x,
  maxY: box.maxY +. y,
}

let center = box => {
  Point.x: box.minX +. (box.maxX -. box.minX) /. 2.,
  y: box.minY +. (box.maxY -. box.minY) /. 2.,
}

let topLeft = box => {Point.x: box.minX, y: box.minY}
let bottomRight = box => {Point.x: box.maxX, y: box.maxY}
let contains = (box, point) => point->Point.isWithin(topLeft(box), bottomRight(box))

let intersect = (a, b) =>
  a.minX < b.maxX && a.maxX > b.minX && a.minY < b.maxY && a.maxY > b.minY
