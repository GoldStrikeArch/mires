// Points and vectors of @excalidraw/math.

type t = {x: float, y: float}

let precision = 10e-5
let origin = {x: 0., y: 0.}

let add = (a, b) => {x: a.x +. b.x, y: a.y +. b.y}
let subtract = (a, b) => {x: a.x -. b.x, y: a.y -. b.y}
let scale = (v, factor) => {x: v.x *. factor, y: v.y *. factor}
let dot = (a, b) => a.x *. b.x +. a.y *. b.y
let magnitudeSquared = v => v.x *. v.x +. v.y *. v.y
let center = (a, b) => {x: (a.x +. b.x) /. 2., y: (a.y +. b.y) /. 2.}

let normalize = v => {
  let magnitude = Math.sqrt(magnitudeSquared(v))
  magnitude == 0. ? origin : {x: v.x /. magnitude, y: v.y /. magnitude}
}

let rotate = ({x, y}, {x: cx, y: cy}, angle) => {
  x: (x -. cx) *. Math.cos(angle) -. (y -. cy) *. Math.sin(angle) +. cx,
  y: (x -. cx) *. Math.sin(angle) +. (y -. cy) *. Math.cos(angle) +. cy,
}

let distance = (a, b) => Math.hypot(b.x -. a.x, b.y -. a.y)
let equal = (a, b) => Math.abs(a.x -. b.x) < precision && Math.abs(a.y -. b.y) < precision

/** Is `point` in the box with these two corners, in any order? */
let isWithin = (point, corner, opposite) =>
  point.x <= Math.max(corner.x, opposite.x) &&
  point.x >= Math.min(corner.x, opposite.x) &&
  point.y <= Math.max(corner.y, opposite.y) &&
  point.y >= Math.min(corner.y, opposite.y)

let fullTurn = 2. *. Math.Constants.pi

let normalizeAngle = angle =>
  angle < 0. ? angle->Float.mod(fullTurn) +. fullTurn : angle->Float.mod(fullTurn)
