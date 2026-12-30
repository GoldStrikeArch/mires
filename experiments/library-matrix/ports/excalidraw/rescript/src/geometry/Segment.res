// Line segments of @excalidraw/math.

type t = {start: Point.t, end: Point.t}

let make = (start, end) => {start, end}

let bounds = ({start, end}) => {
  Box.minX: Math.min(start.x, end.x),
  minY: Math.min(start.y, end.y),
  maxX: Math.max(start.x, end.x),
  maxY: Math.max(start.y, end.y),
}

let distance = ({start, end}, {Point.x: x, y}) => {
  let dx = end.x -. start.x
  let dy = end.y -. start.y
  let dot = (x -. start.x) *. dx +. (y -. start.y) *. dy
  let lengthSquared = dx *. dx +. dy *. dy
  let along = lengthSquared != 0. ? dot /. lengthSquared : -1.
  let nearest = if along < 0. {
    start
  } else if along > 1. {
    end
  } else {
    {Point.x: start.x +. along *. dx, y: start.y +. along *. dy}
  }
  Math.sqrt(Point.magnitudeSquared({x: x -. nearest.x, y: y -. nearest.y}))
}

/** Where the infinite lines through two segments meet. */
let lineIntersection = (a, b) => {
  let a1 = a.end.y -. a.start.y
  let b1 = a.start.x -. a.end.x
  let a2 = b.end.y -. b.start.y
  let b2 = b.start.x -. b.end.x
  let d = a1 *. b2 -. a2 *. b1
  if d == 0. {
    None
  } else {
    let c1 = a1 *. a.start.x +. b1 *. a.start.y
    let c2 = a2 *. b.start.x +. b2 *. b.start.y
    Some({Point.x: (c1 *. b2 -. c2 *. b1) /. d, y: (a1 *. c2 -. a2 *. c1) /. d})
  }
}

let isOn = (segment, point) => distance(segment, point) < Point.precision

let intersection = (a, b) =>
  switch lineIntersection(a, b) {
  | Some(point) as found if isOn(b, point) && isOn(a, point) => found
  | _ => None
  }
