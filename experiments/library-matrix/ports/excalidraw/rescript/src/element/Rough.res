// The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons
// and curves with their solid fill.

type op = Move(Point.t) | LineTo(Point.t) | CurveTo(Point.t, Point.t, Point.t)
type opSet = Path(array<op>) | FillPath(array<op>)

type options = {
  seed: int,
  random: Seeded.t,
  roughness: float,
  multiStroke: bool,
  preserveVertices: bool,
  fill: bool,
}

let maxRandomnessOffset = 2.
let bowing = 1.
let curveTightness = 0.
let fillShapeRoughnessGain = 0.8

let options = (~seed, ~roughness, ~multiStroke, ~preserveVertices, ~fill) => {
  seed,
  random: Seeded.make(seed),
  roughness,
  multiStroke,
  preserveVertices,
  fill,
}

let offset = (o, x, ~gain=1.) =>
  o.roughness *. gain *. (Seeded.next(o.random) *. (x -. -.x) +. -.x)

let line = (o, {Point.x: x1, y: y1}, {Point.x: x2, y: y2}, ~overlay) => {
  let lengthSquared = Math.pow(x1 -. x2, ~exp=2.) +. Math.pow(y1 -. y2, ~exp=2.)
  let length = Math.sqrt(lengthSquared)
  let gain = if length < 200. {
    1.
  } else if length > 500. {
    0.4
  } else {
    -0.0016668 *. length +. 1.233334
  }
  let full =
    maxRandomnessOffset *. maxRandomnessOffset *. 100. > lengthSquared
      ? length /. 10.
      : maxRandomnessOffset
  let reach = overlay ? full /. 2. : full
  let jitter = () => offset(o, reach, ~gain)
  let vertexJitter = () => o.preserveVertices ? 0. : jitter()
  let diverge = 0.2 +. Seeded.next(o.random) *. 0.2
  let bendX = offset(o, bowing *. maxRandomnessOffset *. (y2 -. y1) /. 200., ~gain)
  let bendY = offset(o, bowing *. maxRandomnessOffset *. (x1 -. x2) /. 200., ~gain)
  // Records evaluate their fields in order, so the generator is read as in roughjs.
  let start = {Point.x: x1 +. vertexJitter(), y: y1 +. vertexJitter()}
  let control1 = {
    Point.x: bendX +. x1 +. (x2 -. x1) *. diverge +. jitter(),
    y: bendY +. y1 +. (y2 -. y1) *. diverge +. jitter(),
  }
  let control2 = {
    Point.x: bendX +. x1 +. 2. *. (x2 -. x1) *. diverge +. jitter(),
    y: bendY +. y1 +. 2. *. (y2 -. y1) *. diverge +. jitter(),
  }
  let end = {Point.x: x2 +. vertexJitter(), y: y2 +. vertexJitter()}
  [Move(start), CurveTo(control1, control2, end)]
}

let doubleLine = (o, a, b) => {
  let first = line(o, a, b, ~overlay=false)
  o.multiStroke ? [...first, ...line(o, a, b, ~overlay=true)] : first
}

let linearOps = (points, ~close, o) => {
  let ops = []
  let count = Array.length(points)
  for i in 0 to count - 2 {
    ops->Array.pushMany(doubleLine(o, points->Array.getUnsafe(i), points->Array.getUnsafe(i + 1)))
  }
  if close && count > 2 {
    ops->Array.pushMany(doubleLine(o, points->Array.getUnsafe(count - 1), points->Array.getUnsafe(0)))
  }
  ops
}

/** A curve through all but the first and the last point. */
let splineOps = points => {
  let at = i => points->Array.getUnsafe(i)
  let s = 1. -. curveTightness
  let ops = [Move(at(1))]
  for i in 1 to Array.length(points) - 3 {
    let {Point.x: x, y} = at(i)
    let previous = at(i - 1)
    let next = at(i + 1)
    let afterNext = at(i + 2)
    ops->Array.push(
      CurveTo(
        {
          x: x +. (s *. next.x -. s *. previous.x) /. 6.,
          y: y +. (s *. next.y -. s *. previous.y) /. 6.,
        },
        {
          x: next.x +. (s *. x -. s *. afterNext.x) /. 6.,
          y: next.y +. (s *. y -. s *. afterNext.y) /. 6.,
        },
        next,
      ),
    )
  }
  ops
}

let curveWithOffset = (points, reach, o) => {
  let jittered = ({Point.x: x, y}) => {Point.x: x +. offset(o, reach), y: y +. offset(o, reach)}
  let last = Array.length(points) - 1
  let spline = [jittered(points->Array.getUnsafe(0)), jittered(points->Array.getUnsafe(0))]
  for i in 1 to last {
    spline->Array.push(jittered(points->Array.getUnsafe(i)))
    if i == last {
      spline->Array.push(jittered(points->Array.getUnsafe(i)))
    }
  }
  splineOps(spline)
}

let curveOps = (points, o) => {
  let first = curveWithOffset(points, 1. *. (1. +. o.roughness *. 0.2), o)
  if o.multiStroke {
    let seed = o.seed + 1
    let second = {...o, seed, random: Seeded.make(seed)}
    [...first, ...curveWithOffset(points, 1.5 *. (1. +. o.roughness *. 0.22), second)]
  } else {
    first
  }
}

let solidFill = (points, o) => {
  let corner = ({Point.x: x, y}) => {
    Point.x: x +. offset(o, maxRandomnessOffset),
    y: y +. offset(o, maxRandomnessOffset),
  }
  points->Array.mapWithIndex((point, i) => i == 0 ? Move(corner(point)) : LineTo(corner(point)))
}

let mergeShape = ops =>
  ops->Array.filterWithIndex((op, i) =>
    switch op {
    | Move(_) => i == 0
    | _ => true
    }
  )

let linearPath = (points, o) => [Path(linearOps(points, ~close=false, o))]

let polygon = (points, o) => {
  let outline = linearOps(points, ~close=true, o)
  o.fill ? [FillPath(solidFill(points, o)), Path(outline)] : [Path(outline)]
}

let curve = (points, o) => {
  let outline = curveOps(points, o)
  if o.fill && Array.length(points) >= 3 {
    let roughness = o.roughness != 0. ? o.roughness +. fillShapeRoughnessGain : 0.
    [FillPath(mergeShape(curveOps(points, {...o, multiStroke: false, roughness}))), Path(outline)]
  } else {
    [Path(outline)]
  }
}

/** The outline of a drawing. */
let pathOps = sets =>
  sets
  ->Array.findMap(set =>
    switch set {
    | Path(ops) => Some(ops)
    | FillPath(_) => None
    }
  )
  ->Option.getOr([])
