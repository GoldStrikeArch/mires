// An element as line segments and curves, for hit tests: element/utils.ts and the collision part of
// element/shape.ts.

/** Boxes are in their unrotated position, and elements with points in their rotated one. */
type t = {lines: array<Segment.t>, curves: array<Curve.t>}

type cached = {version: int, shape: t}

let cache: WeakMap.t<Element.t, cached> = WeakMap.make()

let proportionalRadius = 0.25
let adaptiveRadius = 32.

let cornerRadius = (size, element: Element.t) =>
  switch element.roundness {
  | Proportional => size *. proportionalRadius
  | Adaptive =>
    size <= adaptiveRadius /. proportionalRadius ? size *. proportionalRadius : adaptiveRadius
  | Sharp => 0.
  }

/** Are the first and the last point close enough to close the path? */
let isLoop = points =>
  Array.length(points) >= 3 &&
    Point.distance(
      points->Array.getUnsafe(0),
      points->Array.getUnsafe(Array.length(points) - 1),
    ) <= 8.

let distanceSquared = (a, b) =>
  Math.pow(a.Point.x -. b.Point.x, ~exp=2.) +. Math.pow(a.y -. b.y, ~exp=2.)

let distanceToSegmentSquared = (p, v, w) => {
  let length = distanceSquared(v, w)
  if length == 0. {
    distanceSquared(p, v)
  } else {
    let t =
      ((p.Point.x -. v.Point.x) *. (w.Point.x -. v.x) +. (p.y -. v.y) *. (w.y -. v.y)) /. length
    let t = Math.max(0., Math.min(1., t))
    distanceSquared(p, {x: v.x +. (w.x -. v.x) *. t, y: v.y +. (w.y -. v.y) *. t})
  }
}

/** Ramer–Douglas–Peucker, from points-on-curve. */
let simplify = (points, epsilon) => {
  let kept = [points->Array.getUnsafe(0)]
  let rec go = (start, end) => {
    let first = points->Array.getUnsafe(start)
    let last = points->Array.getUnsafe(end - 1)
    let farthest = ref(1)
    let most = ref(0.)
    for i in start + 1 to end - 2 {
      let distance = distanceToSegmentSquared(points->Array.getUnsafe(i), first, last)
      if distance > most.contents {
        most := distance
        farthest := i
      }
    }
    if Math.sqrt(most.contents) > epsilon {
      go(start, farthest.contents + 1)
      go(farthest.contents, end)
    } else {
      kept->Array.push(last)
    }
  }
  go(0, Array.length(points))
  kept
}

/** The path of an element with points, rotated but still relative to its position. */
let collisionOps = (element: Element.t) => {
  let {x, y, angle, points} = element
  let center = Box.center(
    points->Array.reduce(Box.empty, (box, p) => box->Box.extend({x: x +. p.x, y: y +. p.y})),
  )
  let rotated = (p: Point.t) => {
    let q = Point.rotate({x: x +. p.x, y: y +. p.y}, center, angle)
    {Point.x: q.x -. x, y: q.y -. y}
  }
  let curve = through =>
    Rough.curve(
      through,
      Rough.options(
        ~seed=element.seed,
        ~roughness=0.,
        ~multiStroke=false,
        ~preserveVertices=true,
        ~fill=false,
      ),
    )
    ->Rough.pathOps
    ->Array.slice(~start=0, ~end=Array.length(points))
    ->Array.map(op =>
      switch op {
      | Rough.Move(p) => Rough.Move(rotated(p))
      | LineTo(p) => LineTo(rotated(p))
      | CurveTo(a, b, c) => CurveTo(rotated(a), rotated(b), rotated(c))
      }
    )
  if element.kind == Freedraw {
    curve(simplify(points, 0.75))
  } else if element.roundness == Sharp {
    points->Array.mapWithIndex((p, i) => i == 0 ? Rough.Move(rotated(p)) : LineTo(rotated(p)))
  } else {
    curve(points)
  }
}

let ofPath = (element: Element.t) => {
  let placed = (p: Point.t) => {Point.x: element.x +. p.x, y: element.y +. p.y}
  let lines = []
  let curves = []
  let _ = collisionOps(element)->Array.reduce(Point.origin, (previous, op) =>
    switch op {
    | Move(p) => p
    | LineTo(p) =>
      lines->Array.push(Segment.make(placed(previous), placed(p)))
      p
    | CurveTo(a, b, p) =>
      curves->Array.push(Curve.make(placed(previous), placed(a), placed(b), placed(p)))
      p
    }
  )
  {lines, curves}
}

/** The sides that join four corner curves, which are in order around the shape. */
let withSides = (a: Curve.t, b: Curve.t, c: Curve.t, d: Curve.t) => {
  lines: [
    Segment.make(a.end, b.start),
    Segment.make(b.end, c.start),
    Segment.make(c.end, d.start),
    Segment.make(d.end, a.start),
  ],
  curves: [a, b, c, d],
}

let ofRectangle = (element: Element.t) => {
  let radius = cornerRadius(Math.min(element.width, element.height), element)
  let radius = radius == 0. ? 0.01 : radius
  let {x: left, y: top} = element
  let right = left +. element.width
  let bottom = top +. element.height
  // From one end of a corner two thirds of the way to its vertex.
  let corner = (start: Point.t, vertex: Point.t, end: Point.t) => {
    let towards = (p: Point.t) => {
      Point.x: p.x +. 2. /. 3. *. (vertex.x -. p.x),
      y: p.y +. 2. /. 3. *. (vertex.y -. p.y),
    }
    Curve.make(start, towards(start), towards(end), end)
  }
  withSides(
    corner({x: left, y: top +. radius}, {x: left, y: top}, {x: left +. radius, y: top}),
    corner({x: right -. radius, y: top}, {x: right, y: top}, {x: right, y: top +. radius}),
    corner({x: right, y: bottom -. radius}, {x: right, y: bottom}, {x: right -. radius, y: bottom}),
    corner({x: left +. radius, y: bottom}, {x: left, y: bottom}, {x: left, y: bottom -. radius}),
  )
}

let ofDiamond = (element: Element.t) => {
  let {x, y, width, height, roundness} = element
  // One more, because roughjs could not draw a 0.
  let topX = Math.floor(width /. 2.) +. 1.
  let rightY = Math.floor(height /. 2.) +. 1.
  let vertical = roundness == Sharp ? topX *. 0.01 : cornerRadius(Math.abs(topX), element)
  let horizontal = roundness == Sharp ? rightY *. 0.01 : cornerRadius(Math.abs(rightY), element)
  let top = {Point.x: x +. topX, y: y +. 0.}
  let right = {Point.x: x +. width, y: y +. rightY}
  let bottom = {Point.x: x +. topX, y: y +. height}
  let left = {Point.x: x +. 0., y: y +. rightY}
  let corner = (vertex: Point.t, (fromX, fromY), (toX, toY)) =>
    Curve.make(
      {x: vertex.x +. fromX, y: vertex.y +. fromY},
      vertex,
      vertex,
      {x: vertex.x +. toX, y: vertex.y +. toY},
    )
  withSides(
    corner(right, (-.vertical, -.horizontal), (-.vertical, horizontal)),
    corner(bottom, (vertical, -.horizontal), (-.vertical, -.horizontal)),
    corner(left, (vertical, horizontal), (vertical, -.horizontal)),
    corner(top, (-.vertical, horizontal), (vertical, horizontal)),
  )
}

/** Computes a shape once for each version of an element. */
let cachedShape = (element: Element.t, compute) =>
  switch cache->WeakMap.get(element) {
  | Some({version, shape}) if version == element.version => shape
  | _ =>
    let shape = compute(element)
    cache->WeakMap.set(element, {version: element.version, shape})->WeakMap.ignore
    shape
  }

let path = element => cachedShape(element, ofPath)
let rectangle = element => cachedShape(element, ofRectangle)
let diamond = element => cachedShape(element, ofDiamond)
