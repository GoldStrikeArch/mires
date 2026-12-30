// Cubic Bézier curves of @excalidraw/math, and their bounds from element/bounds.ts.

type t = {start: Point.t, control1: Point.t, control2: Point.t, end: Point.t}

let make = (start, control1, control2, end) => {start, control1, control2, end}

let blend = (t, a, b, c, d) =>
  Math.pow(1. -. t, ~exp=3.) *. a +.
  3. *. Math.pow(1. -. t, ~exp=2.) *. t *. b +.
  3. *. (1. -. t) *. Math.pow(t, ~exp=2.) *. c +.
  Math.pow(t, ~exp=3.) *. d

let at = ({start, control1, control2, end}, t) => {
  Point.x: blend(t, start.x, control1.x, control2.x, end.x),
  y: blend(t, start.y, control1.y, control2.y, end.y),
}

let gradient = (f, t, s) => {
  let delta = 1e-6
  (
    (f(t +. delta, s) -. f(t -. delta, s)) /. (2. *. delta),
    (f(t, s +. delta) -. f(t, s -. delta)) /. (2. *. delta),
  )
}

/** Newton's method for a zero of `f` near `(t, s)`. */
let solve = (f, t, s) => {
  let rec go = (t, s, iteration) =>
    if iteration >= 10 {
      None
    } else {
      let {Point.x: x, y} = f(t, s)
      let (xt, xs) = gradient((t, s) => f(t, s).Point.x, t, s)
      let (yt, ys) = gradient((t, s) => f(t, s).Point.y, t, s)
      let det = xt *. ys -. xs *. yt
      if det == 0. {
        None
      } else {
        let t = t +. (ys /. det *. -.x +. -.xs /. det *. -.y)
        let s = s +. (-.yt /. det *. -.x +. xt /. det *. -.y)
        let {Point.x: x, y} = f(t, s)
        Math.max(Math.abs(x), Math.abs(y)) >= 1e-3 ? go(t, s, iteration + 1) : Some((t, s))
      }
    }
  go(t, s, 0)
}

/** The first point that the search finds, if any. */
let intersectSegment = (curve, {Segment.start: start, end}) => {
  let difference = (t, s) => {
    let onCurve = at(curve, t)
    let onLine = {
      Point.x: start.x +. s *. (end.x -. start.x),
      y: start.y +. s *. (end.y -. start.y),
    }
    onCurve->Point.subtract(onLine)
  }
  let from = guess =>
    switch solve(difference, guess, 0.) {
    | Some((t, s)) if !(t < 0. || t > 1. || s < 0. || s > 1.) => Some(at(curve, t))
    | _ => None
    }
  switch from(0.5) {
  | Some(_) as found => found
  | None =>
    switch from(0.2) {
    | Some(_) as found => found
    | None => from(0.8)
    }
  }
}

let closestPoint = (curve, point) => {
  let tolerance = 1e-3
  let maxSteps = 30.
  let distanceAt = t => Point.distance(point, at(curve, t))
  let closest = ref(0.)
  let least = ref(infinity)
  for step in 0 to 29 {
    let step = Int.toFloat(step)
    let distance = distanceAt(step /. maxSteps)
    if distance < least.contents {
      least := distance
      closest := step
    }
  }
  let rec localMinimum = (low, high, middle) =>
    if high -. low > tolerance {
      let middle = (high +. low) /. 2.
      distanceAt(middle -. tolerance) < distanceAt(middle +. tolerance)
        ? localMinimum(low, middle, middle)
        : localMinimum(middle, high, middle)
    } else {
      middle
    }
  let low = Math.max((closest.contents -. 1.) /. maxSteps, 0.)
  let high = Math.min((closest.contents +. 1.) /. maxSteps, 1.)
  at(curve, localMinimum(low, high, low))
}

let distance = (curve, point) => Point.distance(point, closestPoint(curve, point))

/** The values at the turning points of one coordinate. */
let extremes = (p0, p1, p2, p3) => {
  let i = p1 -. p0
  let j = p2 -. p1
  let k = p3 -. p2
  let a = 3. *. i -. 6. *. j +. 3. *. k
  let b = 6. *. j -. 6. *. i
  let c = 3. *. i
  let discriminant = b *. b -. 4. *. a *. c
  let valueAt = t => t >= 0. && t <= 1. ? Some(blend(t, p0, p1, p2, p3)) : None
  if !(discriminant >= 0.) {
    (None, None)
  } else if a == 0. {
    let t = -.c /. b
    (valueAt(t), valueAt(t))
  } else {
    (
      valueAt((-.b +. Math.sqrt(discriminant)) /. (2. *. a)),
      valueAt((-.b -. Math.sqrt(discriminant)) /. (2. *. a)),
    )
  }
}

let range = (p0, p1, p2, p3) => {
  let widen = ((low, high), value) =>
    switch value {
    | Some(value) => (Math.min(low, value), Math.max(high, value))
    | None => (low, high)
    }
  let (first, second) = extremes(p0, p1, p2, p3)
  (Math.min(p0, p3), Math.max(p0, p3))->widen(first)->widen(second)
}

let bounds = ({start, control1, control2, end}) => {
  let (minX, maxX) = range(start.x, control1.x, control2.x, end.x)
  let (minY, maxY) = range(start.y, control1.y, control2.y, end.y)
  {Box.minX, minY, maxX, maxY}
}
