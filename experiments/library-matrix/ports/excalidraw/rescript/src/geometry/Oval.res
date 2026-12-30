// Ellipses of @excalidraw/math.

type t = {center: Point.t, halfWidth: float, halfHeight: float}

let distance = ({center, halfWidth: a, halfHeight: b}, point) => {
  let translated = Point.add(point, Point.scale(center, -1.))
  let px = Math.abs(translated.x)
  let py = Math.abs(translated.y)
  let tx = ref(0.707)
  let ty = ref(0.707)
  for _ in 1 to 3 {
    let ex = (a *. a -. b *. b) *. Math.pow(tx.contents, ~exp=3.) /. a
    let ey = (b *. b -. a *. a) *. Math.pow(ty.contents, ~exp=3.) /. b
    let rx = a *. tx.contents -. ex
    let ry = b *. ty.contents -. ey
    let qx = px -. ex
    let qy = py -. ey
    let r = Math.hypot(ry, rx)
    let q = Math.hypot(qy, qx)
    let x = Math.min(1., Math.max(0., (qx *. r /. q +. ex) /. a))
    let y = Math.min(1., Math.max(0., (qy *. r /. q +. ey) /. b))
    let t = Math.hypot(y, x)
    tx := x /. t
    ty := y /. t
  }
  Point.distance(
    translated,
    {
      x: a *. tx.contents *. Math.sign(translated.x),
      y: b *. ty.contents *. Math.sign(translated.y),
    },
  )
}

let intersectSegment = ({center, halfWidth: rx, halfHeight: ry}, {Segment.start: start, end}) => {
  let direction = Point.subtract(end, start)
  let offset = Point.subtract(start, center)
  let scaled = v => {Point.x: v.Point.x /. (rx *. rx), y: v.y /. (ry *. ry)}
  let a = Point.dot(direction, scaled(direction))
  let b = Point.dot(direction, scaled(offset))
  let c = Point.dot(offset, scaled(offset)) -. 1.
  let d = b *. b -. a *. c
  let hitAt = t =>
    0. <= t && t <= 1.
      ? [{Point.x: start.x +. (end.x -. start.x) *. t, y: start.y +. (end.y -. start.y) *. t}]
      : []
  if d > 0. {
    [...hitAt((-.b -. Math.sqrt(d)) /. a), ...hitAt((-.b +. Math.sqrt(d)) /. a)]
  } else if d == 0. {
    hitAt(-.b /. a)
  } else {
    []
  }
}
