// Makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes.

type t = {random: Random.t, prefix: string, spread: float, mutable created: int}

let make = (random, ~prefix, ~spread) => {random, prefix, spread, created: 0}

let colors = ["transparent", "#a5d8ff", "#ffec99", "#b2f2bb80", "#ffffff00"]
let kinds = [
  Element.Rectangle,
  Rectangle,
  Diamond,
  Ellipse,
  Line,
  Line,
  Arrow,
  Freedraw,
]

let roundnessOf = kind => kind == Element.Rectangle ? Element.Adaptive : Proportional

let path = (random, count, reach, ~closed) => {
  let points = [Point.origin]
  for i in 1 to count - 1 {
    let {x, y} = points->Array.getUnsafe(i - 1)
    let dx = (Random.next(random) -. 0.5) *. reach
    let dy = (Random.next(random) -. 0.5) *. reach
    points->Array.push({x: x +. dx, y: y +. dy})
  }
  if closed {
    points->Array.push(Point.origin)
  }
  points
}

let element = generator => {
  let {random, spread} = generator
  let kind = random->Random.pick(kinds)
  let id = generator.prefix ++ Int.toString(generator.created)
  generator.created = generator.created + 1
  let x = Random.next(random) *. spread
  let y = Random.next(random) *. spread
  let angle = random->Random.isOneIn(3) ? Random.next(random) *. Math.Constants.pi *. 2. : 0.
  let backgroundColor = random->Random.pick(colors)
  let strokeWidth = 1 + random->Random.below(3)
  let strokeStyle = random->Random.pick([Element.Solid, Dashed, Dotted])
  let roughness = random->Random.below(3)
  let roundness = random->Random.isOneIn(2) ? roundnessOf(kind) : Sharp
  let make = Element.make(
    ~id,
    ~kind,
    ~x,
    ~y,
    ~angle,
    ~backgroundColor,
    ~strokeWidth,
    ~strokeStyle,
    ~roughness,
    ~roundness,
    ...
  )
  let ofPoints = points => {
    let (width, height) = Element.sizeOfPoints(points)
    make(~width, ~height, ~points)
  }
  switch kind {
  | Line =>
    let closed = random->Random.isOneIn(2)
    let count = (closed ? 3 : 2) + random->Random.below(4)
    ofPoints(path(random, count, 160., ~closed))
  | Arrow => ofPoints(path(random, 2 + random->Random.below(3), 240., ~closed=false))
  | Freedraw =>
    let count = 8 + random->Random.below(24)
    ofPoints(path(random, count, 24., ~closed=random->Random.isOneIn(2)))
  | Rectangle | Diamond | Ellipse | Selection =>
    let width = 10. +. Random.next(random) *. 190.
    let height = 10. +. Random.next(random) *. 190.
    make(~width, ~height)
  }
}
