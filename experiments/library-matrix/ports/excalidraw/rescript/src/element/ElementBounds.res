// element/bounds.ts: where an element is, with and without its rotation.

type cached = {version: int, box: Box.t}

let rotatedCache: WeakMap.t<Element.t, cached> = WeakMap.make()
let unrotatedCache: WeakMap.t<Element.t, cached> = WeakMap.make()

/** `getElementAbsoluteCoords`: the box before rotation, and the point that it rotates around. */
let coords = (element: Element.t) => {
  let {x, y, width, height, points} = element
  if Element.hasPoints(element) {
    let box = Box.ofPoints(points)->Box.translate(x, y)
    (box, Point.center(Box.topLeft(box), Box.bottomRight(box)))
  } else {
    (
      {Box.minX: x, minY: y, maxX: x +. width, maxY: y +. height},
      {Point.x: x +. width /. 2., y: y +. height /. 2.},
    )
  }
}

let roughOptions = (element: Element.t) => {
  let {width, height, points, backgroundColor} = element
  let maxSize = Math.max(width, height)
  let minSize = Math.min(width, height)
  let roughness = Int.toFloat(element.roughness)
  // Small elements get less roughness.
  let keeps =
    (minSize >= 20. && maxSize >= 50.) ||
    (minSize >= 15. && element.roundness != Sharp && element.kind == Line) ||
    maxSize >= 50.
  Rough.options(
    ~seed=element.seed,
    ~roughness=keeps ? roughness : Math.min(roughness /. (maxSize < 10. ? 3. : 2.), 2.5),
    ~multiStroke=element.strokeStyle == Solid,
    ~preserveVertices=element.roughness < 2,
    ~fill=element.kind == Line && Shape.isLoop(points) && backgroundColor != "transparent",
  )
}

/** The bounds of the curves in a path. */
let opsBounds = (ops, transform) => {
  let current = ref(Point.origin)
  ops->Array.reduce(Box.empty, (box, op) =>
    switch op {
    | Rough.Move(p) =>
      current := p
      box
    | CurveTo(control1, control2, end) =>
      let control1 = transform(control1)
      let control2 = transform(control2)
      let transformedEnd = transform(end)
      let start = transform(current.contents)
      current := end
      box->Box.union(Curve.bounds(Curve.make(start, control1, control2, transformedEnd)))
    | LineTo(_) => box
    }
  )
}

let linearBounds = (element: Element.t, center, angle) => {
  let {x, y, points} = element
  let options = roughOptions(element)
  let drawing = if element.roundness != Sharp {
    Rough.curve(points, options)
  } else if options.fill {
    Rough.polygon(points, options)
  } else {
    Rough.linearPath(points, options)
  }
  Rough.pathOps(drawing)->opsBounds(p =>
    Point.rotate({x: x +. p.x, y: y +. p.y}, center, angle)
  )
}

let boundsOf4 = (a: Point.t, b: Point.t, c: Point.t, d: Point.t) => {
  Box.minX: Math.min(Math.min(a.x, b.x), Math.min(c.x, d.x)),
  minY: Math.min(Math.min(a.y, b.y), Math.min(c.y, d.y)),
  maxX: Math.max(Math.max(a.x, b.x), Math.max(c.x, d.x)),
  maxY: Math.max(Math.max(a.y, b.y), Math.max(c.y, d.y)),
}

let calculate = (element: Element.t, angle) => {
  let ({Box.minX: x1, minY: y1, maxX: x2, maxY: y2}, center) = coords(element)
  let {Point.x: cx, y: cy} = center
  let rotated = (x, y) => Point.rotate({x, y}, center, angle)
  switch element.kind {
  | Freedraw =>
    let {x, y} = element
    let pivot = {Point.x: cx -. x, y: cy -. y}
    element.points->Array.map(p => Point.rotate(p, pivot, angle))->Box.ofPoints->Box.translate(x, y)
  | Line | Arrow => linearBounds(element, center, angle)
  | Diamond => boundsOf4(rotated(cx, y1), rotated(cx, y2), rotated(x1, cy), rotated(x2, cy))
  | Ellipse =>
    let w = (x2 -. x1) /. 2.
    let h = (y2 -. y1) /. 2.
    let cos = Math.cos(angle)
    let sin = Math.sin(angle)
    let ww = Math.hypot(w *. cos, h *. sin)
    let hh = Math.hypot(h *. cos, w *. sin)
    {minX: cx -. ww, minY: cy -. hh, maxX: cx +. ww, maxY: cy +. hh}
  | Rectangle | Selection =>
    boundsOf4(rotated(x1, y1), rotated(x1, y2), rotated(x2, y2), rotated(x2, y1))
  }
}

/** The bounds are kept for each version of an element. */
let cachedBounds = (cache, element: Element.t, angle) =>
  switch cache->WeakMap.get(element) {
  | Some({version, box}) if version == element.version => box
  | _ =>
    let box = calculate(element, angle)
    cache->WeakMap.set(element, {version: element.version, box})->WeakMap.ignore
    box
  }

let get = (element: Element.t) => cachedBounds(rotatedCache, element, element.angle)

let unrotated = (element: Element.t) =>
  element.angle != 0. ? cachedBounds(unrotatedCache, element, 0.) : get(element)

let center = element => Box.center(get(element))

let common = elements =>
  Array.length(elements) == 0
    ? {Box.minX: 0., minY: 0., maxX: 0., maxY: 0.}
    : elements->Array.reduce(Box.empty, (box, element) => box->Box.union(get(element)))
