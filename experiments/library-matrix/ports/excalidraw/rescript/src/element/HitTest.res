// element/collision.ts and element/distance.ts: is a point on or in an element?

let least = distances => distances->Array.reduce(infinity, (a, b) => Math.min(a, b))

let distanceToShape = ({Shape.lines: lines, curves}, point) =>
  least([
    ...lines->Array.map(Segment.distance(_, point)),
    ...curves->Array.map(Curve.distance(_, point)),
  ])

let oval = (element: Element.t) => {
  Oval.center: ElementBounds.center(element),
  halfWidth: element.width /. 2.,
  halfHeight: element.height /. 2.,
}

/** From the point to the outline. A box stays unrotated and the point turns the other way. */
let distance = (element: Element.t, point) => {
  let unrotated = () => Point.rotate(point, ElementBounds.center(element), -.element.angle)
  switch element.kind {
  | Rectangle | Selection => distanceToShape(Shape.rectangle(element), unrotated())
  | Diamond => distanceToShape(Shape.diamond(element), unrotated())
  | Ellipse => Oval.distance(oval(element), unrotated())
  | Line | Arrow | Freedraw => distanceToShape(Shape.path(element), point)
  }
}

let intersectShape = ({Shape.lines: lines, curves}, segment) => {
  let onLines = lines->Array.filterMap(Segment.intersection(_, segment))
  let segmentBounds = Segment.bounds(segment)
  let onCurves = curves->Array.filterMap(curve =>
    // The bounds are the cheap check.
    Curve.bounds(curve)->Box.intersect(segmentBounds)
      ? Curve.intersectSegment(curve, segment)
      : None
  )
  [...onLines, ...onCurves]
}

let intersections = (element: Element.t, segment: Segment.t) =>
  if !(Segment.bounds(segment)->Box.intersect(ElementBounds.get(element))) {
    []
  } else {
    let unrotated = intersect => {
      let center = ElementBounds.center(element)
      let turn = Point.rotate(_, center, -.element.angle)
      intersect(Segment.make(turn(segment.start), turn(segment.end)))->Array.map(p =>
        Point.rotate(p, center, element.angle)
      )
    }
    switch element.kind {
    | Rectangle | Selection => unrotated(intersectShape(Shape.rectangle(element), _))
    | Diamond => unrotated(intersectShape(Shape.diamond(element), _))
    | Ellipse => unrotated(Oval.intersectSegment(oval(element), _))
    | Line | Arrow | Freedraw => intersectShape(Shape.path(element), segment)
    }
  }

/** Counts how often a ray from the point crosses the outline: an odd number means inside. */
let isInside = (element: Element.t, point) =>
  if Element.hasPoints(element) && !Shape.isLoop(element.points) {
    false
  } else {
    let box = ElementBounds.get(element)
    if !(box->Box.contains(point)) {
      false
    } else {
      let center = Point.center(Box.topLeft(box), Box.bottomRight(box))
      let fromCenter = Point.subtract(point, center)
      let direction =
        Point.magnitudeSquared(fromCenter) < 0.1 *. 0.1 ? {Point.x: 0., y: 1.} : fromCenter
      let away =
        Point.normalize(direction)
        ->Point.scale(Math.max(element.width, element.height) *. 2.)
        ->Point.add(center)
      let hits = intersections(element, Segment.make(point, away))
      let distinct =
        hits->Array.filterWithIndex((hit, i) => hits->Array.findIndex(Point.equal(_, hit)) == i)
      mod(Array.length(distinct), 2) == 1
    }
  }

/** Is the element filled, so that a hit inside counts? */
let testsInside = (element: Element.t) =>
  element.kind != Arrow &&
  !Element.isTransparent(element.backgroundColor) &&
  (!Element.hasPoints(element) || Shape.isLoop(element.points))

let hits = (element: Element.t, point, ~threshold) => {
  let box = ElementBounds.unrotated(element)
  let margin = {
    Box.minX: box.minX -. threshold,
    minY: box.minY -. threshold,
    maxX: box.maxX +. threshold,
    maxY: box.maxY +. threshold,
  }
  // The box rules out almost every element before the exact test.
  margin->Box.contains(Point.rotate(point, Box.center(box), -.element.angle)) &&
    ((testsInside(element) && isInside(element, point)) || distance(element, point) <= threshold)
}
