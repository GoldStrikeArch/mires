// element/resizeElements.ts: resizes and rotates the selected elements.

type handle = N | S | E | W | NE | NW | SE | SW

type options = {discreteAngle: bool, fromCenter: bool, keepRatio: bool}

let movesEast = handle => handle == E || handle == NE || handle == SE
let movesWest = handle => handle == W || handle == NW || handle == SW
let movesNorth = handle => handle == N || handle == NE || handle == NW
let movesSouth = handle => handle == S || handle == SE || handle == SW
let isHorizontal = handle => movesEast(handle) || movesWest(handle)
let isVertical = handle => movesNorth(handle) || movesSouth(handle)
let isCorner = handle => isHorizontal(handle) && isVertical(handle)

type axis = X | Y

let rescale = (points, axis, size, ~normalize) => {
  let get = (p: Point.t) => axis == X ? p.x : p.y
  let set = (p: Point.t, value) => axis == X ? {...p, x: value} : {...p, y: value}
  let coordinates = points->Array.map(get)
  let least = Math.minMany(coordinates)
  let extent = Math.maxMany(coordinates) -. least
  let scale = extent == 0. ? 1. : size /. extent
  let nextLeast = ref(infinity)
  let scaled = points->Array.map(p => {
    let value = get(p) *. scale
    if value < nextLeast.contents {
      nextLeast := value
    }
    set(p, value)
  })
  // Lines of two points stay where they are.
  if !normalize || Array.length(scaled) == 2 {
    scaled
  } else {
    let translation = least -. nextLeast.contents
    scaled->Array.map(p => set(p, get(p) +. translation))
  }
}

let rescaledPoints = (element: Element.t, width, height, ~normalize) =>
  element.points->rescale(Y, height, ~normalize)->rescale(X, width, ~normalize)

/** The bounds that an element would have with another size, without its rotation. */
let resizedCoords = (element: Element.t, width, height) => {
  let {x, y} = element
  if !Element.hasPoints(element) {
    {Box.minX: x, minY: y, maxX: x +. width, maxY: y +. height}
  } else {
    let points = rescaledPoints(element, width, height, ~normalize=true)
    let box = if element.kind == Freedraw {
      Box.ofPoints(points)
    } else {
      let options = ElementBounds.roughOptions(element)
      let drawing =
        element.roundness == Sharp
          ? Rough.linearPath(points, options)
          : Rough.curve(points, options)
      Rough.pathOps(drawing)->ElementBounds.opsBounds(p => p)
    }
    box->Box.translate(x, y)
  }
}

type anchor =
  | TopLeft
  | TopRight
  | BottomLeft
  | BottomRight
  | Center
  | EastSide
  | WestSide
  | NorthSide
  | SouthSide

let anchorOf = (handle, {fromCenter, keepRatio}) =>
  switch handle {
  | _ if fromCenter => Center
  | N => keepRatio ? SouthSide : BottomRight
  | E => keepRatio ? WestSide : TopLeft
  | S => keepRatio ? NorthSide : TopLeft
  | W => keepRatio ? EastSide : BottomRight
  | NE => BottomLeft
  | NW => BottomRight
  | SE => TopLeft
  | SW => TopRight
  }

/** Where the corner of a rotated element goes, so that the anchor stays in place. */
let resizedOrigin = (anchor, {Point.x: x, y}, (oldW, oldH), (newW, newH), angle) => {
  let sin = Math.sin(angle)
  let cos = Math.cos(angle)
  switch anchor {
  | TopLeft => {
      Point.x: x +.
      (oldW -. newW) /. 2. +.
      (newW -. oldW) /. 2. *. cos +.
      (oldH -. newH) /. 2. *. sin,
      y: y +. (oldH -. newH) /. 2. +. (newW -. oldW) /. 2. *. sin +. (newH -. oldH) /. 2. *. cos,
    }
  | TopRight => {
      x: x +. (oldW -. newW) /. 2. *. (cos +. 1.) +. (oldH -. newH) /. 2. *. sin,
      y: y +. (oldH -. newH) /. 2. +. (oldW -. newW) /. 2. *. sin +. (newH -. oldH) /. 2. *. cos,
    }
  | BottomLeft => {
      x: x +. (oldW -. newW) /. 2. *. (1. -. cos) +. (newH -. oldH) /. 2. *. sin,
      y: y +. (oldH -. newH) /. 2. *. (cos +. 1.) +. (newW -. oldW) /. 2. *. sin,
    }
  | BottomRight => {
      x: x +. (oldW -. newW) /. 2. *. (cos +. 1.) +. (newH -. oldH) /. 2. *. sin,
      y: y +. (oldH -. newH) /. 2. *. (cos +. 1.) +. (oldW -. newW) /. 2. *. sin,
    }
  | Center => {x: x -. (newW -. oldW) /. 2., y: y -. (newH -. oldH) /. 2.}
  | EastSide => {
      x: x +. (oldW -. newW) /. 2. *. (cos +. 1.),
      y: y +. (oldW -. newW) /. 2. *. sin +. (oldH -. newH) /. 2.,
    }
  | WestSide => {
      x: x +. (oldW -. newW) /. 2. *. (1. -. cos),
      y: y +. (newW -. oldW) /. 2. *. sin +. (oldH -. newH) /. 2.,
    }
  | NorthSide => {
      x: x +. (oldW -. newW) /. 2. +. (oldH -. newH) /. 2. *. sin,
      y: y +. (newH -. oldH) /. 2. *. (cos -. 1.),
    }
  | SouthSide => {
      x: x +. (oldW -. newW) /. 2. +. (newH -. oldH) /. 2. *. sin,
      y: y +. (oldH -. newH) /. 2. *. (cos +. 1.),
    }
  }
}

/** The size that puts the dragged edge under the pointer. */
let sizeAtPointer = (latest: Element.t, original: Element.t, handle, pointer, options) => {
  let start = resizedCoords(original, original.width, original.height)
  let center = Point.center(Box.topLeft(start), Box.bottomRight(start))
  let {x, y} = Point.rotate(pointer, center, -.original.angle)
  let current = resizedCoords(latest, latest.width, latest.height)
  let currentWidth = current.maxX -. current.minX
  let currentHeight = current.maxY -. current.minY
  let scaleX = if movesWest(handle) {
    (start.maxX -. x) /. currentWidth
  } else if movesEast(handle) {
    (x -. start.minX) /. currentWidth
  } else {
    (start.maxX -. start.minX) /. currentWidth
  }
  let scaleY = if movesNorth(handle) {
    (start.maxY -. y) /. currentHeight
  } else if movesSouth(handle) {
    (y -. start.minY) /. currentHeight
  } else {
    (start.maxY -. start.minY) /. currentHeight
  }
  let width = latest.width *. scaleX
  let height = latest.height *. scaleY
  let (width, height) = options.fromCenter
    ? (2. *. width -. original.width, 2. *. height -. original.height)
    : (width, height)
  if !options.keepRatio {
    (width, height)
  } else {
    let widthRatio = Math.abs(width) /. original.width
    let heightRatio = Math.abs(height) /. original.height
    if isCorner(handle) {
      let ratio = Math.max(widthRatio, heightRatio)
      (
        original.width *. ratio *. Math.sign(width),
        original.height *. ratio *. Math.sign(height),
      )
    } else {
      (width *. heightRatio, height *. widthRatio)
    }
  }
}

let resizeOne = (scene, latest: Element.t, original: Element.t, handle, pointer, options) => {
  let (width, height) = sizeAtPointer(latest, original, handle, pointer, options)
  let points = Element.hasPoints(original)
    ? Some(rescaledPoints(original, width, height, ~normalize=true))
    : None
  let position = {Point.x: original.x, y: original.y}
  let corner = Element.isLinear(original) ? Box.topLeft(ElementBounds.get(original)) : position
  let origin =
    anchorOf(handle, options)->resizedOrigin(
      corner,
      (original.width, original.height),
      (width, height),
      original.angle,
    )
  let (origin, points) = switch points {
  // Lines keep their first point at the position.
  | Some(points) if Element.isLinear(original) =>
    let first = points->Array.getUnsafe(0)
    (
      origin->Point.add(Point.subtract(position, corner))->Point.add(first),
      Some(points->Array.map(Point.subtract(_, first))),
    )
  | _ => (origin, points)
  }
  let x = width < 0. ? origin.x +. width : origin.x
  let y = height < 0. ? origin.y +. height : origin.y
  if width != 0. && height != 0. && Float.isFinite(x) && Float.isFinite(y) {
    scene->Scene.mutate(
      latest,
      {x, y, width: Math.abs(width), height: Math.abs(height), points: ?points},
    )
  }
}

/** The size of the whole selection under the pointer, and whether that mirrors it. */
let commonSizeAtPointer = (box: Box.t, handle, pointer: Point.t, anchor: Point.t, options) => {
  let width = box.maxX -. box.minX
  let height = box.maxY -. box.minY
  let factor = options.fromCenter ? 2. : 1.
  let reachX = Math.abs(pointer.x -. anchor.x)
  let reachY = Math.abs(pointer.y -. anchor.y)
  let size = if options.keepRatio {
    let scale = Math.max(reachX /. width, reachY /. height) *. factor
    (
      width *. scale *. Math.sign(pointer.x -. anchor.x),
      height *. scale *. Math.sign(pointer.y -. anchor.y),
    )
  } else {
    (
      isHorizontal(handle) ? reachX *. factor : width,
      isVertical(handle) ? reachY *. factor : height,
    )
  }
  let flipX =
    (movesEast(handle) && pointer.x < anchor.x) || (movesWest(handle) && pointer.x > anchor.x)
  let flipY =
    (movesSouth(handle) && pointer.y < anchor.y) || (movesNorth(handle) && pointer.y > anchor.y)
  (size, flipX, flipY)
}

/** The point on the other side of the selection, which does not move. */
let fixedPoint = ({Box.minX: minX, minY, maxX, maxY}, handle, options) =>
  if options.fromCenter {
    {Point.x: (minX +. maxX) /. 2., y: (minY +. maxY) /. 2.}
  } else {
    {
      x: if movesEast(handle) {
        minX
      } else if movesWest(handle) {
        maxX
      } else {
        minX +. (maxX -. minX) /. 2.
      },
      y: if movesSouth(handle) {
        minY
      } else if movesNorth(handle) {
        maxY
      } else {
        minY +. (maxY -. minY) /. 2.
      },
    }
  }

let resizeMany = (scene, elements, originals, handle, pointer, options) => {
  let targets = elements->Array.filterMap(latest =>
    originals->Map.get(latest.Element.id)->Option.map(original => (latest, original))
  )
  let box = ElementBounds.common(targets->Array.map(((_, original)) => original))
  let anchor = fixedPoint(box, handle, options)
  let ((nextWidth, nextHeight), flipX, flipY) = commonSizeAtPointer(
    box,
    handle,
    pointer,
    anchor,
    options,
  )
  if nextWidth != 0. && nextHeight != 0. {
    let width = box.maxX -. box.minX
    let height = box.maxY -. box.minY
    let nextWidth =
      options.keepRatio && Math.abs(nextWidth /. nextHeight -. width /. height) > 0.001
        ? nextHeight *. (width /. height)
        : nextWidth
    let ratioX = Math.abs(nextWidth) /. width
    let ratioY = Math.abs(nextHeight) /. height
    let keepsRatio =
      options.keepRatio ||
      targets->Array.some(((latest, _)) =>
        latest.angle != 0. || Array.length(latest.groupIds) > 0
      )
    let (scaleX, scaleY) = if keepsRatio {
      let scale = if isCorner(handle) {
        Math.max(ratioX, ratioY)
      } else if isHorizontal(handle) {
        ratioX
      } else {
        ratioY
      }
      (scale, scale)
    } else {
      (isHorizontal(handle) ? ratioX : 1., isVertical(handle) ? ratioY : 1.)
    }
    let factorX = flipX ? -1. : 1.
    let factorY = flipY ? -1. : 1.
    targets
    ->Array.map(((latest, original)) => {
      let width = original.width *. scaleX
      let height = original.height *. scaleY
      let hasPoints = Element.hasPoints(original)
      // A box has its position at the other corner once it is mirrored.
      let shiftX = flipX && !hasPoints ? width : 0.
      let shiftY = flipY && !hasPoints ? height : 0.
      let update: Element.update = {
        x: anchor.x +. factorX *. ((original.x -. anchor.x) *. scaleX +. shiftX),
        y: anchor.y +. factorY *. ((original.y -. anchor.y) *. scaleY +. shiftY),
        width,
        height,
        angle: Point.normalizeAngle(original.angle *. factorX *. factorY),
        points: ?(
          hasPoints
            ? Some(
                rescaledPoints(original, width *. factorX, height *. factorY, ~normalize=false),
              )
            : None
        ),
      }
      (latest, update)
    })
    ->Array.forEach(((latest, update)) => scene->Scene.mutate(latest, update))
    Scene.triggerUpdate(scene)
  }
}

let resize = (scene, elements, originals, handle, pointer, options) =>
  switch elements {
  | [latest] =>
    originals
    ->Map.get(latest.Element.id)
    ->Option.forEach(original => scene->resizeOne(latest, original, handle, pointer, options))
  | _ => scene->resizeMany(elements, originals, handle, pointer, options)
  }

let discreteStep = Math.Constants.pi /. 12.

let angleTo = (pointer: Point.t, center: Point.t, options) => {
  let angle =
    5. *. Math.Constants.pi /. 2. +.
      Math.atan2(~y=pointer.y -. center.y, ~x=pointer.x -. center.x)
  if options.discreteAngle {
    let angle = angle +. discreteStep /. 2.
    angle -. angle->Float.mod(discreteStep)
  } else {
    angle
  }
}

let coordsCenter = element => {
  let (box, _) = ElementBounds.coords(element)
  Point.center(Box.topLeft(box), Box.bottomRight(box))
}

let rotate = (scene, elements, originals, pointer, center, options) =>
  switch elements {
  | [element] =>
    let angle = angleTo(pointer, coordsCenter(element), options)
    scene->Scene.mutate(element, {angle: Point.normalizeAngle(angle)})
  | _ =>
    let centerAngle = angleTo(pointer, center, options)
    elements->Array.forEach((element: Element.t) => {
      let from = coordsCenter(element)
      let originalAngle = switch originals->Map.get(element.id) {
      | Some(original) => original.Element.angle
      | None => element.angle
      }
      let to = Point.rotate(from, center, centerAngle +. originalAngle -. element.angle)
      scene->Scene.mutate(
        element,
        {
          x: element.x +. (to.x -. from.x),
          y: element.y +. (to.y -. from.y),
          angle: Point.normalizeAngle(centerAngle +. originalAngle),
        },
      )
    })
    Scene.triggerUpdate(scene)
  }
