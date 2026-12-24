// utils/general.ts, utils/graph.ts and utils/edges/*.ts of @xyflow/system.
open Model

type rect = {x: float, y: float, width: float, height: float}
type box = {x: float, y: float, mutable x2: float, mutable y2: float}

// What the size functions read; user nodes and internal nodes are both of this type.
type sized = {
  measured?: measured,
  width?: float,
  height?: float,
  initialWidth?: float,
  initialHeight?: float,
}

let infinity = Float.Constants.positiveInfinity
let infiniteExtent: coordinateExtent = ((-.infinity, -.infinity), (infinity, infinity))

let clamp = (value, min, max) => Math.min(Math.max(value, min), max)

let clampPosition = (position: xy, ((minX, minY), (maxX, maxY)): coordinateExtent, size: dimensions): xy => {
  x: clamp(position.x, minX, maxX -. size.width),
  y: clamp(position.y, minY, maxY -. size.height),
}

// The measured size, else the one the user set, else the initial one.
let nodeWidth = (node: sized) =>
  switch node {
  | {measured: {width}} | {width} | {initialWidth: width} => width
  | _ => 0.
  }
let nodeHeight = (node: sized) =>
  switch node {
  | {measured: {height}} | {height} | {initialHeight: height} => height
  | _ => 0.
  }

let getNodeDimensions = (node: sized): dimensions => {width: nodeWidth(node), height: nodeHeight(node)}

let nodeHasDimensions = (node: sized) =>
  switch node {
  | {measured: {width: _}} | {width: _} | {initialWidth: _} =>
    switch node {
    | {measured: {height: _}} | {height: _} | {initialHeight: _} => true
    | _ => false
    }
  | _ => false
  }

let getNodePositionWithOrigin = (node: node, nodeOrigin): xy => {
  let {width, height} = getNodeDimensions((node :> sized))
  let (originX, originY) = node.origin->Option.getOr(nodeOrigin)
  let offsetX = width *. originX
  let offsetY = height *. originY
  {x: node.position.x -. offsetX, y: node.position.y -. offsetY}
}

let getBoundsOfBoxes = (a: box, b: box): box => {
  x: Math.min(a.x, b.x),
  y: Math.min(a.y, b.y),
  x2: Math.max(a.x2, b.x2),
  y2: Math.max(a.y2, b.y2),
}

let boxToRect = ({x, y, x2, y2}: box): rect => {x, y, width: x2 -. x, height: y2 -. y}

let nodeToBox = (node: internalNode): box => {
  let {x, y} = node.internals.positionAbsolute
  {x, y, x2: x +. nodeWidth((node :> sized)), y2: y +. nodeHeight((node :> sized))}
}

let getRectsOverlappingArea = (aX, aY, aWidth, aHeight, bX, bY, bWidth, bHeight) => {
  let xOverlap = Math.max(0., Math.min(aX +. aWidth, bX +. bWidth) -. Math.max(aX, bX))
  let yOverlap = Math.max(0., Math.min(aY +. aHeight, bY +. bHeight) -. Math.max(aY, bY))
  Math.ceil(xOverlap *. yOverlap)
}

let getOverlappingArea = (a: rect, b: rect) =>
  getRectsOverlappingArea(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)

let getNodesInside = (
  nodes: nodeLookup,
  rect: rect,
  (tx, ty, tScale): transform,
  ~partially=false,
  ~excludeNonSelectableNodes=false,
) => {
  let paneX = (rect.x -. tx) /. tScale
  let paneY = (rect.y -. ty) /. tScale
  let paneWidth = rect.width /. tScale
  let paneHeight = rect.height /. tScale
  let visibleNodes = []
  nodes->Map.forEach(node => {
    let selectable = node.selectable->Option.getOr(true)
    let hidden = node.hidden->Option.getOr(false)
    if !((excludeNonSelectableNodes && !selectable) || hidden) {
      let width = nodeWidth((node :> sized))
      let height = nodeHeight((node :> sized))
      let {x, y} = node.internals.positionAbsolute
      let overlappingArea = getRectsOverlappingArea(paneX, paneY, paneWidth, paneHeight, x, y, width, height)
      let area = width *. height
      let partiallyVisible = partially && overlappingArea > 0.
      let forceInitialRender = node.internals.handleBounds === None
      if (
        forceInitialRender ||
        partiallyVisible ||
        overlappingArea >= area ||
        node.dragging->Option.getOr(false)
      ) {
        visibleNodes->Array.push(node)
      }
    }
  })
  visibleNodes
}

let isEdgeVisible = (
  ~sourceNode,
  ~targetNode,
  ~width,
  ~height,
  ~transform as (tx, ty, tScale): transform,
) => {
  let edgeBox = getBoundsOfBoxes(nodeToBox(sourceNode), nodeToBox(targetNode))
  if edgeBox.x === edgeBox.x2 {
    edgeBox.x2 = edgeBox.x2 +. 1.
  }
  if edgeBox.y === edgeBox.y2 {
    edgeBox.y2 = edgeBox.y2 +. 1.
  }
  let viewRect: rect = {
    x: -.tx /. tScale,
    y: -.ty /. tScale,
    width: width /. tScale,
    height: height /. tScale,
  }
  getOverlappingArea(viewRect, boxToRect(edgeBox)) > 0.
}

let getElevatedEdgeZIndex = (
  ~selected=false,
  ~zIndex=0.,
  ~sourceNode: internalNode,
  ~targetNode: internalNode,
  ~elevateOnSelect=false,
  ~zIndexMode=Basic,
) =>
  if zIndexMode === Manual {
    zIndex
  } else {
    let raised = (node: internalNode) =>
      node.parentId->Option.isSome || (elevateOnSelect && node.selected->Option.getOr(false))
        ? node.internals.z
        : 0.
    let edgeZ = elevateOnSelect && selected ? zIndex +. 1000. : zIndex
    edgeZ +. Math.max(raised(sourceNode), raised(targetNode))
  }

type edgePosition = {
  sourceX: float,
  sourceY: float,
  targetX: float,
  targetY: float,
  sourcePosition: position,
  targetPosition: position,
}

let nonZero = (size: option<float>) => size->Option.getOr(0.) !== 0.

let isNodeInitialized = (node: internalNode) =>
  (node.internals.handleBounds !== None ||
    switch node.handles {
    | Some(handles) => Array.length(handles) > 0
    | None => false
    }) && (
      nonZero(node.measured->Option.flatMap(m => m.width)) ||
      nonZero(node.width) ||
      nonZero(node.initialWidth)
    )

let getHandle = (bounds: array<handleBounds>, handleId) =>
  switch handleId {
  | None | Some("") => bounds->Array.get(0)
  | Some(id) => bounds->Array.find(bound => bound.id === Some(id))
  }

let getHandlePosition = (node: internalNode, handle: handleBounds): xy => {
  let x = handle.x +. node.internals.positionAbsolute.x
  let y = handle.y +. node.internals.positionAbsolute.y
  let {width, height} = handle
  switch handle.position {
  | Top => {x: x +. width /. 2., y}
  | Right => {x: x +. width, y: y +. height /. 2.}
  | Bottom => {x: x +. width /. 2., y: y +. height}
  | Left => {x, y: y +. height /. 2.}
  }
}

let getEdgePosition = (~sourceNode, ~targetNode, ~sourceHandle, ~targetHandle, ~connectionMode): option<
  edgePosition,
> =>
  if !isNodeInitialized(sourceNode) || !isNodeInitialized(targetNode) {
    None
  } else {
    let sourceBounds = switch sourceNode.internals.handleBounds {
    | Some({source}) => source
    | None => []
    }
    let targetBounds = switch targetNode.internals.handleBounds {
    | Some({source, target}) => connectionMode === Strict ? target : target->Array.concat(source)
    | None => []
    }
    switch (getHandle(sourceBounds, sourceHandle), getHandle(targetBounds, targetHandle)) {
    | (Some(sourceHandle), Some(targetHandle)) =>
      let source = getHandlePosition(sourceNode, sourceHandle)
      let target = getHandlePosition(targetNode, targetHandle)
      Some({
        sourceX: source.x,
        sourceY: source.y,
        targetX: target.x,
        targetY: target.y,
        sourcePosition: sourceHandle.position,
        targetPosition: targetHandle.position,
      })
    | _ => None
    }
  }

let calculateControlOffset = (distance, curvature) =>
  distance >= 0. ? 0.5 *. distance : curvature *. 25. *. Math.sqrt(-.distance)

let getControlWithCurvature = (pos, x1, y1, x2, y2, c) =>
  switch pos {
  | Left => (x1 -. calculateControlOffset(x1 -. x2, c), y1)
  | Right => (x1 +. calculateControlOffset(x2 -. x1, c), y1)
  | Top => (x1, y1 -. calculateControlOffset(y1 -. y2, c))
  | Bottom => (x1, y1 +. calculateControlOffset(y2 -. y1, c))
  }

let getBezierEdgeCenter = (
  sourceX, sourceY, targetX, targetY, sourceControlX, sourceControlY, targetControlX, targetControlY,
) => {
  let centerX = sourceX *. 0.125 +. sourceControlX *. 0.375 +. targetControlX *. 0.375 +. targetX *. 0.125
  let centerY = sourceY *. 0.125 +. sourceControlY *. 0.375 +. targetControlY *. 0.375 +. targetY *. 0.125
  (centerX, centerY, Math.abs(centerX -. sourceX), Math.abs(centerY -. sourceY))
}

let getBezierPath = (
  ~sourceX, ~sourceY, ~sourcePosition=Bottom, ~targetX, ~targetY, ~targetPosition=Top, ~curvature=0.25,
) => {
  let (sourceControlX, sourceControlY) =
    getControlWithCurvature(sourcePosition, sourceX, sourceY, targetX, targetY, curvature)
  let (targetControlX, targetControlY) =
    getControlWithCurvature(targetPosition, targetX, targetY, sourceX, sourceY, curvature)
  let (labelX, labelY, offsetX, offsetY) = getBezierEdgeCenter(
    sourceX, sourceY, targetX, targetY, sourceControlX, sourceControlY, targetControlX, targetControlY,
  )
  let text = Float.toString
  (
    `M${text(sourceX)},${text(sourceY)} C${text(sourceControlX)},${text(sourceControlY)} ${text(
        targetControlX,
      )},${text(targetControlY)} ${text(targetX)},${text(targetY)}`,
    labelX,
    labelY,
    offsetX,
    offsetY,
  )
}
