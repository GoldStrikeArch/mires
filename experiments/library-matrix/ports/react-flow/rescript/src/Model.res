// The types of @xyflow/system that the rendering core uses, for flat graphs.
type position = | @as("top") Top | @as("right") Right | @as("bottom") Bottom | @as("left") Left
type handleType = | @as("source") Source | @as("target") Target
type connectionMode = | @as("strict") Strict | @as("loose") Loose
type zIndexMode = | @as("auto") Auto | @as("basic") Basic | @as("manual") Manual

type xy = {x: float, y: float}
type dimensions = {width: float, height: float}
type measured = {width?: float, height?: float}
type coordinateExtent = ((float, float), (float, float))
type extent = Parent | Bounds(coordinateExtent)
type transform = (float, float, float)

type handle = {
  @as("type") type_: handleType,
  position: position,
  x: float,
  y: float,
  width?: float,
  height?: float,
  id?: string,
}

type handleBounds = {
  id: option<string>,
  width: float,
  height: float,
  nodeId: string,
  x: float,
  y: float,
  position: position,
  @as("type") type_: handleType,
}
type nodeHandleBounds = {source: array<handleBounds>, target: array<handleBounds>}

type data = {label: string}

type node = {
  id: string,
  position: xy,
  data: data,
  width?: float,
  height?: float,
  handles?: array<handle>,
  selected?: bool,
  dragging?: bool,
  draggable?: bool,
  selectable?: bool,
  connectable?: bool,
  focusable?: bool,
  hidden?: bool,
  zIndex?: float,
  initialWidth?: float,
  initialHeight?: float,
  origin?: (float, float),
  extent?: extent,
  parentId?: string,
  measured?: measured,
}
type internals = {
  positionAbsolute: xy,
  handleBounds: option<nodeHandleBounds>,
  z: float,
  userNode: node,
  isParent: bool,
}
type internalNode = {...node, internals: internals}

type edge = {
  id: string,
  source: string,
  target: string,
  sourceHandle?: string,
  targetHandle?: string,
  selected?: bool,
  selectable?: bool,
  focusable?: bool,
  zIndex?: float,
  interactionWidth?: float,
}
type connection = {
  edgeId: string,
  source: string,
  target: string,
  sourceHandle: option<string>,
  targetHandle: option<string>,
}

type nodeLookup = Map.t<string, internalNode>
type edgeLookup = Map.t<string, edge>
type connectionLookup = Map.t<string, Map.t<string, connection>>

// `new Map(map)`
@new external copyMap: Map.t<'k, 'v> => Map.t<'k, 'v> = "Map"
