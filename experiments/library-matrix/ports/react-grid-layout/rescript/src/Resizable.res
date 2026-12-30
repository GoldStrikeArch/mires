// react-resizable's Resizable: handles on a child, each one a DraggableCore. DraggableCore and
// GridItem clone it with mouse handlers and give it everything else.
open Model
open Page

type phase =
  | @as("onResizeStart") Start
  | @as("onResize") Resize
  | @as("onResizeStop") Stop
type data = {node: element, size: extent, handle: handle}
type handler = (event, data) => unit

// What every handle's DraggableCore gets.
type draggableOpts = {disabled: bool}

type props = {
  draggableOpts: draggableOpts,
  className: string,
  width: float,
  height: float,
  minConstraints: (float, float),
  maxConstraints: (float, float),
  onResizeStart: handler,
  onResize: handler,
  onResizeStop: handler,
  transformScale: float,
  resizeHandles: array<handle>,
  handle: option<(handle, Page.ref) => React.element>,
  onMouseDown?: event => unit,
  onMouseUp?: event => unit,
  children: React.element,
}

type instance = {
  mutable props: props,
  mutable handleRect: option<domRect>,
  // What the constraints have held back so far.
  mutable slack: (float, float),
  mutable size: option<extent>,
  refs: Map.t<handle, Page.ref>,
  handlers: Map.t<string, DraggableCore.handler>,
}

let reset = self => {
  self.handleRect = None
  self.slack = (0., 0.)
  self.size = None
}

let constrained = (self, width, height) => {
  let {minConstraints: (minW, minH), maxConstraints: (maxW, maxH)} = self.props
  let (slackW, slackH) = self.slack
  let fitW = Math.min(maxW, Math.max(minW, width +. slackW))
  let fitH = Math.min(maxH, Math.max(minH, height +. slackH))
  self.slack = (slackW +. (width -. fitW), slackH +. (height -. fitH))
  {width: fitW, height: fitH}
}

let handle = (self, phase, axis, event, {node, deltaX, deltaY}: DraggableCore.data) => {
  if phase === Start {
    reset(self)
  }
  let canX = axis !== N && axis !== S
  let canY = axis !== E && axis !== W
  // West and north handles move with the item's edge.
  let (deltaX, deltaY) = if isWest(axis) || isNorth(axis) {
    let rect = rectOf(node)
    let (movedX, movedY) = switch self.handleRect {
    | Some({left, top}) => (
        isWest(axis) ? rect.left -. left : 0.,
        isNorth(axis) ? rect.top -. top : 0.,
      )
    | None => (0., 0.)
    }
    self.handleRect = Some(rect)
    (deltaX +. movedX, deltaY +. movedY)
  } else {
    (deltaX, deltaY)
  }
  let deltaX = isWest(axis) ? -.deltaX : deltaX
  let deltaY = isNorth(axis) ? -.deltaY : deltaY
  let {width, height, transformScale} = self.props
  let base = self.size->Option.getOr({width, height})
  let size =
    self->constrained(
      base.width +. (canX ? deltaX /. transformScale : 0.),
      base.height +. (canY ? deltaY /. transformScale : 0.),
    )
  switch phase {
  | Start =>
    self.size = Some(size)
    self.props.onResizeStart(event, {node, size, handle: axis})
  | Resize =>
    self.size = Some(size)
    if size.width !== base.width || size.height !== base.height {
      self.props.onResize(event, {node, size, handle: axis})
    }
  | Stop =>
    self.props.onResizeStop(event, {node, size: self.size->Option.getOr(size), handle: axis})
    reset(self)
  }
}

let handlerOf = (self, phase: phase, axis: handle) => {
  let key = `${(phase :> string)}:${(axis :> string)}`
  switch self.handlers->Map.get(key) {
  | Some(handler) => handler
  | None =>
    let handler = (event, data) => self->handle(phase, axis, event, data)
    self.handlers->Map.set(key, handler)
    handler
  }
}

let refOf = (self, axis) =>
  switch self.refs->Map.get(axis) {
  | Some(ref) => ref
  | None =>
    let ref = React.createRef()
    self.refs->Map.set(axis, ref)
    ref
  }

type spanProps = {className: string, ref: Page.ref}
@module("react") external span: (@as("span") _, spanProps) => React.element = "createElement"

type cloneProps = {
  onMouseDown: option<event => unit>,
  onMouseUp: option<event => unit>,
  className: string,
  children: array<React.element>,
}

@react.componentWithProps
let make = (props: props) => {
  let (self, _) = React.useState(() => {
    props,
    handleRect: None,
    slack: (0., 0.),
    size: None,
    refs: Map.make(),
    handlers: Map.make(),
  })
  self.props = props
  React.useLayoutEffect(() => Some(() => reset(self)), [])
  let {children, draggableOpts: {disabled}, className, resizeHandles, onMouseDown: ?onMouseDown, onMouseUp: ?onMouseUp} = props
  let handles = resizeHandles->Array.map(axis => {
    let ref = self->refOf(axis)
    <DraggableCore
      key={`resizableHandle-${(axis :> string)}`}
      disabled
      nodeRef=ref
      onStop={self->handlerOf(Stop, axis)}
      onStart={self->handlerOf(Start, axis)}
      onDrag={self->handlerOf(Resize, axis)}
    >
      {switch props.handle {
      | Some(render) => render(axis, ref)
      | None =>
        span({className: `react-resizable-handle react-resizable-handle-${(axis :> string)}`, ref})
      }}
    </DraggableCore>
  })
  React.cloneElement(
    children,
    {
      onMouseDown,
      onMouseUp,
      className: classes([children->Page.className->Option.getOr(""), className, "react-resizable"]),
      children: switch children->childrenOf {
      | Some(content) => Array.concat(React.Children.toArray(content), handles)
      | None => handles
      },
    },
  )
}
