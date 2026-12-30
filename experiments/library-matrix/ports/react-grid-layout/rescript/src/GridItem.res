// react/components/GridItem.
open Model
open Page
open Positions

type gesture = {event: event, node: element}
type dragHandler = (string, float, float, gesture) => unit
type resizeHandler = (string, float, float, gesture, handle) => unit

type props = {
  geometry: geometry,
  i: string,
  x: float,
  y: float,
  w: float,
  h: float,
  minW?: float,
  maxW?: float,
  minH?: float,
  maxH?: float,
  static?: bool,
  className?: string,
  onDragStart?: dragHandler,
  onDrag?: dragHandler,
  onDragStop?: dragHandler,
  onResizeStart?: resizeHandler,
  onResize?: resizeHandler,
  onResizeStop?: resizeHandler,
  isDraggable: bool,
  isResizable: bool,
  isBounded: bool,
  cssTransforms: bool,
  positionStrategy: strategy,
  dragThreshold?: float,
  resizeHandles?: array<handle>,
  constraints: array<constraint_>,
  layoutItem?: layoutItem,
  children: React.element,
}

// A press that has not moved far enough to be a drag.
type pending = {x: float, y: float, mutable dx: float, mutable dy: float}

let noRect: rect = {top: 0., left: 0., width: 0., height: 0.}
let handleLabel = handle =>
  switch handle {
  | N => "Resize north"
  | S => "Resize south"
  | E => "Resize east"
  | W => "Resize west"
  | NE => "Resize northeast"
  | NW => "Resize northwest"
  | SE => "Resize southeast"
  | SW => "Resize southwest"
  }
let keyDelta = (key, handle) => {
  let across = isEast(handle) ? 1. : isWest(handle) ? -1. : 0.
  let down = isSouth(handle) ? 1. : isNorth(handle) ? -1. : 0.
  switch key {
  | "ArrowRight" => (across, 0.)
  | "ArrowLeft" => (-.across, 0.)
  | "ArrowDown" => (0., down)
  | "ArrowUp" => (0., -.down)
  | _ => (0., 0.)
  }
}

// Writes a style to the element outside React, and clears the properties an earlier one set.
let paintStyle = (node, style: style, tracked) => {
  let target = Page.style(node)
  tracked->Set.forEach(key =>
    if style->Dict.get(key) === None {
      target->Dict.set(key, "")
    }
  )
  style
  ->Dict.toArray
  ->Array.forEach(((key, value)) => {
    tracked->Set.add(key)
    target->Dict.set(key, value)
  })
}

type handleProps = {
  ref: Page.ref,
  className: string,
  tabIndex: int,
  role: string,
  @as("aria-label") label: string,
  @as("aria-orientation") orientation: option<string>,
  @as("aria-valuemin") valueMin: float,
  @as("aria-valuemax") valueMax: option<float>,
  @as("aria-valuenow") valueNow: float,
  @as("aria-valuetext") valueText: string,
  onKeyDown: event => unit,
}
@module("react/jsx-runtime") external span: (@as("span") _, handleProps) => React.element = "jsx"
type cloneProps = {ref: Page.ref, className: string, style: style}

let render = (props: props) => {
  let {geometry, i, x, y, w, h, isDraggable, isResizable, constraints, positionStrategy} = props
  let {containerWidth, rowHeight, margin: (marginX, marginY)} = geometry
  let {scale} = positionStrategy
  let minW = props.minW->Option.getOr(1.)
  let maxW = props.maxW->Option.getOr(infinity)
  let minH = props.minH->Option.getOr(1.)
  let maxH = props.maxH->Option.getOr(infinity)
  let dragThreshold = props.dragThreshold->Option.getOr(0.)
  let (dragging, setDragging) = React.useState(() => false)
  let (resizing, setResizing) = React.useState(() => false)
  let elementRef: Page.ref = React.useRef(Nullable.null)
  let dragPosition = React.useRef(({left: 0., top: 0.}: point))
  let resizePosition = React.useRef(noRect)
  let painted = React.useRef(None)
  let pending = React.useRef(None)
  let edgeScroll = React.useRef(None)
  let stopEdgeScroll = () => {
    edgeScroll.current->Option.forEach((controller: EdgeScroll.t) => controller.stop())
    edgeScroll.current = None
  }
  React.useEffect(() => Some(stopEdgeScroll), [])
  let layoutItem = switch props.layoutItem {
  | Some(item) => item
  | None => {
      ...newItem(i, ~x, ~y, ~w, ~h),
      minW: Some(minW),
      maxW: Some(maxW),
      minH: Some(minH),
      maxH: Some(maxH),
    }
  }
  let constraintContext = node => {
    cols: geometry.cols,
    maxRows: geometry.maxRows,
    containerWidth,
    rowHeight,
    margin: geometry.margin,
    containerHeight: () =>
      node
      ->Option.flatMap(node => node->offsetParent->Null.toOption)
      ->Option.mapOr(0., clientHeight),
  }
  let constrainedCell = ({left, top}: point) =>
    constraints->Constraints.applyPosition(
      layoutItem,
      geometry->cellAt(~top, ~left, ~w),
      constraintContext(None),
    )
  let rectWith = (~drag, ~resize) => geometry->itemRect(x, y, w, h, ~drag, ~resize)
  let paint = (~drag, ~resize) =>
    elementRef.current->Nullable.forEach(element => {
      let live = positionStrategy.calcStyle(rectWith(~drag, ~resize))
      let tracked = switch painted.current {
      | Some(tracked) => tracked
      | None =>
        let tracked = Set.make()
        painted.current = Some(tracked)
        tracked
      }
      paintStyle(element, live, tracked)
    })

  let onDragStart = (event, {node}: DraggableCore.data) =>
    switch (props.onDragStart, node->offsetParent->Null.toOption) {
    | (Some(onDragStart), Some(offsetParent)) =>
      let parent = rectOf(offsetParent)
      let rect = rectOf(node)
      let at: point = switch positionStrategy.calcDragPosition {
      | Some(calcDragPosition) =>
        let (clientX, clientY) = (event->clientX, event->clientY)
        calcDragPosition(
          ~clientX,
          ~clientY,
          ~offsetX=clientX -. rect.left,
          ~offsetY=clientY -. rect.top,
        )
      | None => {left: rect.left /. scale, top: rect.top /. scale}
      }
      let position: point = {
        left: at.left -.
        parent.left /. scale +.
        offsetParent->scrollLeft -.
        offsetParent->clientLeft,
        top: at.top -.
        parent.top /. scale +.
        offsetParent->scrollTop -.
        offsetParent->clientTop,
      }
      dragPosition.current = position
      stopEdgeScroll()
      edgeScroll.current = Some(EdgeScroll.make(node))
      setDragging(_ => true)
      if dragThreshold > 0. {
        pending.current = Some({x: event->clientX, y: event->clientY, dx: 0., dy: 0.})
      } else {
        let {x, y} = constrainedCell(position)
        onDragStart(i, x, y, {event, node})
      }
    | _ => ()
    }

  // Follows the pointer by a distance, once the press has become a drag.
  let follow = (onDrag, event, node, dx, dy) => {
    edgeScroll.current->Option.forEach((controller: EdgeScroll.t) =>
      controller.feed(event->clientX, event->clientY)
    )
    let {left, top} = dragPosition.current
    let (left, top) = (left +. dx, top +. dy)
    let position: point = switch node->offsetParent->Null.toOption {
    | Some(offsetParent) if props.isBounded =>
      let height = unitsToPixels(h, rowHeight, marginY)
      let width = unitsToPixels(w, columnWidth(geometry), marginX)
      {
        top: clamp(top, 0., offsetParent->clientHeight -. height),
        left: clamp(left, 0., containerWidth -. width),
      }
    | _ => {top, left}
    }
    dragPosition.current = position
    paint(~drag=Some(position), ~resize=None)
    let {x, y} = constrainedCell(position)
    onDrag(i, x, y, {event, node})
  }
  let onDrag = (event, {node, deltaX, deltaY}: DraggableCore.data) =>
    switch props.onDrag {
    | Some(onDrag) if dragging =>
      switch pending.current {
      | None => follow(onDrag, event, node, deltaX, deltaY)
      | Some(press) =>
        press.dx = press.dx +. deltaX
        press.dy = press.dy +. deltaY
        let travelled = Math.hypot(event->clientX -. press.x, event->clientY -. press.y)
        if travelled >= dragThreshold {
          pending.current = None
          let {left, top} = rectWith(~drag=None, ~resize=None)
          dragPosition.current = {left, top}
          let {x, y} = constrainedCell({left, top})
          props.onDragStart->Option.forEach(onDragStart => onDragStart(i, x, y, {event, node}))
          follow(onDrag, event, node, press.dx, press.dy)
        }
      }
    | _ => ()
    }
  let onDragStop = (event, {node}: DraggableCore.data) => {
    stopEdgeScroll()
    switch props.onDragStop {
    | Some(onDragStop) if dragging =>
      let wasPending = pending.current !== None
      pending.current = None
      let position = dragPosition.current
      setDragging(_ => false)
      dragPosition.current = {left: 0., top: 0.}
      if !wasPending {
        let {x, y} = constrainedCell(position)
        onDragStop(i, x, y, {event, node})
      }
    | _ => ()
    }
  }

  let logical = handle => geometry.direction === Rtl ? mirror(handle) : handle
  let resizeEvent = (handler, ~before, ~live=false) => (
    event,
    {node, size, handle}: Resizable.data,
  ) => {
    before()
    handler->Option.forEach(handler => {
      let resting = rectWith(~drag=None, ~resize=None)
      let rect = resizeInDirection(handle, resting, size, containerWidth)
      resizePosition.current = rect
      if live && resizing {
        paint(~drag=None, ~resize=Some(rect))
      }
      let {w, h} =
        constraints->Constraints.applySize(
          layoutItem,
          geometry->sizeOf(~width=rect.width, ~height=rect.height),
          logical(handle),
          constraintContext(Some(node)),
        )
      let event = event->nativeEvent->Option.getOr(event)
      handler(i, w, h, {event, node}, logical(handle))
    })
  }

  let rect = rectWith(
    ~drag=dragging && pending.current === None ? Some(dragPosition.current) : None,
    ~resize=resizing ? Some(resizePosition.current) : None,
  )
  React.useLayoutEffect(() => {
    if dragging && edgeScroll.current === None {
      elementRef.current->Nullable.forEach(element =>
        edgeScroll.current = Some(EdgeScroll.make(element))
      )
    }
    None
  }, [dragging])
  // Rendering has caught up with the painted style.
  React.useLayoutEffectOnEveryRender(() => {
    switch (painted.current, elementRef.current->Nullable.toOption) {
    | (Some(tracked), Some(element)) =>
      painted.current = None
      paintStyle(element, positionStrategy.calcStyle(rect), tracked)
    | _ => ()
    }
    None
  })
  let colWidth = columnWidth(geometry)
  let limits = (w, h) => (
    unitsToPixels(w, colWidth, marginX),
    unitsToPixels(h, rowHeight, marginY),
  )
  let minConstraints = React.useMemo(
    () => limits(minW, minH),
    (minW, minH, colWidth, rowHeight, geometry.margin),
  )
  let maxConstraints = React.useMemo(
    () => limits(maxW, maxH),
    (maxW, maxH, colWidth, rowHeight, geometry.margin),
  )

  let draggableOpts: Resizable.draggableOpts = React.useMemo(
    () => ({disabled: !isResizable}: Resizable.draggableOpts),
    [isResizable],
  )

  let onKeyDown = (event, handle) =>
    if (
      isResizable &&
      !resizing &&
      !dragging &&
      !(event->defaultPrevented) &&
      !(event->ctrlKey) &&
      !(event->metaKey) &&
      !(event->altKey)
    ) {
      let (dw, dh) = keyDelta(event->key, handle)
      if dw !== 0. || dh !== 0. {
        event->preventDefault
        event->stopPropagation
        let node = event->currentTarget
        let size =
          constraints->Constraints.applySize(
            layoutItem,
            {w: clamp(w +. dw, minW, maxW), h: clamp(h +. dh, minH, maxH)},
            logical(handle),
            constraintContext(Some(elementRef.current->Nullable.getOr(node))),
          )
        if size.w !== w || size.h !== h {
          let gesture = {event: event->nativeEvent->Option.getOr(event), node}
          let send = (handler, w, h) =>
            handler->Option.forEach(handler => handler(i, w, h, gesture, logical(handle)))
          send(props.onResizeStart, w, h)
          send(props.onResize, size.w, size.h)
          send(props.onResizeStop, size.w, size.h)
        }
      }
    }
  let renderHandle = (handle, ref) => {
    let isVertical = handle === N || handle === S
    let isHorizontal = handle === E || handle === W
    let valueMax = isVertical ? maxH : maxW
    span({
      ref,
      className: `react-resizable-handle react-resizable-handle-${(handle :> string)}`,
      tabIndex: 0,
      role: "slider",
      label: handleLabel(handle),
      orientation: isVertical ? Some("vertical") : isHorizontal ? Some("horizontal") : None,
      valueMin: isVertical ? minH : minW,
      valueMax: Float.isFinite(valueMax) ? Some(valueMax) : None,
      valueNow: isVertical ? h : w,
      valueText: `${Float.toString(w)} by ${Float.toString(h)}`,
      onKeyDown: event => onKeyDown(event, handle),
    })
  }

  let resizeHandles = props.resizeHandles->Option.getOr([SE])
  let child = React.Children.only(props.children)
  <DraggableCore
    disabled={!isDraggable}
    onStart=onDragStart
    onDrag
    onStop=onDragStop
    cancel=".react-resizable-handle"
    scale
    nodeRef=elementRef
  >
    <Resizable
      draggableOpts
      className={isResizable ? "" : "react-resizable-hide"}
      width=rect.width
      height=rect.height
      minConstraints
      maxConstraints
      onResizeStart={resizeEvent(props.onResizeStart, ~before=() => setResizing(_ => true))}
      onResize={resizeEvent(props.onResize, ~before=() => (), ~live=true)}
      onResizeStop={resizeEvent(props.onResizeStop, ~before=() => {
        setResizing(_ => false)
        resizePosition.current = noRect
      })}
      transformScale=scale
      resizeHandles={geometry.direction === Rtl ? resizeHandles->Array.map(mirror) : resizeHandles}
      handle={isResizable ? Some(renderHandle) : None}
    >
      {React.cloneElement(
        child,
        {
          ref: elementRef,
          className: classes([
            "react-grid-item",
            child->className->Option.getOr(""),
            props.className->Option.getOr(""),
            props.static === Some(true) ? "static" : "",
            resizing ? "resizing" : "",
            isDraggable ? "react-draggable" : "",
            dragging ? "react-draggable-dragging" : "",
            props.cssTransforms ? "cssTransforms" : "",
          ]),
          style: Dict.make()
          ->Dict.assign(child->styleOf->Option.getOr(Dict.make()))
          ->Dict.assign(positionStrategy.calcStyle(rect)),
        },
      )}
    </Resizable>
  </DraggableCore>
}

let isSameGeometry = (a, b) =>
  a.cols === b.cols &&
  a.rowHeight === b.rowHeight &&
  a.containerWidth === b.containerWidth &&
  a.maxRows === b.maxRows &&
  a.margin === b.margin &&
  a.containerPadding === b.containerPadding &&
  a.direction === b.direction
let make = React.memoCustomCompareProps(render, (a, b) =>
  a.x === b.x &&
  a.y === b.y &&
  a.w === b.w &&
  a.h === b.h &&
  a.minW === b.minW &&
  a.maxW === b.maxW &&
  a.minH === b.minH &&
  a.maxH === b.maxH &&
  isSameGeometry(a.geometry, b.geometry) &&
  a.children === b.children &&
  a.positionStrategy.scale === b.positionStrategy.scale &&
  a.isDraggable === b.isDraggable &&
  a.isResizable === b.isResizable &&
  a.isBounded === b.isBounded &&
  a.cssTransforms === b.cssTransforms &&
  a.onDrag === b.onDrag &&
  a.onDragStop === b.onDragStop &&
  a.onResize === b.onResize &&
  a.onResizeStop === b.onResizeStop
)
