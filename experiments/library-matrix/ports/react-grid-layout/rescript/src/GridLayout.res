// react/components/GridLayout.
open Model
open Geometry
open Drag

type gridConfig = {
  cols: float,
  rowHeight: float,
  margin: (float, float),
  containerPadding: Null.t<(float, float)>,
  maxRows?: float,
  direction: direction,
}
type dragConfig = {enabled?: bool, bounded?: bool, threshold?: float}
type resizeConfig = {enabled?: bool, handles?: array<handle>}
type gestureHandler = (
  layout,
  option<layoutItem>,
  option<layoutItem>,
  option<placeholder>,
  GridItem.gesture,
) => unit

type props = {
  width: float,
  layout: layout,
  gridConfig: gridConfig,
  dragConfig: dragConfig,
  resizeConfig: resizeConfig,
  positionStrategy: Positions.strategy,
  constraints: array<constraint_>,
  compactor: option<compactor>,
  autoSize: bool,
  className: string,
  style: Positions.style,
  onLayoutChange: layout => unit,
  onDragStart: gestureHandler,
  onDrag: gestureHandler,
  onDragStop: gestureHandler,
  onResizeStart: gestureHandler,
  onResize: gestureHandler,
  onResizeStop: gestureHandler,
  children: React.element,
}

type drag = {enabled: bool, bounded: bool, threshold: float}
type resize = {enabled: bool, handles: array<handle>}

// The last step of a gesture that left the layout as it was, for pointer moves within one cell.
type settled = {
  key: string,
  layout: layout,
  newLayout: layout,
  moved: layoutItem,
  placeholder: placeholder,
}
// What the layout was last synchronised with.
type synced = {
  authored: layout,
  children: React.element,
  cols: float,
  maxRows: float,
  compactor: compactor,
}

let useEvent = handler => {
  let latest = React.useRef(handler)
  latest.current = handler
  React.useCallback((a, b, c, d) => latest.current(a, b, c, d), [])
}
let useResizeEvent = handler => {
  let latest = React.useRef(handler)
  latest.current = handler
  React.useCallback((a, b, c, d, e) => latest.current(a, b, c, d, e), [])
}
let placeholderOf = ({i, x, y, w, h}: layoutItem): placeholder => {i, x, y, w, h}
let movedItem = (before: layout, after: layout, item) =>
  after[before->Array.indexOf(item)]->Option.getOr(item)

type rootProps = {
  dir: option<string>,
  className: string,
  style: Positions.style,
  children: array<React.element>,
}
@module("react/jsx-runtime") external root: (@as("div") _, rootProps) => React.element = "jsxs"

module Core = {
  // `props.layout` is the application's layout within the bounds of the grid, `authored` as it was
  // passed.
  type props = {grid: props, authored: layout}

  let make = ({grid: props, authored}: props) => {
    let {children, width, positionStrategy, constraints, layout: propsLayout, onLayoutChange} = props
    let config = React.useMemo(() => {
      let {cols, rowHeight, margin, direction} = props.gridConfig
      {
        cols,
        rowHeight,
        margin,
        direction,
        containerPadding: props.gridConfig.containerPadding->Null.getOr(margin),
        maxRows: props.gridConfig.maxRows->Option.getOr(infinity),
        containerWidth: 0.,
      }
    }, [props.gridConfig])
    let {cols, rowHeight, maxRows, margin} = config
    let drag = React.useMemo(() => {
      enabled: props.dragConfig.enabled->Option.getOr(true),
      bounded: props.dragConfig.bounded->Option.getOr(false),
      threshold: props.dragConfig.threshold->Option.getOr(3.),
    }, [props.dragConfig])
    let resize = React.useMemo(() => {
      enabled: props.resizeConfig.enabled->Option.getOr(true),
      handles: props.resizeConfig.handles->Option.getOr([SE]),
    }, [props.resizeConfig])
    let compactor = props.compactor->Option.getOr(Compaction.default)
    let {compactType, allowOverlap, preventCollision} = compactor
    let usesTransforms = positionStrategy.strategyType === Transform
    let geometry = {...config, containerWidth: width}

    let (mounted, setMounted) = React.useState(() => false)
    let (layout, setLayout) = React.useState(() =>
      Sync.synchronize(propsLayout, children, ~cols, ~maxRows, compactor)
    )
    let (activeDrag, setActiveDrag) = React.useState(() => None)
    let (resizing, setResizing) = React.useState(() => false)
    let oldDragItem = React.useRef(None)
    let horizontalBase = React.useRef(None)
    let oldResizeItem = React.useRef(None)
    let settled = React.useRef(None)
    let previousLayout = React.useRef(layout)
    let synced = React.useRef({authored, children, cols, maxRows, compactor})
    let layoutMap = React.useMemo(() => Sync.indexById(layout), [layout])
    let latestLayout = React.useRef(layout)
    latestLayout.current = layout
    let horizontalConfig = React.useRef((compactor, cols))
    horizontalConfig.current = (compactor, cols)
    let previousHorizontalConfig = React.useRef((compactor, cols))
    let latestActiveDrag = React.useRef(activeDrag)
    latestActiveDrag.current = activeDrag
    let latestMap = React.useRef(layoutMap)
    latestMap.current = layoutMap

    let move = React.useCallback(
      (from, item, x, y) =>
        moveWithoutMutation(from, item, ~compactType, ~x, ~y, ~preventCollision, ~allowOverlap),
      (compactType, preventCollision, allowOverlap),
    )
    React.useEffect(() => {
      settled.current = None
      let (previous, previousCols) = previousHorizontalConfig.current
      if cols !== previousCols || !Compaction.isSame(compactor, previous) {
        horizontalBase.current = None
        previousHorizontalConfig.current = (compactor, cols)
      }
      None
    }, (compactor, cols, preventCollision, move))
    React.useEffect(() => {
      setMounted(_ => true)
      if !Sync.isEqual(layout, propsLayout) {
        onLayoutChange(layout)
      }
      None
    }, [])
    React.useEffect(() => {
      if activeDrag === None {
        let previous = synced.current
        let layoutChanged = !Sync.isEqual(authored, previous.authored)
        let boundsChanged = cols !== previous.cols || maxRows !== previous.maxRows
        let childrenChanged = !Sync.isSameChildren(children, previous.children)
        if (
          layoutChanged ||
          boundsChanged ||
          childrenChanged ||
          !Compaction.isSame(compactor, previous.compactor)
        ) {
          let base = if layoutChanged {
            propsLayout
          } else if boundsChanged {
            Sync.rebound(layout, propsLayout, children, ~cols, ~maxRows)
          } else {
            layout
          }
          let next = Sync.synchronize(base, children, ~cols, ~maxRows, compactor)
          if !Sync.isEqual(next, layout) {
            setLayout(_ => next)
          }
        }
        synced.current = {authored, children, cols, maxRows, compactor}
      }
      None
    }, (propsLayout, children, cols, maxRows, compactor, activeDrag, layout))
    let notifyLayoutChange = React.useCallback(next =>
      if !Sync.isSameLayout(next, previousLayout.current) {
        previousLayout.current = next
        onLayoutChange(next)
      }
    , [onLayoutChange])
    React.useEffect(() => {
      if activeDrag === None {
        notifyLayoutChange(layout)
      }
      None
    }, (layout, activeDrag, notifyLayoutChange))
    let containerHeight = React.useMemo(() => {
      let rows = bottom(layout)
      let (_, marginY) = margin
      let (_, paddingY) = geometry.containerPadding
      Positions.pixels(rows *. rowHeight +. (rows -. 1.) *. marginY +. paddingY *. 2.)
    }, (layout, rowHeight, margin, config.containerPadding))

    let commitGesture = (key, currentLayout, compacted, newLayout, moved, placeholder) => {
      let commit = () => {
        latestActiveDrag.current = Some(placeholder)
        latestLayout.current = compacted
        setLayout(_ => compacted)
        setActiveDrag(_ => Some(placeholder))
      }
      if Sync.isSamePositions(compacted, currentLayout) {
        let unchanged = switch latestActiveDrag.current {
        | Some({i, x, y, w, h}: placeholder) =>
          i === placeholder.i &&
          x === placeholder.x &&
          y === placeholder.y &&
          w === placeholder.w &&
          h === placeholder.h
        | None => false
        }
        let layout = unchanged ? currentLayout : compacted
        settled.current = Some({key, layout, newLayout, moved, placeholder})
        if !unchanged {
          commit()
        }
      } else {
        settled.current = None
        commit()
      }
    }
    let itemOf = (currentLayout, i) =>
      currentLayout === layout ? latestMap.current->Map.get(i) : findById(currentLayout, i)
    let settledStep = (key, currentLayout) =>
      settled.current->Option.filter(hit => hit.key === key && hit.layout === currentLayout)

    let {onDragStart, onResizeStart} = props
    let onDragStart = React.useCallback((i, _, _, gesture) =>
      latestMap.current
      ->Map.get(i)
      ->Option.forEach(item => {
        let (compactor, cols) = horizontalConfig.current
        let base = createHorizontalBase(latestLayout.current, item, compactor, ~cols)
        settled.current = None
        oldDragItem.current = Some(cloneItem(item))
        horizontalBase.current = base
        let placeholder = Some(placeholderOf(item))
        latestActiveDrag.current = placeholder
        setActiveDrag(_ => placeholder)
        onDragStart(latestLayout.current, Some(item), Some(item), None, gesture)
      })
    , [onDragStart])
    let resolveDragStep = (currentLayout, item: layoutItem, x, y) =>
      switch horizontalBase.current {
      | Some(base)
        if base.oldItem.i === item.i &&
        base.cols === cols &&
        base.owned->WeakSet.has(currentLayout) &&
        Compaction.isSame(base.compactor, compactor) =>
        resolveHorizontal(base, ~x, ~y, compactor, ~cols)
      | _ =>
        let newLayout = move(currentLayout, item, x, y)
        let compacted = compactor.compact(newLayout, cols)
        {newLayout, compacted, moved: movedItem(currentLayout, newLayout, item)}
      }
    let onDrag = useEvent((i, x, y, gesture) =>
      switch oldDragItem.current {
      | Some(oldItem: layoutItem) if oldItem.i === i =>
        let currentLayout = latestLayout.current
        itemOf(currentLayout, i)->Option.forEach(item => {
          let key = `${i},${Float.toString(x)},${Float.toString(y)}`
          switch settledStep(key, currentLayout) {
          | Some({newLayout, moved, placeholder}) =>
            props.onDrag(newLayout, Some(oldItem), Some(moved), Some(placeholder), gesture)
          | None =>
            let {newLayout, compacted, moved} = resolveDragStep(currentLayout, item, x, y)
            let placeholder = placeholderOf(findById(compacted, i)->Option.getOr(item))
            props.onDrag(newLayout, Some(oldItem), Some(moved), Some(placeholder), gesture)
            commitGesture(key, currentLayout, compacted, newLayout, moved, placeholder)
          }
        })
      | _ => ()
      }
    )
    let onDragStop = useEvent((i, x, y, gesture) =>
      switch oldDragItem.current {
      | Some(oldItem) if oldItem.i === i =>
        let currentLayout = latestLayout.current
        itemOf(currentLayout, i)->Option.forEach(item => {
          let {compacted, moved} = resolveDragStep(currentLayout, item, x, y)
          props.onDragStop(compacted, Some(oldItem), Some(moved), None, gesture)
          settled.current = None
          oldDragItem.current = None
          horizontalBase.current = None
          latestActiveDrag.current = None
          setActiveDrag(_ => None)
          setLayout(_ => compacted)
          notifyLayoutChange(compacted)
        })
      | _ => ()
      }
    )
    let onResizeStart = React.useCallback((i, _, _, gesture: GridItem.gesture, _) => {
      let isBusy =
        Page.eventType(gesture.event) === "keydown" &&
          (oldDragItem.current !== None || oldResizeItem.current !== None)
      if !isBusy {
        latestMap.current
        ->Map.get(i)
        ->Option.forEach(item => {
          settled.current = None
          oldResizeItem.current = Some(cloneItem(item))
          setResizing(_ => true)
          onResizeStart(latestLayout.current, Some(item), Some(item), None, gesture)
        })
      }
    }, [onResizeStart])
    let resizeItem = (key, currentLayout, oldItem, item: layoutItem, w, h, gesture, handle) => {
      let fromNorth = isNorth(handle)
      // A west or north handle moves the item, but not out of the grid.
      let (x, w) = switch isWest(handle) ? item.x +. (item.w -. w) : item.x {
      | x if isWest(handle) && x < 0. => (0., item.w)
      | x => (x, w)
      }
      let (y, h) = switch fromNorth ? item.y +. (item.h -. h) : item.y {
      | y if fromNorth && y < 0. => (0., item.h)
      | y => (y, h)
      }
      let isBlocked =
        preventCollision &&
        !allowOverlap &&
        allCollisions(currentLayout, {...item, x, y, w, h})->Array.some(other => other.i !== item.i)
      let (x, y, w, h) = isBlocked ? (item.x, item.y, item.w, item.h) : (x, y, w, h)
      let resize = (copy: layoutItem) => {
        copy.w = w
        copy.h = h
        if fromNorth {
          copy.y = y
        }
      }
      withLayoutItem(currentLayout, item.i, resize)->Option.forEach(((resizedLayout, copy)) => {
        let shouldMove = (isWest(handle) || fromNorth) && !isBlocked
        let newLayout = shouldMove ? move(resizedLayout, copy, x, y) : resizedLayout
        let moved = movedItem(resizedLayout, newLayout, copy)
        // Read the moved item now: compaction moves the items of its input.
        let placeholder = placeholderOf(moved)
        props.onResize(newLayout, Some(oldItem), Some(moved), Some(placeholder), gesture)
        let compacted = compactor.compact(newLayout, cols)
        findById(compacted, item.i)->Option.forEach(resized =>
          if fromNorth {
            resized.y = placeholder.y
          }
        )
        commitGesture(key, currentLayout, compacted, newLayout, moved, placeholder)
      })
    }
    let onResize = useResizeEvent((i, w, h, gesture, handle: handle) =>
      switch oldResizeItem.current {
      | Some(oldItem: layoutItem) if oldItem.i === i =>
        let currentLayout = latestLayout.current
        let key = `${i},${Float.toString(w)},${Float.toString(h)},${(handle :> string)}`
        switch settledStep(key, currentLayout) {
        | Some({newLayout, moved, placeholder}) =>
          props.onResize(newLayout, Some(oldItem), Some(moved), Some(placeholder), gesture)
        | None =>
          itemOf(currentLayout, i)->Option.forEach(item =>
            resizeItem(key, currentLayout, oldItem, item, w, h, gesture, handle)
          )
        }
      | _ => ()
      }
    )
    let onResizeStop = useResizeEvent((i, _, _, gesture, _) =>
      switch oldResizeItem.current {
      | Some(oldItem) if oldItem.i === i =>
        let compacted = compactor.compact(latestLayout.current, cols)
        let item =
          latestLayout.current === layout ? latestMap.current->Map.get(i) : findById(compacted, i)
        props.onResizeStop(compacted, Some(oldItem), item, None, gesture)
        settled.current = None
        oldResizeItem.current = None
        latestActiveDrag.current = None
        setActiveDrag(_ => None)
        setResizing(_ => false)
        setLayout(_ => compacted)
        notifyLayoutChange(compacted)
      | _ => ()
      }
    )

    let gridItem = child =>
      switch child->Page.keyOf->Null.toOption->Option.flatMap(key => layoutMap->Map.get(key)) {
      | None => React.null
      | Some(item) =>
        let {i, x, y, w, h, static} = item
        let isDraggable = item.isDraggable->Option.getOr(!static && drag.enabled)
        <GridItem
          key=i
          geometry
          i
          x
          y
          w
          h
          minW=?item.minW
          maxW=?item.maxW
          minH=?item.minH
          maxH=?item.maxH
          static
          onDragStart
          onDrag
          onDragStop
          onResizeStart
          onResize
          onResizeStop
          isDraggable
          isResizable={item.isResizable->Option.getOr(!static && resize.enabled)}
          isBounded={isDraggable && drag.bounded && item.isBounded !== Some(false)}
          cssTransforms={usesTransforms && mounted}
          positionStrategy
          dragThreshold=drag.threshold
          resizeHandles={item.resizeHandles->Option.getOr(resize.handles)}
          constraints
          layoutItem=item
        >
          {child}
        </GridItem>
      }
    root({
      dir: geometry.direction === Rtl ? Some("rtl") : None,
      className: Page.classes(["react-grid-layout", props.className]),
      style: dict{"height": props.autoSize ? containerHeight : ""}->Dict.assign(props.style),
      children: [
        React.Children.map(children, child =>
          React.isValidElement(child) ? gridItem(child) : React.null
        ),
        switch activeDrag {
        | None => React.null
        | Some({i, x, y, w, h}) =>
          <GridItem
            geometry
            i
            x
            y
            w
            h
            className={Page.classes(["react-grid-placeholder", resizing ? "placeholder-resizing" : ""])}
            isDraggable=false
            isResizable=false
            isBounded=false
            cssTransforms=usesTransforms
            positionStrategy
            constraints
          >
            <div />
          </GridItem>
        },
      ],
    })
  }
}

let make = (props: props) => {
  let {layout: authored, gridConfig: {cols, ?maxRows}} = props
  let maxRows = maxRows->Option.getOr(infinity)
  let layout = React.useMemo(
    () => Constraints.boundLayout(authored, ~cols, ~maxRows),
    (authored, cols, maxRows),
  )
  <Core grid={...props, layout} authored />
}
