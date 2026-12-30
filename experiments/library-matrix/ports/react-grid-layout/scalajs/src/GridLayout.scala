// react/components/GridLayout.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

import JsxRuntime.{jsx, jsxs}

// What the application sets. The grid completes it with the defaults.
final case class GridConfig(
    cols: Option[Double] = None,
    rowHeight: Option[Double] = None,
    margin: Option[Spacing] = None,
    containerPadding: Option[Spacing] = None,
    maxRows: Option[Double] = None,
    direction: Option[Direction] = None):
  def colsOrDefault: Double = cols.getOrElse(12)
  def maxRowsOrDefault: Double = maxRows.getOrElse(Infinity)

final class DragConfig(
    val enabled: Option[Boolean] = None, val bounded: Option[Boolean] = None, val threshold: Option[Double] = None)
final class ResizeConfig(val enabled: Option[Boolean] = None, val handles: Option[js.Array[Handle]] = None)

private final class GridSettings(config: GridConfig):
  val cols: Double = config.colsOrDefault
  val rowHeight: Double = config.rowHeight.getOrElse(150)
  val margin: Spacing = config.margin.getOrElse(Spacing(10, 10))
  val containerPadding: Spacing = config.containerPadding.getOrElse(margin)
  val maxRows: Double = config.maxRowsOrDefault
  val direction: Direction = config.direction.getOrElse(Direction.Ltr)

private final class DragSettings(config: DragConfig):
  val enabled: Boolean = config.enabled.getOrElse(true)
  val bounded: Boolean = config.bounded.getOrElse(false)
  val threshold: Double = config.threshold.getOrElse(3)

private final class ResizeSettings(config: ResizeConfig):
  val enabled: Boolean = config.enabled.getOrElse(true)
  val handles: js.Array[Handle] = config.handles.getOrElse(js.Array(Handle.SE))

/** Gets the layout, the item before and after the step, and the placeholder. */
type GridGestureHandler =
  (Layout, js.UndefOr[LayoutItem], js.UndefOr[LayoutItem], js.UndefOr[Placeholder], Gesture) => Unit

/** The application's gesture callbacks. */
final class GridHandlers(
    val onDragStart: GridGestureHandler,
    val onDrag: GridGestureHandler,
    val onDragStop: GridGestureHandler,
    val onResizeStart: GridGestureHandler,
    val onResize: GridGestureHandler,
    val onResizeStop: GridGestureHandler)

trait GridLayoutProps extends js.Object:
  val width: Double
  val layout: Layout
  val gridConfig: GridConfig
  val dragConfig: DragConfig
  val resizeConfig: ResizeConfig
  val strategy: PositionStrategy
  val constraints: js.Array[Constraint]
  val compactor: Option[Compactor]
  val autoSize: Boolean
  val className: String
  val style: Style
  val onLayoutChange: js.Function1[Layout, Unit]
  val handlers: GridHandlers
  val children: Children

/** `layout` is the application's layout within the bounds of the grid; `grid.layout` is the one it
  * passed.
  */
private trait CoreProps extends js.Object:
  val grid: GridLayoutProps
  val layout: Layout

/** The last step of a gesture that left the layout as it was, for pointer moves within one cell. */
private final class SettledStep(
    val key: String, val layout: Layout, val newLayout: Layout, val moved: LayoutItem, val placeholder: Placeholder)

/** What the layout was last synchronised with. */
private final class Synced(
    val authored: Layout, val children: Children, val cols: Double, val maxRows: Double, val compactor: Compactor)

private def placeholderOf(item: LayoutItem) = Placeholder(item.i, item.x, item.y, item.w, item.h)
private def movedItem(before: Layout, after: Layout, item: LayoutItem): LayoutItem =
  val index = before.indexOf(item)
  if index < 0 then item else after(index)

// Handlers that stay the same function and run the one of the latest render.
private def useDragEvent(handler: ItemDragHandler): ItemDragHandler =
  val latest = useLatest(handler)
  React.useCallback[ItemDragHandler]((i, x, y, gesture) => latest.current(i, x, y, gesture), js.Array())

private def useResizeEvent(handler: ItemResizeHandler): ItemResizeHandler =
  val latest = useLatest(handler)
  React.useCallback[ItemResizeHandler]((i, w, h, gesture, handle) => latest.current(i, w, h, gesture, handle), js.Array())

private val GridLayoutCore: Component[CoreProps] = props =>
  import props.grid
  import grid.{children, handlers, onLayoutChange, strategy}
  val authored = grid.layout
  val propsLayout = props.layout
  val config = React.useMemo(() => GridSettings(grid.gridConfig), js.Array(grid.gridConfig))
  val drag = React.useMemo(() => DragSettings(grid.dragConfig), js.Array(grid.dragConfig))
  val resize = React.useMemo(() => ResizeSettings(grid.resizeConfig), js.Array(grid.resizeConfig))
  import config.{cols, containerPadding, direction, margin, maxRows, rowHeight}
  val compactor = grid.compactor.getOrElse(Compactors.Default)
  val usesTransforms = strategy.kind == StrategyKind.Transform
  val geometry = Geometry(cols, margin, maxRows, rowHeight, grid.width, containerPadding, direction)

  val js.Tuple2(mounted, setMounted) = React.useState(() => false): @unchecked
  val js.Tuple2(layout, setLayout) =
    React.useState(() => synchronize(propsLayout, children, cols, maxRows, compactor)): @unchecked
  val js.Tuple2(activeDrag, setActiveDrag) = React.useState[js.UndefOr[Placeholder]](() => js.undefined): @unchecked
  val js.Tuple2(resizing, setResizing) = React.useState(() => false): @unchecked
  val oldDragItem = React.useRef[js.UndefOr[LayoutItem]](js.undefined)
  val horizontalBase = React.useRef[js.UndefOr[HorizontalDragBase]](js.undefined)
  val oldResizeItem = React.useRef[js.UndefOr[LayoutItem]](js.undefined)
  val settled = React.useRef[js.UndefOr[SettledStep]](js.undefined)
  val previousLayout = React.useRef(layout)
  val synced = React.useRef(Synced(authored, children, cols, maxRows, compactor))
  val layoutMap = React.useMemo(() => indexById(layout), js.Array(layout))
  val latestLayout = useLatest(layout)
  val horizontalConfig = useLatest((compactor, cols))
  val previousHorizontalConfig = React.useRef((compactor, cols))
  val latestActiveDrag = useLatest(activeDrag)
  val latestMap = useLatest(layoutMap)

  val rules = React.useMemo(
    () => MoveRules(compactor.kind, compactor.preventCollision, compactor.allowOverlap),
    js.Array(compactor.kind, compactor.preventCollision, compactor.allowOverlap)
  )
  React.useEffect(
    () =>
      settled.current = js.undefined
      val (previous, previousCols) = previousHorizontalConfig.current
      if cols != previousCols || !compactor.isSame(previous) then
        horizontalBase.current = js.undefined
        previousHorizontalConfig.current = (compactor, cols)
      js.undefined
    ,
    js.Array(compactor, cols, compactor.preventCollision, rules)
  )
  React.useEffect(
    () =>
      setMounted(_ => true)
      if !isEqualLayout(layout, propsLayout) then onLayoutChange(layout)
      js.undefined
    ,
    js.Array()
  )
  React.useEffect(
    () =>
      if activeDrag.isEmpty then
        val previous = synced.current
        val layoutChanged = !isEqualLayout(authored, previous.authored)
        val boundsChanged = cols != previous.cols || maxRows != previous.maxRows
        val childrenChanged = !isSameChildren(children, previous.children)
        if layoutChanged || boundsChanged || childrenChanged || !compactor.isSame(previous.compactor) then
          val base =
            if layoutChanged then propsLayout
            else if boundsChanged then rebound(layout, propsLayout, children, cols, maxRows)
            else layout
          val next = synchronize(base, children, cols, maxRows, compactor)
          if !isEqualLayout(next, layout) then setLayout(_ => next)
        synced.current = Synced(authored, children, cols, maxRows, compactor)
      js.undefined
    ,
    js.Array(propsLayout, children, cols, maxRows, compactor, activeDrag, layout)
  )
  val notifyLayoutChange = React.useCallback[js.Function1[Layout, Unit]](
    next =>
      if !isSameLayout(next, previousLayout.current) then
        previousLayout.current = next
        onLayoutChange(next)
    ,
    js.Array(onLayoutChange)
  )
  React.useEffect(
    () =>
      if activeDrag.isEmpty then notifyLayoutChange(layout)
      js.undefined
    ,
    js.Array(layout, activeDrag, notifyLayoutChange)
  )
  val containerHeight = React.useMemo(
    () =>
      val rows = bottom(layout)
      s"${rows * rowHeight + (rows - 1) * margin.y + containerPadding.y * 2}px"
    ,
    js.Array(layout, rowHeight, margin, containerPadding)
  )

  def commitGesture(key: String, currentLayout: Layout, step: ResolvedDrag, placeholder: Placeholder): Unit =
    def commit(): Unit =
      latestActiveDrag.current = placeholder
      latestLayout.current = step.compacted
      setLayout(_ => step.compacted)
      setActiveDrag(_ => placeholder)
    if isSamePositions(step.compacted, currentLayout) then
      val isUnchanged = latestActiveDrag.current.exists(_ == placeholder)
      val layout = if isUnchanged then currentLayout else step.compacted
      settled.current = SettledStep(key, layout, step.newLayout, step.moved, placeholder)
      if !isUnchanged then commit()
    else
      settled.current = js.undefined
      commit()
  def itemOf(currentLayout: Layout, i: String): js.UndefOr[LayoutItem] =
    if currentLayout eq layout then latestMap.current.get(i) else currentLayout.byId(i)
  def settledStep(key: String, currentLayout: Layout): js.UndefOr[SettledStep] =
    settled.current.filter(hit => hit.key == key && (hit.layout eq currentLayout))
  def finishGesture(compacted: Layout): Unit =
    settled.current = js.undefined
    latestActiveDrag.current = js.undefined
    setActiveDrag(_ => js.undefined)
    setLayout(_ => compacted)
    notifyLayoutChange(compacted)

  val onGridDragStart = handlers.onDragStart
  val onDragStart = React.useCallback[ItemDragHandler](
    (i, _, _, gesture) =>
      for item <- latestMap.current.get(i) do
        val (currentCompactor, currentCols) = horizontalConfig.current
        val base = HorizontalDragBase.of(latestLayout.current, item, currentCompactor, currentCols)
        settled.current = js.undefined
        oldDragItem.current = item.copy()
        horizontalBase.current = base
        val placeholder = placeholderOf(item)
        latestActiveDrag.current = placeholder
        setActiveDrag(_ => placeholder)
        onGridDragStart(latestLayout.current, item, item, js.undefined, gesture)
    ,
    js.Array(onGridDragStart)
  )
  def resolveDragStep(currentLayout: Layout, item: LayoutItem, x: Double, y: Double): ResolvedDrag =
    val base = horizontalBase.current
    if base.exists(_.covers(currentLayout, item, compactor, cols)) then base.get.resolve(x, y, compactor, cols)
    else
      val newLayout = moveWithoutMutation(currentLayout, item, x, y, rules)
      ResolvedDrag(newLayout, compactor.compact(newLayout, cols), movedItem(currentLayout, newLayout, item))
  val onDrag = useDragEvent { (i, x, y, gesture) =>
    val currentLayout = latestLayout.current
    for oldItem <- oldDragItem.current if oldItem.i == i; item <- itemOf(currentLayout, i) do
      val key = s"$i,$x,$y"
      val hit = settledStep(key, currentLayout)
      if hit.isDefined then
        handlers.onDrag(hit.get.newLayout, oldItem, hit.get.moved, hit.get.placeholder, gesture)
      else
        val step = resolveDragStep(currentLayout, item, x, y)
        val placeholder = placeholderOf(step.compacted.byId(i).getOrElse(item))
        handlers.onDrag(step.newLayout, oldItem, step.moved, placeholder, gesture)
        commitGesture(key, currentLayout, step, placeholder)
  }
  val onDragStop = useDragEvent { (i, x, y, gesture) =>
    val currentLayout = latestLayout.current
    for oldItem <- oldDragItem.current if oldItem.i == i; item <- itemOf(currentLayout, i) do
      val step = resolveDragStep(currentLayout, item, x, y)
      handlers.onDragStop(step.compacted, oldItem, step.moved, js.undefined, gesture)
      oldDragItem.current = js.undefined
      horizontalBase.current = js.undefined
      finishGesture(step.compacted)
  }
  val onGridResizeStart = handlers.onResizeStart
  val onResizeStart = React.useCallback[ItemResizeHandler](
    (i, _, _, gesture, _) =>
      val isGesturing = oldDragItem.current.isDefined || oldResizeItem.current.isDefined
      if !(gesture.event.`type` == "keydown" && isGesturing) then
        for item <- latestMap.current.get(i) do
          settled.current = js.undefined
          oldResizeItem.current = item.copy()
          setResizing(_ => true)
          onGridResizeStart(latestLayout.current, item, item, js.undefined, gesture)
    ,
    js.Array(onGridResizeStart)
  )
  def resolveResizeStep(currentLayout: Layout, item: LayoutItem, size: GridSize, handle: Handle)(
      onMoved: (Layout, LayoutItem, Placeholder) => Unit): js.UndefOr[(ResolvedDrag, Placeholder)] =
    var x = item.x
    var y = item.y
    var w = size.w
    var h = size.h
    // A west or north handle moves the item, but not out of the grid.
    if handle.isWest then
      x += item.w - w
      if x < 0 then
        x = 0
        w = item.w
    if handle.isNorth then
      y += item.h - h
      if y < 0 then
        y = 0
        h = item.h
    val isBlocked = compactor.preventCollision && !compactor.allowOverlap &&
      allCollisions(currentLayout, item.copy(x, y, w, h)).exists(_.i != item.i)
    if isBlocked then
      x = item.x
      y = item.y
      w = item.w
      h = item.h
    for (resizedLayout, copy) <- withLayoutItem(currentLayout, item.i) { found =>
        found.copy(w = w, h = h, y = if handle.isNorth then y else found.y)
      }
    yield
      val shouldMove = (handle.isWest || handle.isNorth) && !isBlocked
      val newLayout = if shouldMove then moveWithoutMutation(resizedLayout, copy, x, y, rules) else resizedLayout
      val moved = movedItem(resizedLayout, newLayout, copy)
      // Read the moved item now: compaction moves the items of its input.
      val placeholder = placeholderOf(moved)
      onMoved(newLayout, moved, placeholder)
      val compacted = compactor.compact(newLayout, cols)
      for resized <- compacted.byId(item.i) if handle.isNorth do resized.y = placeholder.y
      (ResolvedDrag(newLayout, compacted, moved), placeholder)
  val onResize = useResizeEvent { (i, w, h, gesture, handle) =>
    val currentLayout = latestLayout.current
    for oldItem <- oldResizeItem.current if oldItem.i == i do
      val key = s"$i,$w,$h,${handle.code}"
      val hit = settledStep(key, currentLayout)
      if hit.isDefined then
        handlers.onResize(hit.get.newLayout, oldItem, hit.get.moved, hit.get.placeholder, gesture)
      else
        for
          item <- itemOf(currentLayout, i)
          (step, placeholder) <- resolveResizeStep(currentLayout, item, GridSize(w, h), handle) {
            (newLayout, moved, placeholder) => handlers.onResize(newLayout, oldItem, moved, placeholder, gesture)
          }
        do commitGesture(key, currentLayout, step, placeholder)
  }
  val onResizeStop = useResizeEvent { (i, _, _, gesture, _) =>
    for oldItem <- oldResizeItem.current if oldItem.i == i do
      val currentLayout = latestLayout.current
      val compacted = compactor.compact(currentLayout, cols)
      val item = if currentLayout eq layout then latestMap.current.get(i) else compacted.byId(i)
      handlers.onResizeStop(compacted, oldItem, item, js.undefined, gesture)
      oldResizeItem.current = js.undefined
      setResizing(_ => false)
      finishGesture(compacted)
  }

  val itemHandlers = Some(ItemHandlers(onDragStart, onDrag, onDragStop, onResizeStart, onResize, onResizeStop))
  def gridItem(child: Element): Children =
    val key = child.key
    val found = if key == null then js.undefined else layoutMap.get(key)
    if found.isEmpty then null
    else
      val item = found.get
      val isDraggable = item.isDraggable.getOrElse(!item.isStatic && drag.enabled)
      jsx(GridItem, literal(
        geometry = asProp(geometry),
        item = asProp(item),
        x = item.x,
        y = item.y,
        w = item.w,
        h = item.h,
        handlers = asProp(itemHandlers),
        isDraggable = isDraggable,
        isResizable = item.isResizable.getOrElse(!item.isStatic && resize.enabled),
        isBounded = isDraggable && drag.bounded && item.isBounded.getOrElse(true),
        cssTransforms = usesTransforms && mounted,
        strategy = asProp(strategy),
        dragThreshold = drag.threshold,
        resizeHandles = item.resizeHandles.getOrElse(resize.handles),
        constraints = grid.constraints,
        child = child
      ), item.i)
  def placeholderItem(at: Placeholder): Element =
    jsx(GridItem, literal(
      geometry = asProp(geometry),
      item = asProp(LayoutItem(at.i, at.x, at.y, at.w, at.h)),
      x = at.x,
      y = at.y,
      w = at.w,
      h = at.h,
      className = classes("react-grid-placeholder", when(resizing, "placeholder-resizing")),
      handlers = asProp(None),
      isDraggable = false,
      isResizable = false,
      isBounded = false,
      cssTransforms = usesTransforms,
      strategy = asProp(strategy),
      dragThreshold = 0,
      resizeHandles = js.Array(Handle.SE),
      constraints = grid.constraints,
      child = jsx("div", literal())
    ))
  val style = js.Dictionary("height" -> (if grid.autoSize then containerHeight else ""))
  for (name, value) <- grid.style do style(name) = value
  jsxs("div", literal(
    dir = when(direction == Direction.Rtl, "rtl"),
    className = classes("react-grid-layout", grid.className),
    style = style,
    children = js.Array[js.Any](
      React.Children.map(
        children, child => if React.isValidElement(child) then gridItem(child.asInstanceOf[Element]) else null),
      activeDrag.map(placeholderItem)
    )
  ))

val GridLayout: Component[GridLayoutProps] = props =>
  val authored = props.layout
  val cols = props.gridConfig.colsOrDefault
  val maxRows = props.gridConfig.maxRowsOrDefault
  val layout = React.useMemo(() => boundLayout(authored, cols, maxRows), js.Array(authored, cols, maxRows))
  jsx(GridLayoutCore, literal(grid = props, layout = asProp(layout)))
