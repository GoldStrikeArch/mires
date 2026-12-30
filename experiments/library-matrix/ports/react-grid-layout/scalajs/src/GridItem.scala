// react/components/GridItem.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

import JsxRuntime.jsx

final class Gesture(val event: DomEvent, val node: DomNode)
type ItemDragHandler = js.Function4[String, Double, Double, Gesture, Unit]
type ItemResizeHandler = js.Function5[String, Double, Double, Gesture, Handle, Unit]

/** What the grid does with the gestures on its items. */
final class ItemHandlers(
    val onDragStart: ItemDragHandler,
    val onDrag: ItemDragHandler,
    val onDragStop: ItemDragHandler,
    val onResizeStart: ItemResizeHandler,
    val onResize: ItemResizeHandler,
    val onResizeStop: ItemResizeHandler
):
  def isSame(other: ItemHandlers): Boolean =
    (onDrag eq other.onDrag) && (onDragStop eq other.onDragStop) &&
      (onResize eq other.onResize) && (onResizeStop eq other.onResizeStop)

trait GridItemProps extends js.Object:
  val geometry: Geometry
  /** What the constraints see. It may move after the render, unlike the four numbers below. */
  val item: LayoutItem
  val x: Double
  val y: Double
  val w: Double
  val h: Double
  val className: js.UndefOr[String]
  /** The placeholder has none. */
  val handlers: Option[ItemHandlers]
  val isDraggable: Boolean
  val isResizable: Boolean
  val isBounded: Boolean
  val cssTransforms: Boolean
  val strategy: PositionStrategy
  val dragThreshold: Double
  val resizeHandles: js.Array[Handle]
  val constraints: js.Array[Constraint]
  val child: Element

/** A press that has not moved far enough to be a drag. */
private final class PendingDrag(val x: Double, val y: Double):
  var deltaX = 0.0
  var deltaY = 0.0

/** Writes styles to an element outside React, and clears the properties that earlier ones set. */
private final class StylePainter:
  private val painted = JsSet[String]()

  def paint(element: DomNode, style: Style): Unit =
    val target = element.style.asInstanceOf[Style]
    painted.forEach(name => if !style.contains(name) then target(name) = "")
    for (name, value) <- style do
      painted.add(name)
      target(name) = value

private val NoRect = Rect(0, 0, 0, 0)

private def keyDelta(key: String, handle: Handle): Cell =
  val across = if handle.isEast then 1 else if handle.isWest then -1 else 0
  val down = if handle.isSouth then 1 else if handle.isNorth then -1 else 0
  key match
    case "ArrowRight" => Cell(across, 0)
    case "ArrowLeft"  => Cell(-across, 0)
    case "ArrowDown"  => Cell(0, down)
    case "ArrowUp"    => Cell(0, -down)
    case _            => Cell(0, 0)

private def handleElement(handle: Handle, ref: Ref[DomNode | Null], props: GridItemProps, onKeyDown: Listener): Element =
  val limits = props.item.limits
  val isVertical = handle == Handle.N || handle == Handle.S
  val isHorizontal = handle == Handle.E || handle == Handle.W
  val maximum = (if isVertical then limits.maxH else limits.maxW).filter(_.isFinite)
  jsx("span", literal(
    ref = ref,
    className = s"react-resizable-handle react-resizable-handle-${handle.code}",
    tabIndex = 0,
    role = "slider",
    `aria-label` = handle.label,
    `aria-orientation` = if isVertical then "vertical" else if isHorizontal then "horizontal" else js.undefined,
    `aria-valuemin` = (if isVertical then limits.minH else limits.minW).getOrElse(1.0),
    `aria-valuemax` = maximum,
    `aria-valuenow` = if isVertical then props.h else props.w,
    `aria-valuetext` = s"${props.w} by ${props.h}",
    onKeyDown = onKeyDown
  ))

private val renderGridItem: Component[GridItemProps] = props =>
  import props.{geometry, handlers, h, isDraggable, isResizable, item, strategy, w, x, y}
  val i = item.i
  val minW = item.limits.minW.getOrElse(1.0)
  val maxW = item.limits.maxW.getOrElse(Infinity)
  val minH = item.limits.minH.getOrElse(1.0)
  val maxH = item.limits.maxH.getOrElse(Infinity)

  val js.Tuple2(dragging, setDragging) = React.useState(() => false): @unchecked
  val js.Tuple2(resizing, setResizing) = React.useState(() => false): @unchecked
  val elementRef = React.useRef[DomNode | Null](null)
  val dragPosition = React.useRef(Point(0, 0))
  val resizePosition = React.useRef(NoRect)
  val painter = React.useRef[Option[StylePainter]](None)
  val pending = React.useRef[Option[PendingDrag]](None)
  val edgeScroll = React.useRef[Option[EdgeScroll]](None)
  val stopEdgeScroll: js.Function0[Unit] = () =>
    edgeScroll.current.foreach(_.stop())
    edgeScroll.current = None
  React.useEffect(() => stopEdgeScroll, js.Array())

  def element: Option[DomNode] = Option(elementRef.current).map(_.nn)
  def contextOf(node: DomNode | Null) = ConstraintContext(
    geometry,
    () => Option(node).flatMap(node => Option(node.nn.offsetParent)).fold(0.0)(_.nn.clientHeight)
  )
  def constrainedCell(at: Point): Cell = props.constraints.applyPosition(item, geometry.cellAt(at, w), contextOf(null))
  def constrainedSize(size: GridSize, handle: Handle, node: DomNode): GridSize =
    props.constraints.applySize(item, size, handle, contextOf(node))
  def paint(rect: Rect): Unit =
    for element <- element do
      val style = strategy.calcStyle(rect)
      if painter.current.isEmpty then painter.current = Some(StylePainter())
      painter.current.foreach(_.paint(element, style))

  val onDragStart: DragHandler = (event, data) =>
    for handlers <- handlers; parentNode <- Option(data.node.offsetParent).map(_.nn) do
      val scale = strategy.scale
      val parent = parentNode.getBoundingClientRect()
      val rect = data.node.getBoundingClientRect()
      val at = strategy.calcDragPosition match
        case Some(calc) =>
          calc(Point(event.clientX, event.clientY), Point(event.clientX - rect.left, event.clientY - rect.top))
        case None => Point(rect.left / scale, rect.top / scale)
      val position = Point(
        at.left - parent.left / scale + parentNode.scrollLeft - parentNode.clientLeft,
        at.top - parent.top / scale + parentNode.scrollTop - parentNode.clientTop
      )
      dragPosition.current = position
      stopEdgeScroll()
      edgeScroll.current = Some(EdgeScroll(data.node))
      setDragging(_ => true)
      if props.dragThreshold > 0 then pending.current = Some(PendingDrag(event.clientX, event.clientY))
      else
        val cell = constrainedCell(position)
        handlers.onDragStart(i, cell.x, cell.y, Gesture(event, data.node))

  /** Follows the pointer by a distance, once the press has become a drag. */
  def follow(handlers: ItemHandlers, event: DomEvent, node: DomNode, deltaX: Double, deltaY: Double): Unit =
    edgeScroll.current.foreach(_.feed(event.clientX, event.clientY))
    val left = dragPosition.current.left + deltaX
    val top = dragPosition.current.top + deltaY
    val parent = node.offsetParent
    val position =
      if !props.isBounded || parent == null then Point(left, top)
      else
        val height = unitsToPixels(h, geometry.rowHeight, geometry.margin.y)
        val width = unitsToPixels(w, geometry.colWidth, geometry.margin.x)
        Point(clamp(left, 0, geometry.containerWidth - width), clamp(top, 0, parent.clientHeight - height))
    dragPosition.current = position
    paint(geometry.draggedRect(position, w, h))
    val cell = constrainedCell(position)
    handlers.onDrag(i, cell.x, cell.y, Gesture(event, node))

  val onDrag: DragHandler = (event, data) =>
    for handlers <- handlers if dragging do
      pending.current match
        case None => follow(handlers, event, data.node, data.deltaX, data.deltaY)
        case Some(press) =>
          press.deltaX += data.deltaX
          press.deltaY += data.deltaY
          if math.hypot(event.clientX - press.x, event.clientY - press.y) >= props.dragThreshold then
            pending.current = None
            val rect = geometry.restingRect(x, y, w, h)
            val position = Point(rect.left, rect.top)
            dragPosition.current = position
            val cell = constrainedCell(position)
            handlers.onDragStart(i, cell.x, cell.y, Gesture(event, data.node))
            follow(handlers, event, data.node, press.deltaX, press.deltaY)

  val onDragStop: DragHandler = (event, data) =>
    stopEdgeScroll()
    for handlers <- handlers if dragging do
      val wasPending = pending.current.isDefined
      pending.current = None
      val position = dragPosition.current
      setDragging(_ => false)
      dragPosition.current = Point(0, 0)
      if !wasPending then
        val cell = constrainedCell(position)
        handlers.onDragStop(i, cell.x, cell.y, Gesture(event, data.node))

  val isRtl = geometry.direction == Direction.Rtl
  def logical(handle: Handle): Handle = if isRtl then handle.mirrored else handle

  def resizeHandler(phase: Phase, handler: ItemHandlers => ItemResizeHandler): ResizeHandler = (event, data) =>
    phase match
      case Phase.Start  => setResizing(_ => true)
      case Phase.Resize =>
      case Phase.Stop =>
        setResizing(_ => false)
        resizePosition.current = NoRect
    for handlers <- handlers do
      val resting = geometry.restingRect(x, y, w, h)
      val rect = resizeInDirection(data.handle, resting, data.size, geometry.containerWidth)
      resizePosition.current = rect
      if phase == Phase.Resize && resizing then paint(roundedRect(rect))
      val handle = logical(data.handle)
      val size = constrainedSize(geometry.sizeOf(rect), handle, data.node)
      handler(handlers)(i, size.w, size.h, Gesture(event.nativeEvent.getOrElse(event), data.node), handle)

  val rect =
    if dragging && pending.current.isEmpty then geometry.draggedRect(dragPosition.current, w, h)
    else if resizing then roundedRect(resizePosition.current)
    else geometry.restingRect(x, y, w, h)
  React.useLayoutEffect(
    () =>
      if dragging && edgeScroll.current.isEmpty then edgeScroll.current = element.map(EdgeScroll(_))
      js.undefined
    ,
    js.Array(dragging)
  )
  // Rendering has caught up with the painted style.
  React.useLayoutEffect { () =>
    for used <- painter.current; element <- element do
      painter.current = None
      used.paint(element, strategy.calcStyle(rect))
    js.undefined
  }
  val colWidth = geometry.colWidth
  def extentOf(w: Double, h: Double) = Extent(
    unitsToPixels(w, colWidth, geometry.margin.x), unitsToPixels(h, geometry.rowHeight, geometry.margin.y))
  val minConstraints =
    React.useMemo(() => extentOf(minW, minH), js.Array(minW, minH, colWidth, geometry.rowHeight, geometry.margin))
  val maxConstraints =
    React.useMemo(() => extentOf(maxW, maxH), js.Array(maxW, maxH, colWidth, geometry.rowHeight, geometry.margin))

  val draggableOpts = React.useMemo(() => DraggableOpts(disabled = !isResizable), js.Array(isResizable))

  def resizeByKey(event: DomEvent, side: Handle): Unit =
    val isPlain = !event.defaultPrevented && !event.ctrlKey && !event.metaKey && !event.altKey
    val delta = keyDelta(event.key, side)
    if isResizable && !resizing && !dragging && isPlain && (delta.x != 0 || delta.y != 0) then
      event.preventDefault()
      event.stopPropagation()
      val node = event.currentTarget
      val handle = logical(side)
      val wanted = GridSize(clamp(w + delta.x, minW, maxW), clamp(h + delta.y, minH, maxH))
      val size = constrainedSize(wanted, handle, element.getOrElse(node))
      if size.w != w || size.h != h then
        for handlers <- handlers do
          val gesture = Gesture(event.nativeEvent.getOrElse(event), node)
          handlers.onResizeStart(i, w, h, gesture, handle)
          handlers.onResize(i, size.w, size.h, gesture, handle)
          handlers.onResizeStop(i, size.w, size.h, gesture, handle)
  def renderHandle(handle: Handle, ref: Ref[DomNode | Null]): Element =
    handleElement(handle, ref, props, resizeByKey(_, handle))

  val child = React.Children.only(props.child)
  val content = React.cloneElement(child, literal(
    ref = elementRef,
    className = classes(
      "react-grid-item",
      child.props.className,
      props.className,
      when(item.isStatic, "static"),
      when(resizing, "resizing"),
      when(isDraggable, "react-draggable"),
      when(dragging, "react-draggable-dragging"),
      when(props.cssTransforms, "cssTransforms")
    ),
    style = js.Object.assign(js.Object(), child.props.style.orNull.asInstanceOf[js.Object], strategy.calcStyle(rect).asInstanceOf[js.Object])
  ))
  jsx(DraggableCore, literal(
    disabled = !isDraggable,
    onStart = onDragStart,
    onDrag = onDrag,
    onStop = onDragStop,
    cancel = ".react-resizable-handle",
    scale = strategy.scale,
    nodeRef = elementRef,
    child = jsx(Resizable, literal(
      draggableOpts = asProp(draggableOpts),
      className = when(!isResizable, "react-resizable-hide"),
      width = rect.width,
      height = rect.height,
      minConstraints = asProp(minConstraints),
      maxConstraints = asProp(maxConstraints),
      onResizeStart = resizeHandler(Phase.Start, _.onResizeStart),
      onResize = resizeHandler(Phase.Resize, _.onResize),
      onResizeStop = resizeHandler(Phase.Stop, _.onResizeStop),
      transformScale = strategy.scale,
      resizeHandles = if isRtl then props.resizeHandles.map(_.mirrored) else props.resizeHandles,
      renderHandle = asProp(Option.when(isResizable)(renderHandle)),
      child = content
    ))
  ))

val GridItem: Component[GridItemProps] = React.memo(
  renderGridItem,
  (a, b) =>
    a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h && a.item.limits == b.item.limits &&
      a.geometry.isSame(b.geometry) && (a.child eq b.child) && a.strategy.scale == b.strategy.scale &&
      a.isDraggable == b.isDraggable && a.isResizable == b.isResizable && a.isBounded == b.isBounded &&
      a.cssTransforms == b.cssTransforms &&
      a.handlers.isDefined == b.handlers.isDefined && a.handlers.forall(it => b.handlers.exists(it.isSame))
)
