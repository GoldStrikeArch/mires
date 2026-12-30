// react/components/GridItem.
import kotlin.math.hypot

internal class Gesture(val event: DomEvent, val node: Node)
internal typealias ItemDragHandler = (i: String, x: Double, y: Double, gesture: Gesture) -> Unit
internal typealias ItemResizeHandler = (i: String, w: Double, h: Double, gesture: Gesture, handle: Handle) -> Unit

/** What the grid does with the gestures on its items. */
internal class ItemHandlers(
    val onDragStart: ItemDragHandler,
    val onDrag: ItemDragHandler,
    val onDragStop: ItemDragHandler,
    val onResizeStart: ItemResizeHandler,
    val onResize: ItemResizeHandler,
    val onResizeStop: ItemResizeHandler,
) {
    fun isSame(other: ItemHandlers): Boolean = onDrag === other.onDrag && onDragStop === other.onDragStop &&
        onResize === other.onResize && onResizeStop === other.onResizeStop
}

internal external interface GridItemProps {
    var geometry: Geometry
    /** What the constraints see. It may move after the render, unlike the four numbers below. */
    var item: LayoutItem
    var x: Double
    var y: Double
    var w: Double
    var h: Double
    var className: String?
    /** The placeholder has none. */
    var handlers: ItemHandlers?
    var isDraggable: Boolean
    var isResizable: Boolean
    var isBounded: Boolean
    var cssTransforms: Boolean
    var strategy: PositionStrategy
    var dragThreshold: Double
    var resizeHandles: List<Handle>
    var constraints: List<Constraint>
    var children: ReactElement
}

/** A press that has not moved far enough to be a drag. */
private class PendingDrag(val x: Double, val y: Double) {
    var deltaX = 0.0
    var deltaY = 0.0
}

private val NoRect = Rect(0.0, 0.0, 0.0, 0.0)

/** Writes styles to an element outside React, and clears the properties that earlier ones set. */
private class StylePainter {
    private val painted = LinkedHashSet<String>()

    fun paint(element: Node, style: Style) {
        val target = element.style.asDynamic()
        val source = style.asDynamic()
        for (name in painted) if (source[name] == undefined) target[name] = ""
        for (name in JsObject.keys(style)) {
            painted.add(name)
            target[name] = source[name]
        }
    }
}

private fun keyDelta(key: String, handle: Handle): Cell {
    val across = if (handle.isEast) 1.0 else if (handle.isWest) -1.0 else 0.0
    val down = if (handle.isSouth) 1.0 else if (handle.isNorth) -1.0 else 0.0
    return when (key) {
        "ArrowRight" -> Cell(across, 0.0)
        "ArrowLeft" -> Cell(-across, 0.0)
        "ArrowDown" -> Cell(0.0, down)
        "ArrowUp" -> Cell(0.0, -down)
        else -> Cell(0.0, 0.0)
    }
}

private fun handleProps(handle: Handle, ref: Ref<Node?>, p: GridItemProps, onKeyDown: (DomEvent) -> Unit): Html = props {
    val limits = p.item.limits
    val isVertical = handle == Handle.N || handle == Handle.S
    val isHorizontal = handle == Handle.E || handle == Handle.W
    val maximum = (if (isVertical) limits.maxH else limits.maxW) ?: Double.POSITIVE_INFINITY
    this.ref = ref
    className = "react-resizable-handle react-resizable-handle-${handle.code}"
    tabIndex = 0
    role = "slider"
    val aria = asDynamic()
    aria["aria-label"] = handle.label
    aria["aria-orientation"] = if (isVertical) "vertical" else if (isHorizontal) "horizontal" else undefined
    aria["aria-valuemin"] = (if (isVertical) limits.minH else limits.minW) ?: 1.0
    aria["aria-valuemax"] = if (maximum.isFinite()) maximum else undefined
    aria["aria-valuenow"] = if (isVertical) p.h else p.w
    aria["aria-valuetext"] = "${p.w} by ${p.h}"
    this.onKeyDown = onKeyDown
}

private fun renderGridItem(p: GridItemProps): Any? {
    val geometry = p.geometry
    val item = p.item
    val i = item.i
    val x = p.x
    val y = p.y
    val w = p.w
    val h = p.h
    val handlers = p.handlers
    val strategy = p.strategy
    val limits = item.limits
    val minW = limits.minW ?: 1.0
    val maxW = limits.maxW ?: Double.POSITIVE_INFINITY
    val minH = limits.minH ?: 1.0
    val maxH = limits.maxH ?: Double.POSITIVE_INFINITY

    val (dragging, setDragging) = useValue { false }
    val (resizing, setResizing) = useValue { false }
    val elementRef = useRef<Node?>(null)
    val dragPosition = useRef(Point(0.0, 0.0))
    val resizePosition = useRef(NoRect)
    val painter = useRef<StylePainter?>(null)
    val pending = useRef<PendingDrag?>(null)
    val edgeScroll = useRef<EdgeScroll?>(null)
    val stopEdgeScroll = {
        edgeScroll.current?.stop()
        edgeScroll.current = null
    }
    useEffect({ stopEdgeScroll }, emptyArray<Any>())

    fun contextOf(node: Node?) = ConstraintContext(geometry) { node?.offsetParent?.clientHeight ?: 0.0 }
    fun constrainedCell(at: Point): Cell = p.constraints.applyPosition(item, geometry.cellAt(at, w), contextOf(null))
    fun constrainedSize(size: GridSize, handle: Handle, node: Node): GridSize =
        p.constraints.applySize(item, size, handle, contextOf(node))
    fun paint(rect: Rect) {
        val element = elementRef.current ?: return
        val style = strategy.calcStyle(rect)
        (painter.current ?: StylePainter().also { painter.current = it }).paint(element, style)
    }

    val onDragStart: DragHandler = start@{ event, data ->
        val parentNode = data.node.offsetParent
        if (handlers == null || parentNode == null) return@start
        val scale = strategy.scale
        val parent = parentNode.getBoundingClientRect()
        val rect = data.node.getBoundingClientRect()
        val at = strategy.calcDragPosition?.invoke(
            Point(event.clientX, event.clientY), Point(event.clientX - rect.left, event.clientY - rect.top),
        ) ?: Point(rect.left / scale, rect.top / scale)
        val position = Point(
            at.left - parent.left / scale + parentNode.scrollLeft - parentNode.clientLeft,
            at.top - parent.top / scale + parentNode.scrollTop - parentNode.clientTop,
        )
        dragPosition.current = position
        stopEdgeScroll()
        edgeScroll.current = EdgeScroll(data.node)
        setDragging { true }
        if (p.dragThreshold > 0) {
            pending.current = PendingDrag(event.clientX, event.clientY)
        } else {
            val cell = constrainedCell(position)
            handlers.onDragStart(i, cell.x, cell.y, Gesture(event, data.node))
        }
    }

    /** Follows the pointer by a distance, once the press has become a drag. */
    fun follow(handlers: ItemHandlers, event: DomEvent, node: Node, deltaX: Double, deltaY: Double) {
        edgeScroll.current?.feed(event.clientX, event.clientY)
        var left = dragPosition.current.left + deltaX
        var top = dragPosition.current.top + deltaY
        val parent = if (p.isBounded) node.offsetParent else null
        if (parent != null) {
            top = clamp(top, 0.0, parent.clientHeight - unitsToPixels(h, geometry.rowHeight, geometry.margin.y))
            left = clamp(left, 0.0, geometry.containerWidth - unitsToPixels(w, geometry.columnWidth, geometry.margin.x))
        }
        val position = Point(left, top)
        dragPosition.current = position
        paint(geometry.draggedRect(position, w, h))
        val cell = constrainedCell(position)
        handlers.onDrag(i, cell.x, cell.y, Gesture(event, node))
    }

    val onDrag: DragHandler = drag@{ event, data ->
        if (handlers == null || !dragging) return@drag
        val press = pending.current
        if (press == null) {
            follow(handlers, event, data.node, data.deltaX, data.deltaY)
            return@drag
        }
        press.deltaX += data.deltaX
        press.deltaY += data.deltaY
        if (hypot(event.clientX - press.x, event.clientY - press.y) < p.dragThreshold) return@drag
        pending.current = null
        val rect = geometry.restingRect(x, y, w, h)
        val position = Point(rect.left, rect.top)
        dragPosition.current = position
        val cell = constrainedCell(position)
        handlers.onDragStart(i, cell.x, cell.y, Gesture(event, data.node))
        follow(handlers, event, data.node, press.deltaX, press.deltaY)
    }

    val onDragStop: DragHandler = stop@{ event, data ->
        stopEdgeScroll()
        if (handlers == null || !dragging) return@stop
        val wasPending = pending.current != null
        pending.current = null
        val position = dragPosition.current
        setDragging { false }
        dragPosition.current = Point(0.0, 0.0)
        if (wasPending) return@stop
        val cell = constrainedCell(position)
        handlers.onDragStop(i, cell.x, cell.y, Gesture(event, data.node))
    }

    val isRtl = geometry.direction == Direction.Rtl
    fun logical(handle: Handle) = if (isRtl) handle.mirrored() else handle

    fun resizeHandler(phase: Phase, handler: ItemResizeHandler?): ResizeHandler = resize@{ event, data ->
        when (phase) {
            Phase.Start -> setResizing { true }
            Phase.Resize -> {}
            Phase.Stop -> {
                setResizing { false }
                resizePosition.current = NoRect
            }
        }
        if (handler == null) return@resize
        val resting = geometry.restingRect(x, y, w, h)
        val rect = resizeInDirection(data.handle, resting, data.size, geometry.containerWidth)
        resizePosition.current = rect
        if (phase == Phase.Resize && resizing) paint(roundedRect(rect))
        val handle = logical(data.handle)
        val size = constrainedSize(geometry.sizeOf(rect), handle, data.node)
        handler(i, size.w, size.h, Gesture(event.nativeEvent ?: event, data.node), handle)
    }

    val rect = when {
        dragging && pending.current == null -> geometry.draggedRect(dragPosition.current, w, h)
        resizing -> roundedRect(resizePosition.current)
        else -> geometry.restingRect(x, y, w, h)
    }
    useLayoutEffect({
        val element = elementRef.current
        if (dragging && edgeScroll.current == null && element != null) edgeScroll.current = EdgeScroll(element)
        undefined
    }, arrayOf(dragging))
    // Rendering has caught up with the painted style.
    useLayoutEffect({
        val element = elementRef.current
        val used = painter.current
        if (used != null && element != null) {
            painter.current = null
            used.paint(element, strategy.calcStyle(rect))
        }
        undefined
    })
    val colWidth = geometry.columnWidth
    fun extentOf(w: Double, h: Double) = Extent(
        unitsToPixels(w, colWidth, geometry.margin.x), unitsToPixels(h, geometry.rowHeight, geometry.margin.y),
    )
    val minConstraints = useMemo({ extentOf(minW, minH) }, arrayOf(minW, minH, colWidth, geometry.rowHeight, geometry.margin))
    val maxConstraints = useMemo({ extentOf(maxW, maxH) }, arrayOf(maxW, maxH, colWidth, geometry.rowHeight, geometry.margin))

    val draggableOpts = useMemo({ DraggableOpts(disabled = !p.isResizable) }, arrayOf(p.isResizable))

    fun resizeByKey(event: DomEvent, side: Handle) {
        if (!p.isResizable || resizing || dragging) return
        if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return
        val delta = keyDelta(event.key, side)
        if (delta.x == 0.0 && delta.y == 0.0) return
        event.preventDefault()
        event.stopPropagation()
        val node = event.currentTarget
        val handle = logical(side)
        val wanted = GridSize(clamp(w + delta.x, minW, maxW), clamp(h + delta.y, minH, maxH))
        val size = constrainedSize(wanted, handle, elementRef.current ?: node)
        if (size.w == w && size.h == h || handlers == null) return
        val gesture = Gesture(event.nativeEvent ?: event, node)
        handlers.onResizeStart(i, w, h, gesture, handle)
        handlers.onResize(i, size.w, size.h, gesture, handle)
        handlers.onResizeStop(i, size.w, size.h, gesture, handle)
    }
    val renderHandle = { handle: Handle, ref: Ref<Node?> ->
        jsx("span", handleProps(handle, ref, p) { event -> resizeByKey(event, handle) })
    }

    val child = Children.only(p.children)
    return jsx(DraggableCore, props<DraggableCoreProps> {
        disabled = !p.isDraggable
        onStart = onDragStart
        this.onDrag = onDrag
        onStop = onDragStop
        cancel = ".react-resizable-handle"
        scale = strategy.scale
        nodeRef = elementRef
        children = jsx(Resizable, props<ResizableProps> {
            this.draggableOpts = draggableOpts
            className = if (p.isResizable) null else "react-resizable-hide"
            width = rect.width
            height = rect.height
            this.minConstraints = minConstraints
            this.maxConstraints = maxConstraints
            onResizeStart = resizeHandler(Phase.Start, handlers?.onResizeStart)
            onResize = resizeHandler(Phase.Resize, handlers?.onResize)
            onResizeStop = resizeHandler(Phase.Stop, handlers?.onResizeStop)
            transformScale = strategy.scale
            resizeHandles = if (isRtl) p.resizeHandles.map { it.mirrored() } else p.resizeHandles
            handle = if (p.isResizable) renderHandle else null
            children = cloneElement(child, props<Html> {
                ref = elementRef
                className = classes(
                    "react-grid-item",
                    child.props.className,
                    p.className,
                    if (item.isStatic) "static" else null,
                    if (resizing) "resizing" else null,
                    if (p.isDraggable) "react-draggable" else null,
                    if (dragging) "react-draggable-dragging" else null,
                    if (p.cssTransforms) "cssTransforms" else null,
                )
                style = JsObject.assign(props<Style> {}, child.props.style, strategy.calcStyle(rect))
            })
        })
    })
}

private fun isSameItem(a: GridItemProps, b: GridItemProps): Boolean {
    val handlers = a.handlers
    val others = b.handlers
    val isSameHandlers = if (handlers == null || others == null) handlers === others else handlers.isSame(others)
    return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h && a.item.limits == b.item.limits &&
        a.geometry.isSame(b.geometry) && a.children === b.children && a.strategy.scale == b.strategy.scale &&
        a.isDraggable == b.isDraggable && a.isResizable == b.isResizable && a.isBounded == b.isBounded &&
        a.cssTransforms == b.cssTransforms && isSameHandlers
}

internal val GridItem = memo(::renderGridItem, ::isSameItem)
