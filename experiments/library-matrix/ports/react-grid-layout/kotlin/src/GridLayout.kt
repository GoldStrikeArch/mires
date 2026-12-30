// react/components/GridLayout.

// What the application sets. The grid completes it with the defaults.
internal data class GridConfig(
    val cols: Double? = null,
    val rowHeight: Double? = null,
    val margin: Spacing? = null,
    val containerPadding: Spacing? = null,
    val maxRows: Double? = null,
    val direction: Direction? = null,
)

internal class DragConfig(val enabled: Boolean? = null, val bounded: Boolean? = null, val threshold: Double? = null)
internal class ResizeConfig(val enabled: Boolean? = null, val handles: List<Handle>? = null)

private const val DefaultCols = 12.0
private const val DefaultMaxRows = Double.POSITIVE_INFINITY

private class GridSettings(config: GridConfig) {
    val cols = config.cols ?: DefaultCols
    val rowHeight = config.rowHeight ?: 150.0
    val margin = config.margin ?: Spacing(10.0, 10.0)
    val containerPadding = config.containerPadding ?: margin
    val maxRows = config.maxRows ?: DefaultMaxRows
    val direction = config.direction ?: Direction.Ltr
}

private class DragSettings(config: DragConfig) {
    val enabled = config.enabled ?: true
    val bounded = config.bounded ?: false
    val threshold = config.threshold ?: 3.0
}

private class ResizeSettings(config: ResizeConfig) {
    val enabled = config.enabled ?: true
    val handles = config.handles ?: listOf(Handle.SE)
}

internal typealias GridGestureHandler = (
    layout: Layout, before: LayoutItem?, after: LayoutItem?, placeholder: Placeholder?, gesture: Gesture,
) -> Unit

/** The application's gesture callbacks. */
internal class GridHandlers(
    val onDragStart: GridGestureHandler,
    val onDrag: GridGestureHandler,
    val onDragStop: GridGestureHandler,
    val onResizeStart: GridGestureHandler,
    val onResize: GridGestureHandler,
    val onResizeStop: GridGestureHandler,
)

internal external interface GridLayoutProps {
    var width: Double
    var layout: Layout
    var gridConfig: GridConfig
    var dragConfig: DragConfig
    var resizeConfig: ResizeConfig
    var strategy: PositionStrategy
    var constraints: List<Constraint>
    var compactor: Compactor?
    var autoSize: Boolean
    var className: String?
    var style: Style
    var onLayoutChange: (Layout) -> Unit
    var handlers: GridHandlers
    var children: Any?
}

private external interface CoreProps {
    var grid: GridLayoutProps
    /** The application's layout within the bounds of the grid; `grid.layout` is the one it passed. */
    var layout: Layout
}

/** The last step of a gesture that left the layout as it was, for pointer moves within one cell. */
private class SettledStep(
    val key: String, val layout: Layout, val newLayout: Layout, val moved: LayoutItem, val placeholder: Placeholder,
)

/** What the layout was last synchronised with. */
private class Synced(
    val authored: Layout, val children: Any?, val cols: Double, val maxRows: Double, val compactor: Compactor,
)

private fun placeholderOf(item: LayoutItem) = Placeholder(item.i, item.x, item.y, item.w, item.h)
private fun movedItem(before: Layout, after: Layout, item: LayoutItem) = after.getOrNull(before.indexOfSame(item)) ?: item

/** A handler that stays the same function and runs the one of the latest render. */
private fun useDragEvent(handler: ItemDragHandler): ItemDragHandler {
    val latest = useLatest(handler)
    return useCallback({ i, x, y, gesture -> latest.current(i, x, y, gesture) }, emptyArray<Any>())
}

private fun useResizeEvent(handler: ItemResizeHandler): ItemResizeHandler {
    val latest = useLatest(handler)
    return useCallback({ i, w, h, gesture, handle -> latest.current(i, w, h, gesture, handle) }, emptyArray<Any>())
}

private val GridLayoutCore: (CoreProps) -> Any? = { p ->
    val grid = p.grid
    val authored = grid.layout
    val propsLayout = p.layout
    val children = grid.children
    val onLayoutChange = grid.onLayoutChange
    val config = useMemo({ GridSettings(grid.gridConfig) }, arrayOf(grid.gridConfig))
    val drag = useMemo({ DragSettings(grid.dragConfig) }, arrayOf(grid.dragConfig))
    val resize = useMemo({ ResizeSettings(grid.resizeConfig) }, arrayOf(grid.resizeConfig))
    val cols = config.cols
    val maxRows = config.maxRows
    val compactor = grid.compactor ?: DefaultCompactor
    val usesTransforms = grid.strategy.type == StrategyType.Transform
    val geometry = Geometry(
        cols, config.margin, maxRows, config.rowHeight, grid.width, config.containerPadding, config.direction,
    )

    val (mounted, setMounted) = useValue { false }
    val (layout, setLayout) = useValue { synchronize(propsLayout, children, cols, maxRows, compactor) }
    val (activeDrag, setActiveDrag) = useValue<Placeholder?> { null }
    val (resizing, setResizing) = useValue { false }
    val oldDragItem = useRef<LayoutItem?>(null)
    val horizontalBase = useRef<HorizontalDragBase?>(null)
    val oldResizeItem = useRef<LayoutItem?>(null)
    val settled = useRef<SettledStep?>(null)
    val previousLayout = useRef(layout)
    val synced = useRef(Synced(authored, children, cols, maxRows, compactor))
    val layoutMap = useMemo({ indexById(layout) }, arrayOf(layout))
    val latestLayout = useLatest(layout)
    val horizontalConfig = useLatest(compactor to cols)
    val previousHorizontalConfig = useRef(compactor to cols)
    val latestActiveDrag = useLatest(activeDrag)
    val latestMap = useLatest(layoutMap)

    val rules = useMemo(
        { MoveRules(compactor.type, compactor.preventCollision, compactor.allowOverlap) },
        arrayOf(compactor.type, compactor.preventCollision, compactor.allowOverlap),
    )
    useEffect({
        settled.current = null
        val (previous, previousCols) = previousHorizontalConfig.current
        if (cols != previousCols || !compactor.isSame(previous)) {
            horizontalBase.current = null
            previousHorizontalConfig.current = compactor to cols
        }
        undefined
    }, arrayOf(compactor, cols, compactor.preventCollision, rules))
    useEffect({
        setMounted { true }
        if (!isEqualLayout(layout, propsLayout)) onLayoutChange(layout)
        undefined
    }, emptyArray<Any>())
    useEffect({
        if (activeDrag == null) {
            val previous = synced.current
            val layoutChanged = !isEqualLayout(authored, previous.authored)
            val boundsChanged = cols != previous.cols || maxRows != previous.maxRows
            val childrenChanged = !isSameChildren(children, previous.children)
            if (layoutChanged || boundsChanged || childrenChanged || !compactor.isSame(previous.compactor)) {
                val base = when {
                    layoutChanged -> propsLayout
                    boundsChanged -> rebound(layout, propsLayout, children, cols, maxRows)
                    else -> layout
                }
                val next = synchronize(base, children, cols, maxRows, compactor)
                if (!isEqualLayout(next, layout)) setLayout { next }
            }
            synced.current = Synced(authored, children, cols, maxRows, compactor)
        }
        undefined
    }, arrayOf(propsLayout, children, cols, maxRows, compactor, activeDrag, layout))
    val notifyLayoutChange = useCallback({ next: Layout ->
        if (!isSameLayout(next, previousLayout.current)) {
            previousLayout.current = next
            onLayoutChange(next)
        }
    }, arrayOf(onLayoutChange))
    useEffect({
        if (activeDrag == null) notifyLayoutChange(layout)
        undefined
    }, arrayOf(layout, activeDrag, notifyLayoutChange))
    val containerHeight = useMemo({
        val rows = bottom(layout)
        "${rows * config.rowHeight + (rows - 1) * config.margin.y + config.containerPadding.y * 2}px"
    }, arrayOf(layout, config.rowHeight, config.margin, config.containerPadding))

    fun commitGesture(
        key: String, currentLayout: Layout, compacted: Layout, newLayout: Layout, moved: LayoutItem, placeholder: Placeholder,
    ) {
        if (isSamePositions(compacted, currentLayout)) {
            val isUnchanged = latestActiveDrag.current == placeholder
            val layout = if (isUnchanged) currentLayout else compacted
            settled.current = SettledStep(key, layout, newLayout, moved, placeholder)
            if (isUnchanged) return
        } else {
            settled.current = null
        }
        latestActiveDrag.current = placeholder
        latestLayout.current = compacted
        setLayout { compacted }
        setActiveDrag { placeholder }
    }
    fun itemOf(currentLayout: Layout, i: String): LayoutItem? =
        if (currentLayout === layout) latestMap.current[i] else currentLayout.byId(i)
    fun settledStep(key: String, currentLayout: Layout): SettledStep? =
        settled.current?.takeIf { it.key == key && it.layout === currentLayout }

    val onGridDragStart = grid.handlers.onDragStart
    val onDragStart: ItemDragHandler = useCallback(start@{ i, _, _, gesture ->
        val item = latestMap.current[i] ?: return@start
        val (currentCompactor, currentCols) = horizontalConfig.current
        val base = HorizontalDragBase.of(latestLayout.current, item, currentCompactor, currentCols)
        settled.current = null
        oldDragItem.current = item.copy()
        horizontalBase.current = base
        val placeholder = placeholderOf(item)
        latestActiveDrag.current = placeholder
        setActiveDrag { placeholder }
        onGridDragStart(latestLayout.current, item, item, null, gesture)
    }, arrayOf(onGridDragStart))
    fun resolveDragStep(currentLayout: Layout, item: LayoutItem, x: Double, y: Double): ResolvedDrag {
        val base = horizontalBase.current
        if (base != null && base.covers(currentLayout, item, compactor, cols)) return base.resolve(x, y, compactor, cols)
        val newLayout = moveWithoutMutation(currentLayout, item, x, y, rules)
        val compacted = compactor.compact(newLayout, cols)
        return ResolvedDrag(newLayout, compacted, movedItem(currentLayout, newLayout, item))
    }
    val onDrag = useDragEvent drag@{ i, x, y, gesture ->
        val oldItem = oldDragItem.current?.takeIf { it.i == i } ?: return@drag
        val currentLayout = latestLayout.current
        val item = itemOf(currentLayout, i) ?: return@drag
        val key = "$i,$x,$y"
        val hit = settledStep(key, currentLayout)
        if (hit != null) {
            grid.handlers.onDrag(hit.newLayout, oldItem, hit.moved, hit.placeholder, gesture)
            return@drag
        }
        val step = resolveDragStep(currentLayout, item, x, y)
        val placeholder = placeholderOf(step.compacted.byId(i) ?: item)
        grid.handlers.onDrag(step.newLayout, oldItem, step.moved, placeholder, gesture)
        commitGesture(key, currentLayout, step.compacted, step.newLayout, step.moved, placeholder)
    }
    val onDragStop = useDragEvent stop@{ i, x, y, gesture ->
        val oldItem = oldDragItem.current?.takeIf { it.i == i } ?: return@stop
        val currentLayout = latestLayout.current
        val item = itemOf(currentLayout, i) ?: return@stop
        val step = resolveDragStep(currentLayout, item, x, y)
        grid.handlers.onDragStop(step.compacted, oldItem, step.moved, null, gesture)
        settled.current = null
        oldDragItem.current = null
        horizontalBase.current = null
        latestActiveDrag.current = null
        setActiveDrag { null }
        setLayout { step.compacted }
        notifyLayoutChange(step.compacted)
    }
    val onGridResizeStart = grid.handlers.onResizeStart
    val onResizeStart: ItemResizeHandler = useCallback(start@{ i, _, _, gesture, _ ->
        val isGesturing = oldDragItem.current != null || oldResizeItem.current != null
        if (gesture.event.type == "keydown" && isGesturing) return@start
        val item = latestMap.current[i] ?: return@start
        settled.current = null
        oldResizeItem.current = item.copy()
        setResizing { true }
        onGridResizeStart(latestLayout.current, item, item, null, gesture)
    }, arrayOf(onGridResizeStart))
    val onResize = useResizeEvent resize@{ i, newW, newH, gesture, handle ->
        val oldItem = oldResizeItem.current?.takeIf { it.i == i } ?: return@resize
        val currentLayout = latestLayout.current
        val key = "$i,$newW,$newH,${handle.code}"
        val hit = settledStep(key, currentLayout)
        if (hit != null) {
            grid.handlers.onResize(hit.newLayout, oldItem, hit.moved, hit.placeholder, gesture)
            return@resize
        }
        val item = itemOf(currentLayout, i) ?: return@resize
        var x = item.x
        var y = item.y
        var w = newW
        var h = newH
        // A west or north handle moves the item, but not out of the grid.
        if (handle.isWest) {
            x += item.w - w
            if (x < 0) {
                x = 0.0
                w = item.w
            }
        }
        if (handle.isNorth) {
            y += item.h - h
            if (y < 0) {
                y = 0.0
                h = item.h
            }
        }
        val isBlocked = compactor.preventCollision && !compactor.allowOverlap &&
            allCollisions(currentLayout, item.copy(x, y, w, h)).any { it.i != i }
        if (isBlocked) {
            x = item.x
            y = item.y
            w = item.w
            h = item.h
        }
        val (resizedLayout, copy) = withLayoutItem(currentLayout, i) {
            it.copy(w = w, h = h, y = if (handle.isNorth) y else it.y)
        } ?: return@resize
        val shouldMove = (handle.isWest || handle.isNorth) && !isBlocked
        val newLayout = if (shouldMove) moveWithoutMutation(resizedLayout, copy, x, y, rules) else resizedLayout
        val moved = movedItem(resizedLayout, newLayout, copy)
        // Read the moved item now: compaction moves the items of its input.
        val placeholder = placeholderOf(moved)
        grid.handlers.onResize(newLayout, oldItem, moved, placeholder, gesture)
        val compacted = compactor.compact(newLayout, cols)
        val resized = compacted.byId(i)
        if (resized != null && handle.isNorth) resized.y = placeholder.y
        commitGesture(key, currentLayout, compacted, newLayout, moved, placeholder)
    }
    val onResizeStop = useResizeEvent stop@{ i, _, _, gesture, _ ->
        val oldItem = oldResizeItem.current?.takeIf { it.i == i } ?: return@stop
        val currentLayout = latestLayout.current
        val compacted = compactor.compact(currentLayout, cols)
        val item = if (currentLayout === layout) latestMap.current[i] else compacted.byId(i)
        grid.handlers.onResizeStop(compacted, oldItem, item, null, gesture)
        settled.current = null
        oldResizeItem.current = null
        latestActiveDrag.current = null
        setActiveDrag { null }
        setResizing { false }
        setLayout { compacted }
        notifyLayoutChange(compacted)
    }

    val handlers = ItemHandlers(onDragStart, onDrag, onDragStop, onResizeStart, onResize, onResizeStop)
    fun gridItem(child: ReactElement): ReactElement? {
        val item = child.key?.let { layoutMap[it] } ?: return null
        val canDrag = item.isDraggable ?: (!item.isStatic && drag.enabled)
        return jsx(GridItem, props<GridItemProps> {
            this.geometry = geometry
            this.item = item
            x = item.x
            y = item.y
            w = item.w
            h = item.h
            this.handlers = handlers
            isDraggable = canDrag
            isResizable = item.isResizable ?: (!item.isStatic && resize.enabled)
            isBounded = canDrag && drag.bounded && item.isBounded != false
            cssTransforms = usesTransforms && mounted
            strategy = grid.strategy
            dragThreshold = drag.threshold
            resizeHandles = item.resizeHandles ?: resize.handles
            constraints = grid.constraints
            this.children = child
        }, item.i)
    }
    fun placeholderItem(at: Placeholder) = jsx(GridItem, props<GridItemProps> {
        this.geometry = geometry
        item = LayoutItem(at.i, at.x, at.y, at.w, at.h)
        x = at.x
        y = at.y
        w = at.w
        h = at.h
        className = classes("react-grid-placeholder", if (resizing) "placeholder-resizing" else null)
        this.handlers = null
        isDraggable = false
        isResizable = false
        isBounded = false
        cssTransforms = usesTransforms
        strategy = grid.strategy
        dragThreshold = 0.0
        resizeHandles = listOf(Handle.SE)
        constraints = grid.constraints
        this.children = jsx("div", props<Html> {})
    })
    jsxs("div", props<Html> {
        dir = if (config.direction == Direction.Rtl) "rtl" else undefined
        className = classes("react-grid-layout", grid.className)
        style = JsObject.assign(props<Style> { height = if (grid.autoSize) containerHeight else "" }, grid.style)
        this.children = arrayOf(
            Children.map(children) { child -> if (isValidElement(child)) gridItem(child.unsafeCast<ReactElement>()) else null },
            activeDrag?.let(::placeholderItem),
        )
    })
}

internal val GridLayout: (GridLayoutProps) -> Any? = { p ->
    val authored = p.layout
    val cols = p.gridConfig.cols ?: DefaultCols
    val maxRows = p.gridConfig.maxRows ?: DefaultMaxRows
    val layout = useMemo({ boundLayout(authored, cols, maxRows) }, arrayOf(authored, cols, maxRows))
    jsx(GridLayoutCore, props<CoreProps> {
        grid = p
        this.layout = layout
    })
}
