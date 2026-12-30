// react-draggable's DraggableCore, for the mouse.

internal class DragData(val node: Node, val deltaX: Double, val deltaY: Double)
internal typealias DragHandler = (event: DomEvent, data: DragData) -> Unit

internal external interface DraggableCoreProps {
    var disabled: Boolean
    var onStart: DragHandler
    var onDrag: DragHandler
    var onStop: DragHandler
    var cancel: String?
    var scale: Double
    var nodeRef: Ref<Node?>
    /** The handlers of an enclosing DraggableCore are not passed on. */
    var children: ReactElement
}

private tailrec fun Node.matchesUpTo(selector: String, base: Node): Boolean {
    if (matches(selector)) return true
    if (this === base) return false
    return (parentElement ?: return false).matchesUpTo(selector, base)
}

/** The class component's instance: it lives as long as the component and sees the latest props. */
private class Dragging(var props: DraggableCoreProps) {
    var isMounted = false
    private var isDragging = false
    private var last: Point? = null

    val onMouseDown: (DomEvent) -> Unit = down@{ event ->
        if (event.button != 0 || event.ctrlKey) return@down
        val node = props.nodeRef.current!!
        val cancel = props.cancel
        if (props.disabled || cancel != null && event.target.matchesUpTo(cancel, node)) return@down
        val point = pointOf(event, node)
        props.onStart(event, dataAt(point, node))
        if (!isMounted) return@down
        isDragging = true
        last = point
        document.addEventListener("mousemove", onMouseMove, true)
        document.addEventListener("mouseup", onMouseUp, true)
    }

    private val onMouseMove: (DomEvent) -> Unit = { event ->
        val node = props.nodeRef.current!!
        val point = pointOf(event, node)
        props.onDrag(event, dataAt(point, node))
        if (isMounted) last = point else onMouseUp(event)
    }

    val onMouseUp: (DomEvent) -> Unit = up@{ event ->
        if (!isDragging) return@up
        val node = props.nodeRef.current!!
        props.onStop(event, dataAt(pointOf(event, node), node))
        if (!isMounted) return@up
        unbind()
        isDragging = false
        last = null
    }

    fun unbind() {
        document.removeEventListener("mousemove", onMouseMove, true)
        document.removeEventListener("mouseup", onMouseUp, true)
    }

    private fun dataAt(point: Point, node: Node): DragData {
        val last = last ?: point
        return DragData(node, point.left - last.left, point.top - last.top)
    }

    private fun pointOf(event: DomEvent, node: Node): Point {
        val parent = node.offsetParent ?: document.body
        val rect = if (parent === document.body) null else parent.getBoundingClientRect()
        return Point(
            (event.clientX + parent.scrollLeft - (rect?.left ?: 0.0)) / props.scale,
            (event.clientY + parent.scrollTop - (rect?.top ?: 0.0)) / props.scale,
        )
    }
}

internal val DraggableCore: (DraggableCoreProps) -> Any? = { props ->
    val self = useState { Dragging(props) }[0].unsafeCast<Dragging>()
    self.props = props
    useLayoutEffect({
        self.isMounted = true
        return@useLayoutEffect {
            self.isMounted = false
            self.unbind()
        }
    }, emptyArray<Any>())
    cloneElement(Children.only(props.children), props<Html> {
        onMouseDown = self.onMouseDown
        onMouseUp = self.onMouseUp
    })
}
