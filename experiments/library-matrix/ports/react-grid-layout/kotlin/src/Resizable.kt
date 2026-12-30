// react-resizable's Resizable: handles on a child, each one a DraggableCore.
import kotlin.math.max
import kotlin.math.min

internal enum class Phase { Start, Resize, Stop }
internal class ResizeData(val node: Node, val size: Extent, val handle: Handle)
internal typealias ResizeHandler = (event: DomEvent, data: ResizeData) -> Unit

/** What every handle's DraggableCore gets. */
internal class DraggableOpts(val disabled: Boolean)

internal external interface ResizableProps {
    var draggableOpts: DraggableOpts
    var className: String?
    var width: Double
    var height: Double
    var minConstraints: Extent
    var maxConstraints: Extent
    var onResizeStart: ResizeHandler
    var onResize: ResizeHandler
    var onResizeStop: ResizeHandler
    var transformScale: Double
    var resizeHandles: List<Handle>
    var handle: ((handle: Handle, ref: Ref<Node?>) -> ReactElement)?
    /** The enclosing DraggableCore gives its child the mouse handlers. */
    var onMouseDown: ((DomEvent) -> Unit)?
    var onMouseUp: ((DomEvent) -> Unit)?
    var children: ReactElement
}

private class Resizing(var props: ResizableProps) {
    private val refs = HashMap<Handle, Ref<Node?>>()
    private val handlers = HashMap<String, DragHandler>()
    private var handleRect: DomRect? = null
    private var size: Extent? = null

    // What the constraints have held back so far.
    private var slackW = 0.0
    private var slackH = 0.0

    fun reset() {
        handleRect = null
        size = null
        slackW = 0.0
        slackH = 0.0
    }

    private fun constrained(width: Double, height: Double): Extent {
        val fitW = min(props.maxConstraints.width, max(props.minConstraints.width, width + slackW))
        val fitH = min(props.maxConstraints.height, max(props.minConstraints.height, height + slackH))
        slackW += width - fitW
        slackH += height - fitH
        return Extent(fitW, fitH)
    }

    private fun resize(phase: Phase, handle: Handle, event: DomEvent, data: DragData) {
        if (phase == Phase.Start) reset()
        var deltaX = data.deltaX
        var deltaY = data.deltaY
        if (handle.isWest || handle.isNorth) {
            // These handles move with the item's edge.
            val rect = data.node.getBoundingClientRect()
            handleRect?.let {
                if (handle.isWest) deltaX += rect.left - it.left
                if (handle.isNorth) deltaY += rect.top - it.top
            }
            handleRect = rect
        }
        if (handle.isWest) deltaX = -deltaX
        if (handle.isNorth) deltaY = -deltaY
        val changesWidth = handle != Handle.N && handle != Handle.S
        val changesHeight = handle != Handle.E && handle != Handle.W
        val base = size ?: Extent(props.width, props.height)
        val next = constrained(
            base.width + if (changesWidth) deltaX / props.transformScale else 0.0,
            base.height + if (changesHeight) deltaY / props.transformScale else 0.0,
        )
        when (phase) {
            Phase.Start -> {
                size = next
                props.onResizeStart(event, ResizeData(data.node, next, handle))
            }
            Phase.Resize -> {
                size = next
                if (next.width != base.width || next.height != base.height) {
                    props.onResize(event, ResizeData(data.node, next, handle))
                }
            }
            Phase.Stop -> {
                props.onResizeStop(event, ResizeData(data.node, size ?: next, handle))
                reset()
            }
        }
    }

    private fun handlerOf(phase: Phase, handle: Handle): DragHandler =
        handlers.getOrPut("$phase:${handle.code}") { { event, data -> resize(phase, handle, event, data) } }

    fun handleElement(axis: Handle): ReactElement {
        val ref = refs.getOrPut(axis) { createRef() }
        return jsx(DraggableCore, props<DraggableCoreProps> {
            disabled = props.draggableOpts.disabled
            scale = 1.0
            nodeRef = ref
            onStop = handlerOf(Phase.Stop, axis)
            onStart = handlerOf(Phase.Start, axis)
            onDrag = handlerOf(Phase.Resize, axis)
            children = props.handle?.invoke(axis, ref) ?: jsx("span", props<Html> {
                className = "react-resizable-handle react-resizable-handle-${axis.code}"
                this.ref = ref
            })
        }, "resizableHandle-${axis.code}")
    }
}

internal val Resizable: (ResizableProps) -> Any? = { props ->
    val self = useState { Resizing(props) }[0].unsafeCast<Resizing>()
    self.props = props
    useLayoutEffect({ self::reset }, emptyArray<Any>())
    val child = props.children
    val handles = props.resizeHandles.map(self::handleElement).toTypedArray<Any?>()
    cloneElement(child, props<Html> {
        onMouseDown = props.onMouseDown
        onMouseUp = props.onMouseUp
        className = classes(child.props.className, props.className, "react-resizable")
        children = child.props.children?.let { Children.toArray(it) + handles } ?: handles
    })
}
