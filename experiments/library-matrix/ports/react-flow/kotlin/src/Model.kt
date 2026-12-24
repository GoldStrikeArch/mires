// The records of @xyflow/system. Absent optional fields are null.

internal enum class Position(val value: String) { Left("left"), Top("top"), Right("right"), Bottom("bottom") }

internal enum class HandleType(val value: String) { Source("source"), Target("target") }

internal enum class ConnectionMode { Strict, Loose }

internal enum class ZIndexMode { Basic, Auto, Manual }

internal class XYPosition(val x: Double, val y: Double)
internal class Dimensions(val width: Double, val height: Double)
internal class Measured(val width: Double?, val height: Double?)
internal class Rect(val x: Double, val y: Double, val width: Double, val height: Double)
internal class Box(val x: Double, val y: Double, var x2: Double, var y2: Double)
internal class Transform(val x: Double, val y: Double, val zoom: Double)
internal class CoordinateExtent(val min: XYPosition, val max: XYPosition)

internal class NodeData(val label: String)

/** A handle as the user gives it. */
internal class NodeHandle(
    val id: String?, val type: HandleType, val position: Position, val x: Double, val y: Double, val width: Double?,
    val height: Double?,
)

internal class HandleBounds(
    val id: String?, val width: Double, val height: Double, val nodeId: String, val x: Double, val y: Double,
    val position: Position, val type: HandleType,
)

internal class NodeHandleBounds(val source: ArrayList<HandleBounds>, val target: ArrayList<HandleBounds>)

/** What nodes and edges have in common. Fields that a change can set are mutable; only `applyTo` sets them, on a copy. */
internal abstract class FlowElement(val id: String, var selected: Boolean?)

internal open class FlowNode(
    id: String,
    var position: XYPosition,
    var data: NodeData,
    val width: Double?,
    val height: Double?,
    val handles: Array<NodeHandle>?,
    val measured: Measured? = null,
    selected: Boolean? = null,
    var dragging: Boolean? = null,
    val draggable: Boolean? = null,
    val selectable: Boolean? = null,
    val connectable: Boolean? = null,
    val focusable: Boolean? = null,
    val hidden: Boolean? = null,
    val parentId: String? = null,
    val zIndex: Double? = null,
) : FlowElement(id, selected) {
    fun copy() = FlowNode(
        id, position, data, width, height, handles, measured, selected, dragging, draggable, selectable, connectable,
        focusable, hidden, parentId, zIndex,
    )
}

internal class Internals(
    val positionAbsolute: XYPosition, val handleBounds: NodeHandleBounds?, val z: Double, val userNode: FlowNode,
    val isParent: Boolean,
)

/** The store's node: all fields of the user's node, its measured size and what the store derives. */
internal class InternalNode(node: FlowNode, measured: Measured?, val internals: Internals) : FlowNode(
    node.id, node.position, node.data, node.width, node.height, node.handles, measured, node.selected, node.dragging,
    node.draggable, node.selectable, node.connectable, node.focusable, node.hidden, node.parentId, node.zIndex,
)

internal class FlowEdge(
    id: String,
    val source: String,
    val target: String,
    val sourceHandle: String? = null,
    val targetHandle: String? = null,
    selected: Boolean? = null,
    val selectable: Boolean? = null,
    val focusable: Boolean? = null,
    val zIndex: Double? = null,
    val interactionWidth: Double? = null,
) : FlowElement(id, selected) {
    fun copy() = FlowEdge(
        id, source, target, sourceHandle, targetHandle, selected, selectable, focusable, zIndex, interactionWidth,
    )
}

internal class Connection(
    val edgeId: String, val source: String, val target: String, val sourceHandle: String?, val targetHandle: String?,
)

internal typealias NodeLookup = LinkedHashMap<String, InternalNode>
internal typealias ParentLookup = LinkedHashMap<String, LinkedHashMap<String, InternalNode>>
internal typealias EdgeLookup = LinkedHashMap<String, FlowEdge>
internal typealias ConnectionLookup = LinkedHashMap<String, LinkedHashMap<String, Connection>>

/** The map with string keys that keeps insertion order, copied from another one if given. */
internal fun <V> stringMap(from: Map<String, V>? = null): LinkedHashMap<String, V> {
    val map = linkedStringMapOf<V>()
    if (from != null) map.putAll(from)
    return map
}
