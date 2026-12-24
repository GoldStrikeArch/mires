// utils/edges/{positions,bezier-edge,general}.ts of @xyflow/system.
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

internal class EdgePosition(
    val sourceX: Double, val sourceY: Double, val targetX: Double, val targetY: Double, val sourcePosition: Position,
    val targetPosition: Position,
)

/** A bezier path with the position of its label. */
internal class BezierPath(
    val path: String, val labelX: Double, val labelY: Double, val offsetX: Double, val offsetY: Double,
)

private fun isSet(width: Double?): Boolean = width != null && width != 0.0

private fun isNodeInitialized(node: InternalNode): Boolean =
    (node.internals.handleBounds != null || (node.handles != null && node.handles.size > 0)) &&
        (isSet(node.measured?.width) || isSet(node.width))

private fun getHandle(bounds: List<HandleBounds>, handleId: String?): HandleBounds? =
    if (handleId == null) bounds.firstOrNull() else bounds.find { it.id == handleId }

private fun getHandlePosition(node: InternalNode, handle: HandleBounds): XYPosition {
    val x = handle.x + node.internals.positionAbsolute.x
    val y = handle.y + node.internals.positionAbsolute.y
    val width = handle.width
    val height = handle.height
    return when (handle.position) {
        Position.Top -> XYPosition(x + width / 2, y)
        Position.Right -> XYPosition(x + width, y + height / 2)
        Position.Bottom -> XYPosition(x + width / 2, y + height)
        Position.Left -> XYPosition(x, y + height / 2)
    }
}

internal fun getEdgePosition(
    sourceNode: InternalNode, targetNode: InternalNode, sourceHandleId: String?, targetHandleId: String?,
    connectionMode: ConnectionMode,
): EdgePosition? {
    if (!isNodeInitialized(sourceNode) || !isNodeInitialized(targetNode)) return null
    val sourceBounds = sourceNode.internals.handleBounds
    val targetBounds = targetNode.internals.handleBounds
    val sources: List<HandleBounds> = sourceBounds?.source ?: ArrayList()
    val targets: List<HandleBounds> = targetBounds?.target ?: ArrayList()
    val sourceHandle = getHandle(sources, sourceHandleId)
    val targetHandle = getHandle(
        if (connectionMode === ConnectionMode.Strict) targets else targets + (targetBounds?.source ?: ArrayList()),
        targetHandleId,
    )
    if (sourceHandle == null || targetHandle == null) return null
    val source = getHandlePosition(sourceNode, sourceHandle)
    val target = getHandlePosition(targetNode, targetHandle)
    return EdgePosition(source.x, source.y, target.x, target.y, sourceHandle.position, targetHandle.position)
}

private fun calculateControlOffset(distance: Double, curvature: Double): Double =
    if (distance >= 0) 0.5 * distance else curvature * 25 * sqrt(-distance)

private fun getControlWithCurvature(
    position: Position, x1: Double, y1: Double, x2: Double, y2: Double, c: Double,
): XYPosition = when (position) {
    Position.Left -> XYPosition(x1 - calculateControlOffset(x1 - x2, c), y1)
    Position.Right -> XYPosition(x1 + calculateControlOffset(x2 - x1, c), y1)
    Position.Top -> XYPosition(x1, y1 - calculateControlOffset(y1 - y2, c))
    Position.Bottom -> XYPosition(x1, y1 + calculateControlOffset(y2 - y1, c))
}

internal fun getBezierPath(
    sourceX: Double, sourceY: Double, sourcePosition: Position, targetX: Double, targetY: Double,
    targetPosition: Position, curvature: Double = 0.25,
): BezierPath {
    val source = getControlWithCurvature(sourcePosition, sourceX, sourceY, targetX, targetY, curvature)
    val target = getControlWithCurvature(targetPosition, targetX, targetY, sourceX, sourceY, curvature)
    // getBezierEdgeCenter
    val centerX = sourceX * 0.125 + source.x * 0.375 + target.x * 0.375 + targetX * 0.125
    val centerY = sourceY * 0.125 + source.y * 0.375 + target.y * 0.375 + targetY * 0.125
    return BezierPath(
        "M$sourceX,$sourceY C${source.x},${source.y} ${target.x},${target.y} $targetX,$targetY",
        centerX, centerY, abs(centerX - sourceX), abs(centerY - sourceY),
    )
}

internal fun getElevatedEdgeZIndex(
    sourceNode: InternalNode, targetNode: InternalNode, selected: Boolean, zIndex: Double, elevateOnSelect: Boolean,
    zIndexMode: ZIndexMode,
): Double {
    if (zIndexMode === ZIndexMode.Manual) return zIndex
    val edgeZ = if (elevateOnSelect && selected) zIndex + 1000 else zIndex
    val nodeZ = max(
        if (sourceNode.parentId != null || (elevateOnSelect && sourceNode.selected == true)) sourceNode.internals.z else 0.0,
        if (targetNode.parentId != null || (elevateOnSelect && targetNode.selected == true)) targetNode.internals.z else 0.0,
    )
    return edgeZ + nodeZ
}

internal fun isEdgeVisible(
    sourceNode: InternalNode, targetNode: InternalNode, width: Double, height: Double, transform: Transform,
): Boolean {
    val edgeBox = getBoundsOfBoxes(nodeToBox(sourceNode), nodeToBox(targetNode))
    if (edgeBox.x == edgeBox.x2) edgeBox.x2 += 1
    if (edgeBox.y == edgeBox.y2) edgeBox.y2 += 1
    val viewRect = Rect(
        -transform.x / transform.zoom, -transform.y / transform.zoom, width / transform.zoom, height / transform.zoom,
    )
    return getOverlappingArea(viewRect, boxToRect(edgeBox)) > 0
}
