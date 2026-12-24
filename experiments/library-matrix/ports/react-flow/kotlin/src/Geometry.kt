// utils/general.ts and utils/graph.ts of @xyflow/system.
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

internal fun clamp(value: Double, low: Double, high: Double): Double = min(max(value, low), high)

internal fun clampPosition(position: XYPosition, extent: CoordinateExtent, dimensions: Dimensions) = XYPosition(
    clamp(position.x, extent.min.x, extent.max.x - dimensions.width),
    clamp(position.y, extent.min.y, extent.max.y - dimensions.height),
)

internal fun nodeWidth(node: FlowNode): Double? = node.measured?.width ?: node.width

internal fun nodeHeight(node: FlowNode): Double? = node.measured?.height ?: node.height

internal fun getNodeDimensions(node: FlowNode) = Dimensions(nodeWidth(node) ?: 0.0, nodeHeight(node) ?: 0.0)

internal fun nodeHasDimensions(node: FlowNode): Boolean = nodeWidth(node) != null && nodeHeight(node) != null

internal fun getNodePositionWithOrigin(node: FlowNode, nodeOrigin: XYPosition): XYPosition {
    val dimensions = getNodeDimensions(node)
    val offsetX = dimensions.width * nodeOrigin.x
    val offsetY = dimensions.height * nodeOrigin.y
    return XYPosition(node.position.x - offsetX, node.position.y - offsetY)
}

internal fun nodeToBox(node: InternalNode): Box {
    val position = node.internals.positionAbsolute
    return Box(
        position.x, position.y, position.x + (nodeWidth(node) ?: 0.0), position.y + (nodeHeight(node) ?: 0.0),
    )
}

internal fun getBoundsOfBoxes(a: Box, b: Box) = Box(min(a.x, b.x), min(a.y, b.y), max(a.x2, b.x2), max(a.y2, b.y2))

internal fun boxToRect(box: Box) = Rect(box.x, box.y, box.x2 - box.x, box.y2 - box.y)

internal fun getRectsOverlappingArea(
    aX: Double, aY: Double, aWidth: Double, aHeight: Double, bX: Double, bY: Double, bWidth: Double, bHeight: Double,
): Double {
    val xOverlap = max(0.0, min(aX + aWidth, bX + bWidth) - max(aX, bX))
    val yOverlap = max(0.0, min(aY + aHeight, bY + bHeight) - max(aY, bY))
    return ceil(xOverlap * yOverlap)
}

internal fun getOverlappingArea(a: Rect, b: Rect): Double =
    getRectsOverlappingArea(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)

internal fun getNodesInside(
    nodes: NodeLookup, rect: Rect, transform: Transform, partially: Boolean,
): ArrayList<InternalNode> {
    val paneX = (rect.x - transform.x) / transform.zoom
    val paneY = (rect.y - transform.y) / transform.zoom
    val paneWidth = rect.width / transform.zoom
    val paneHeight = rect.height / transform.zoom
    val visibleNodes = ArrayList<InternalNode>()
    for (node in nodes.values) {
        if (node.hidden == true) continue
        val width = nodeWidth(node) ?: 0.0
        val height = nodeHeight(node) ?: 0.0
        val position = node.internals.positionAbsolute
        val overlappingArea =
            getRectsOverlappingArea(paneX, paneY, paneWidth, paneHeight, position.x, position.y, width, height)
        val area = width * height
        val partiallyVisible = partially && overlappingArea > 0
        val forceInitialRender = node.internals.handleBounds == null
        val isVisible = forceInitialRender || partiallyVisible || overlappingArea >= area
        if (isVisible || node.dragging == true) visibleNodes.add(node)
    }
    return visibleNodes
}
