// utils/general.ts and utils/graph.ts of @xyflow/system.
package reactflow

import scala.scalajs.js

import js.Math.{ceil, max, min}

object Geometry:
  def clamp(value: Double, low: Double, high: Double): Double = min(max(value, low), high)

  def clampPosition(position: XYPosition, extent: CoordinateExtent, dimensions: Dimensions): XYPosition = XYPosition(
    clamp(position.x, extent.min.x, extent.max.x - dimensions.width),
    clamp(position.y, extent.min.y, extent.max.y - dimensions.height)
  )

  def nodeWidth(node: Node): js.UndefOr[Double] =
    val measured = node.measured
    val width = if measured.isDefined then measured.get.width else js.undefined
    if width.isDefined then width else node.width

  def nodeHeight(node: Node): js.UndefOr[Double] =
    val measured = node.measured
    val height = if measured.isDefined then measured.get.height else js.undefined
    if height.isDefined then height else node.height

  def getNodeDimensions(node: Node): Dimensions = Dimensions(nodeWidth(node).getOrElse(0.0), nodeHeight(node).getOrElse(0.0))

  def nodeHasDimensions(node: Node): Boolean = nodeWidth(node).isDefined && nodeHeight(node).isDefined

  def getNodePositionWithOrigin(node: Node, nodeOrigin: XYPosition): XYPosition =
    val dimensions = getNodeDimensions(node)
    val offsetX = dimensions.width * nodeOrigin.x
    val offsetY = dimensions.height * nodeOrigin.y
    XYPosition(node.position.x - offsetX, node.position.y - offsetY)

  def nodeToBox(node: InternalNode): Box =
    val position = node.internals.positionAbsolute
    Box(position.x, position.y, position.x + nodeWidth(node).getOrElse(0.0), position.y + nodeHeight(node).getOrElse(0.0))

  def getBoundsOfBoxes(a: Box, b: Box): Box = Box(min(a.x, b.x), min(a.y, b.y), max(a.x2, b.x2), max(a.y2, b.y2))

  def boxToRect(box: Box): Rect = Rect(box.x, box.y, box.x2 - box.x, box.y2 - box.y)

  def getRectsOverlappingArea(aX: Double, aY: Double, aWidth: Double, aHeight: Double, bX: Double, bY: Double,
      bWidth: Double, bHeight: Double): Double =
    val xOverlap = max(0, min(aX + aWidth, bX + bWidth) - max(aX, bX))
    val yOverlap = max(0, min(aY + aHeight, bY + bHeight) - max(aY, bY))
    ceil(xOverlap * yOverlap)

  def getOverlappingArea(a: Rect, b: Rect): Double =
    getRectsOverlappingArea(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)

  def getNodesInside(nodes: NodeLookup, rect: Rect, transform: Transform, partially: Boolean): js.Array[InternalNode] =
    val paneX = (rect.x - transform.x) / transform.zoom
    val paneY = (rect.y - transform.y) / transform.zoom
    val paneWidth = rect.width / transform.zoom
    val paneHeight = rect.height / transform.zoom
    val visibleNodes = js.Array[InternalNode]()
    nodes.forEach { (node, _) =>
      if !node.hidden.getOrElse(false) then
        val width = nodeWidth(node).getOrElse(0.0)
        val height = nodeHeight(node).getOrElse(0.0)
        val position = node.internals.positionAbsolute
        val overlappingArea =
          getRectsOverlappingArea(paneX, paneY, paneWidth, paneHeight, position.x, position.y, width, height)
        val area = width * height
        val partiallyVisible = partially && overlappingArea > 0
        val forceInitialRender = node.internals.handleBounds.isEmpty
        val isVisible = forceInitialRender || partiallyVisible || overlappingArea >= area
        if isVisible || node.dragging.getOrElse(false) then visibleNodes.push(node)
    }
    visibleNodes
