// utils/edges/{positions,bezier-edge,general}.ts of @xyflow/system.
package reactflow

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

final class EdgePosition(
    val sourceX: Double, val sourceY: Double, val targetX: Double, val targetY: Double, val sourcePosition: Position,
    val targetPosition: Position)

/** A bezier path with the position of its label. */
final class BezierPath(val path: String, val labelX: Double, val labelY: Double, val offsetX: Double, val offsetY: Double)

object Edges:
  private def isSet(width: js.UndefOr[Double]): Boolean = width.getOrElse(0.0) != 0

  private def isNodeInitialized(node: InternalNode): Boolean =
    (node.internals.handleBounds.isDefined || (node.handles.isDefined && node.handles.get.length > 0)) &&
      ((node.measured.isDefined && isSet(node.measured.get.width)) || isSet(node.width))

  private def getHandle(bounds: js.Array[HandleBounds], handleId: js.UndefOr[String]): js.UndefOr[HandleBounds] =
    if handleId.isEmpty then (if bounds.length > 0 then bounds(0) else js.undefined)
    else bounds.find(_.id == handleId).orUndefined

  private def getHandlePosition(node: InternalNode, handle: HandleBounds): XYPosition =
    val x = handle.x + node.internals.positionAbsolute.x
    val y = handle.y + node.internals.positionAbsolute.y
    val width = handle.width
    val height = handle.height
    handle.position match
      case Position.Top    => XYPosition(x + width / 2, y)
      case Position.Right  => XYPosition(x + width, y + height / 2)
      case Position.Bottom => XYPosition(x + width / 2, y + height)
      case Position.Left   => XYPosition(x, y + height / 2)

  def getEdgePosition(sourceNode: InternalNode, targetNode: InternalNode, sourceHandleId: js.UndefOr[String],
      targetHandleId: js.UndefOr[String], connectionMode: ConnectionMode): js.UndefOr[EdgePosition] =
    if !isNodeInitialized(sourceNode) || !isNodeInitialized(targetNode) then js.undefined
    else
      val sourceBounds = sourceNode.internals.handleBounds
      val targetBounds = targetNode.internals.handleBounds
      val sources = if sourceBounds.isDefined then sourceBounds.get.source else js.Array[HandleBounds]()
      val targets = if targetBounds.isDefined then targetBounds.get.target else js.Array[HandleBounds]()
      val sourceHandle = getHandle(sources, sourceHandleId)
      val targetHandle = getHandle(
        if (connectionMode eq ConnectionMode.Strict) || targetBounds.isEmpty then targets
        else targets.concat(targetBounds.get.source),
        targetHandleId
      )
      if sourceHandle.isEmpty || targetHandle.isEmpty then js.undefined
      else
        val source = getHandlePosition(sourceNode, sourceHandle.get)
        val target = getHandlePosition(targetNode, targetHandle.get)
        EdgePosition(source.x, source.y, target.x, target.y, sourceHandle.get.position, targetHandle.get.position)

  private def calculateControlOffset(distance: Double, curvature: Double): Double =
    if distance >= 0 then 0.5 * distance else curvature * 25 * js.Math.sqrt(-distance)

  private def getControlWithCurvature(position: Position, x1: Double, y1: Double, x2: Double, y2: Double,
      c: Double): XYPosition =
    position match
      case Position.Left   => XYPosition(x1 - calculateControlOffset(x1 - x2, c), y1)
      case Position.Right  => XYPosition(x1 + calculateControlOffset(x2 - x1, c), y1)
      case Position.Top    => XYPosition(x1, y1 - calculateControlOffset(y1 - y2, c))
      case Position.Bottom => XYPosition(x1, y1 + calculateControlOffset(y2 - y1, c))

  def getBezierPath(sourceX: Double, sourceY: Double, sourcePosition: Position, targetX: Double, targetY: Double,
      targetPosition: Position, curvature: Double = 0.25): BezierPath =
    val source = getControlWithCurvature(sourcePosition, sourceX, sourceY, targetX, targetY, curvature)
    val target = getControlWithCurvature(targetPosition, targetX, targetY, sourceX, sourceY, curvature)
    // getBezierEdgeCenter
    val centerX = sourceX * 0.125 + source.x * 0.375 + target.x * 0.375 + targetX * 0.125
    val centerY = sourceY * 0.125 + source.y * 0.375 + target.y * 0.375 + targetY * 0.125
    BezierPath(
      s"M$sourceX,$sourceY C${source.x},${source.y} ${target.x},${target.y} $targetX,$targetY",
      centerX, centerY, js.Math.abs(centerX - sourceX), js.Math.abs(centerY - sourceY)
    )

  def getElevatedEdgeZIndex(sourceNode: InternalNode, targetNode: InternalNode, selected: Boolean, zIndex: Double,
      elevateOnSelect: Boolean, zIndexMode: ZIndexMode): Double =
    if zIndexMode eq ZIndexMode.Manual then zIndex
    else
      def nodeZ(node: InternalNode): Double =
        if node.parentId.isDefined || (elevateOnSelect && node.selected.getOrElse(false)) then node.internals.z else 0
      val edgeZ = if elevateOnSelect && selected then zIndex + 1000 else zIndex
      edgeZ + js.Math.max(nodeZ(sourceNode), nodeZ(targetNode))

  def isEdgeVisible(sourceNode: InternalNode, targetNode: InternalNode, width: Double, height: Double,
      transform: Transform): Boolean =
    val edgeBox = Geometry.getBoundsOfBoxes(Geometry.nodeToBox(sourceNode), Geometry.nodeToBox(targetNode))
    if edgeBox.x == edgeBox.x2 then edgeBox.x2 += 1
    if edgeBox.y == edgeBox.y2 then edgeBox.y2 += 1
    val viewRect =
      Rect(-transform.x / transform.zoom, -transform.y / transform.zoom, width / transform.zoom, height / transform.zoom)
    Geometry.getOverlappingArea(viewRect, Geometry.boxToRect(edgeBox)) > 0
