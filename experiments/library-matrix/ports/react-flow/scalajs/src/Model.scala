// The records of @xyflow/system. Absent optional fields are js.undefined.
package reactflow

import scala.scalajs.js

enum Position(val name: String):
  case Left extends Position("left")
  case Top extends Position("top")
  case Right extends Position("right")
  case Bottom extends Position("bottom")

enum HandleType(val name: String):
  case Source extends HandleType("source")
  case Target extends HandleType("target")

enum ConnectionMode:
  case Strict, Loose

enum ZIndexMode:
  case Basic, Auto, Manual

final class XYPosition(val x: Double, val y: Double)
final class Dimensions(val width: Double, val height: Double)
final class Measured(val width: js.UndefOr[Double], val height: js.UndefOr[Double])
final class Rect(val x: Double, val y: Double, val width: Double, val height: Double)
final class Box(val x: Double, val y: Double, var x2: Double, var y2: Double)
final class Transform(val x: Double, val y: Double, val zoom: Double)
final class CoordinateExtent(val min: XYPosition, val max: XYPosition)

final class NodeData(val label: String)

/** A handle as the user gives it. */
final class NodeHandle(
    val id: js.UndefOr[String], val kind: HandleType, val position: Position, val x: Double, val y: Double,
    val width: js.UndefOr[Double], val height: js.UndefOr[Double])

final class HandleBounds(
    val id: js.UndefOr[String], val width: Double, val height: Double, val nodeId: String, val x: Double,
    val y: Double, val position: Position, val kind: HandleType)

final class NodeHandleBounds(val source: js.Array[HandleBounds], val target: js.Array[HandleBounds])

/** What nodes and edges have in common. Fields that a change can set are mutable; only `applyTo` sets
  * them, on a copy. (Subclasses name their parameters differently: a parameter of the same name would
  * hide the field and keep the first value.) */
abstract class FlowElement(val id: String, var selected: js.UndefOr[Boolean])

class Node(
    nodeId: String,
    var position: XYPosition,
    var data: NodeData,
    val width: js.UndefOr[Double],
    val height: js.UndefOr[Double],
    val handles: js.UndefOr[js.Array[NodeHandle]],
    val measured: js.UndefOr[Measured] = js.undefined,
    isSelected: js.UndefOr[Boolean] = js.undefined,
    var dragging: js.UndefOr[Boolean] = js.undefined,
    val draggable: js.UndefOr[Boolean] = js.undefined,
    val selectable: js.UndefOr[Boolean] = js.undefined,
    val connectable: js.UndefOr[Boolean] = js.undefined,
    val focusable: js.UndefOr[Boolean] = js.undefined,
    val hidden: js.UndefOr[Boolean] = js.undefined,
    val parentId: js.UndefOr[String] = js.undefined,
    val zIndex: js.UndefOr[Double] = js.undefined,
) extends FlowElement(nodeId, isSelected):
  def copy(): Node = Node(id, position, data, width, height, handles, measured, selected, dragging, draggable,
    selectable, connectable, focusable, hidden, parentId, zIndex)

final class Internals(
    val positionAbsolute: XYPosition, val handleBounds: js.UndefOr[NodeHandleBounds], val z: Double,
    val userNode: Node, val isParent: Boolean)

/** The store's node: all fields of the user's node, its measured size and what the store derives. */
final class InternalNode(node: Node, measured: Measured, val internals: Internals)
    extends Node(node.id, node.position, node.data, node.width, node.height, node.handles, measured, node.selected,
      node.dragging, node.draggable, node.selectable, node.connectable, node.focusable, node.hidden, node.parentId,
      node.zIndex)

final class Edge(
    edgeId: String,
    val source: String,
    val target: String,
    val sourceHandle: js.UndefOr[String] = js.undefined,
    val targetHandle: js.UndefOr[String] = js.undefined,
    isSelected: js.UndefOr[Boolean] = js.undefined,
    val selectable: js.UndefOr[Boolean] = js.undefined,
    val focusable: js.UndefOr[Boolean] = js.undefined,
    val zIndex: js.UndefOr[Double] = js.undefined,
    val interactionWidth: js.UndefOr[Double] = js.undefined,
) extends FlowElement(edgeId, isSelected):
  def copy(): Edge = Edge(id, source, target, sourceHandle, targetHandle, selected, selectable, focusable, zIndex,
    interactionWidth)

final class Connection(
    val edgeId: String, val source: String, val target: String, val sourceHandle: js.UndefOr[String],
    val targetHandle: js.UndefOr[String])

type NodeLookup = StringMap[InternalNode]
type ParentLookup = StringMap[StringMap[InternalNode]]
type EdgeLookup = StringMap[Edge]
type ConnectionLookup = StringMap[StringMap[Connection]]
