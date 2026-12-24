// The records that the layout reads and writes. They are mutable and shared by reference between
// the layout graph and the graphs derived from it. A js.UndefOr number may be absent, and a null
// reference stands for an absent field.
package dagre

import scala.scalajs.js

/** Directions, label positions and kinds of dummy nodes are strings, as in the original. */
object RankDir:
  final val TB = "TB"
  final val BT = "BT"
  final val LR = "LR"
  final val RL = "RL"

object LabelPos:
  final val L = "l"
  final val C = "c"
  final val R = "r"

object Dummy:
  final val Edge = "edge"
  final val Border = "border"
  final val EdgeLabel = "edge-label"
  final val EdgeProxy = "edge-proxy"
  final val SelfEdge = "selfedge"
  final val Root = "root"

object BorderType:
  final val Left = "borderLeft"
  final val Right = "borderRight"

object RankAlign:
  final val Top = "top"
  final val Center = "center"
  final val Bottom = "bottom"

/** The four alignments of the coordinate assignment, in the order in which it makes them. */
object Align:
  final val None = -1
  final val UL = 0
  final val UR = 1
  final val DL = 2
  final val DR = 3

final class Point(var x: Double, var y: Double)

final class SelfEdge(val e: Edge, val label: EdgeLabel)

final class NodeLabel(
    var width: Double = 0,
    var height: Double = 0,
    var rank: js.UndefOr[Int] = js.undefined,
    var order: Int = 0,
    /** The edge that a dummy node stands for, and its label. */
    val edgeObj: Edge = null,
    val edgeLabel: EdgeLabel = null
):
  var x: js.UndefOr[Double] = js.undefined
  var y: js.UndefOr[Double] = js.undefined
  var dummy: String = null
  var borderType: String = null
  var labelpos: String = null
  var selfEdges: js.Array[SelfEdge] = null

  /** The first border node and rank of a cluster; a flat graph has none. */
  var borderTop: String = null
  var minRank: js.UndefOr[Int] = js.undefined

final class EdgeLabel(
    var minlen: Int = 1,
    var weight: Double = 1,
    var width: Double = 0,
    var height: Double = 0,
    val labeloffset: Double = 10,
    val labelpos: String = LabelPos.R
):
  var labelRank: js.UndefOr[Int] = js.undefined
  var points: js.Array[Point] = null
  var x: js.UndefOr[Double] = js.undefined
  var y: js.UndefOr[Double] = js.undefined
  var reversed = false
  var forwardName: String = null

  /** Set on the edges between the borders of a cluster and its nodes. */
  var nestingEdge = false

final class GraphLabel(
    val rankdir: String = RankDir.TB,
    val nodesep: Double = 50,
    val edgesep: Double = 20,
    var ranksep: Double = 50,
    val marginx: Double = 0,
    val marginy: Double = 0,
    val rankalign: String = RankAlign.Center,
    val align: Int = Align.None
):
  var width = 0.0
  var height = 0.0
  var nestingRoot: String = null
  var nodeRankFactor = 1
  var maxRank = 0
  var dummyChains = js.Array[String]()

  /** The original keeps this in a WeakMap keyed by the input graph. */
  var previous: PreviousLayout = null

type LayoutGraph = Graph[GraphLabel, NodeLabel, EdgeLabel]
type NodeMap = StringMap[NodeLabel]

/** What a layout leaves for a later dynamic layout: the layout graph and a deep copy of its node
  * labels as they were after `position`.
  */
final class PreviousLayout(val graph: LayoutGraph, val rawNodes: NodeMap)

object Snapshot:
  private def copyEdgeLabel(label: EdgeLabel): EdgeLabel =
    val copy = EdgeLabel(label.minlen, label.weight, label.width, label.height, label.labeloffset, label.labelpos)
    copy.labelRank = label.labelRank
    if label.points != null then copy.points = label.points.map(p => Point(p.x, p.y))
    copy.x = label.x
    copy.y = label.y
    copy.reversed = label.reversed
    copy.forwardName = label.forwardName
    copy.nestingEdge = label.nestingEdge
    copy

  private def copyEdge(e: Edge): Edge = Edge(e.v, e.w, e.name)

  private def copyNodeLabel(label: NodeLabel): NodeLabel =
    val copy = NodeLabel(
      label.width,
      label.height,
      label.rank,
      label.order,
      if label.edgeObj == null then null else copyEdge(label.edgeObj),
      if label.edgeLabel == null then null else copyEdgeLabel(label.edgeLabel)
    )
    copy.x = label.x
    copy.y = label.y
    copy.dummy = label.dummy
    copy.borderType = label.borderType
    copy.labelpos = label.labelpos
    if label.selfEdges != null then
      copy.selfEdges = label.selfEdges.map(s => SelfEdge(copyEdge(s.e), copyEdgeLabel(s.label)))
    copy.borderTop = label.borderTop
    copy.minRank = label.minRank
    copy

  /** `JSON.parse(JSON.stringify(g._nodes))`: every label is copied with all it refers to. */
  def copyNodes(g: LayoutGraph): NodeMap =
    val copy = StringMap[NodeLabel]()
    for v <- g.nodes() do copy.set(v, copyNodeLabel(g.node(v)))
    copy
