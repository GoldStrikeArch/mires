// The records that the layout reads and writes. They are mutable and shared by reference between
// the layout graph and the graphs derived from it. A nullable field is one whose absence matters.
package dagre

enum class RankDir { TB, BT, LR, RL }

enum class LabelPos { L, C, R }

enum class Dummy { EDGE, BORDER, EDGE_LABEL, EDGE_PROXY, SELF_EDGE, ROOT }

enum class BorderType { LEFT, RIGHT }

enum class RankAlign { TOP, CENTER, BOTTOM }

/** The four alignments of the coordinate assignment, in the order in which it makes them. */
enum class Align { UL, UR, DL, DR }

class Point(var x: Double, var y: Double)

class SelfEdge(val e: Edge, val label: EdgeLabel)

class NodeLabel(
    var width: Double = 0.0,
    var height: Double = 0.0,
    var rank: Int? = null,
    var order: Int = 0,
    /** The edge that a dummy node stands for, and its label. */
    val edgeObj: Edge? = null,
    val edgeLabel: EdgeLabel? = null,
) {
    var x: Double? = null
    var y: Double? = null
    var dummy: Dummy? = null
    var borderType: BorderType? = null
    var labelpos: LabelPos? = null
    var selfEdges: ArrayList<SelfEdge>? = null

    /** The first border node and rank of a cluster; a flat graph has none. */
    var borderTop: String? = null
    var minRank: Int? = null
}

class EdgeLabel(
    var minlen: Int = 1,
    var weight: Double = 1.0,
    var width: Double = 0.0,
    var height: Double = 0.0,
    val labeloffset: Double = 10.0,
    val labelpos: LabelPos = LabelPos.R,
) {
    var labelRank: Int? = null
    var points: ArrayList<Point>? = null
    var x: Double? = null
    var y: Double? = null
    var reversed = false
    var forwardName: String? = null

    /** Set on the edges between the borders of a cluster and its nodes. */
    var nestingEdge = false
}

class GraphLabel(
    val rankdir: RankDir = RankDir.TB,
    val nodesep: Double = 50.0,
    val edgesep: Double = 20.0,
    var ranksep: Double = 50.0,
    val marginx: Double = 0.0,
    val marginy: Double = 0.0,
    val rankalign: RankAlign = RankAlign.CENTER,
    val align: Align? = null,
) {
    var width = 0.0
    var height = 0.0
    var nestingRoot: String? = null
    var nodeRankFactor = 1
    var maxRank = 0
    var dummyChains = ArrayList<String>()

    /** The original keeps this in a WeakMap keyed by the input graph. */
    var previous: PreviousLayout? = null
}

typealias LayoutGraph = Graph<GraphLabel, NodeLabel, EdgeLabel>

typealias NodeMap = LinkedHashMap<String, NodeLabel>

/**
 * What a layout leaves for a later dynamic layout: the layout graph and a deep copy of its node
 * labels as they were after `position`.
 */
class PreviousLayout(val graph: LayoutGraph, val rawNodes: NodeMap)

private fun copyEdgeLabel(label: EdgeLabel): EdgeLabel {
    val copy = EdgeLabel(label.minlen, label.weight, label.width, label.height, label.labeloffset, label.labelpos)
    copy.labelRank = label.labelRank
    copy.points = label.points?.mapTo(ArrayList()) { Point(it.x, it.y) }
    copy.x = label.x
    copy.y = label.y
    copy.reversed = label.reversed
    copy.forwardName = label.forwardName
    copy.nestingEdge = label.nestingEdge
    return copy
}

private fun copyEdge(e: Edge) = Edge(e.v, e.w, e.name)

private fun copyNodeLabel(label: NodeLabel): NodeLabel {
    val copy = NodeLabel(
        label.width, label.height, label.rank, label.order,
        label.edgeObj?.let { copyEdge(it) }, label.edgeLabel?.let { copyEdgeLabel(it) },
    )
    copy.x = label.x
    copy.y = label.y
    copy.dummy = label.dummy
    copy.borderType = label.borderType
    copy.labelpos = label.labelpos
    copy.selfEdges = label.selfEdges?.mapTo(ArrayList()) { SelfEdge(copyEdge(it.e), copyEdgeLabel(it.label)) }
    copy.borderTop = label.borderTop
    copy.minRank = label.minRank
    return copy
}

/** `JSON.parse(JSON.stringify(g._nodes))`: every label is copied with all it refers to. */
fun copyNodes(g: LayoutGraph): NodeMap {
    val copy = linkedStringMapOf<NodeLabel>()
    for (v in g.nodes()) copy[v] = copyNodeLabel(g.node(v))
    return copy
}
