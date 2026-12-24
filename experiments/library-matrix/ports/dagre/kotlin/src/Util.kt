package dagre

import kotlin.math.abs

/** The generator of `uniqueId`: one counter for all layouts of a run. */
class Ids {
    private var counter = 0

    fun unique(prefix: String): String = prefix + ++counter
}

fun addDummyNode(g: LayoutGraph, ids: Ids, type: Dummy, attrs: NodeLabel, name: String): String {
    var v = name
    while (g.hasNode(v)) v = ids.unique(name)
    attrs.dummy = type
    g.setNode(v, attrs)
    return v
}

/** The graph without its hierarchy, over the same labels. */
fun asNonCompoundGraph(g: LayoutGraph): LayoutGraph {
    val simplified = LayoutGraph(g.label, multigraph = g.multigraph)
    for (v in g.nodes()) if (g.children(v).isEmpty()) simplified.setNode(v, g.node(v))
    for (e in g.edges()) simplified.setEdge(e.v, e.w, g.edge(e), e.name)
    return simplified
}

/** The point where the line from ([px], [py]) to the center of [rect] crosses its border. */
fun intersectRect(rect: NodeLabel, px: Double, py: Double): Point {
    val x = rect.x!!
    val y = rect.y!!
    val dx = px - x
    val dy = py - y
    var w = rect.width / 2
    var h = rect.height / 2
    check(dx != 0.0 || dy != 0.0) { "Not possible to find intersection inside of the rectangle" }
    if (dx == 0.0 || abs(dy) * w > abs(dx) * h) {
        if (dy < 0) h = -h
        return Point(x + h * dx / dy, y + h)
    }
    if (dx < 0) w = -w
    return Point(x + w, y + w * dy / dx)
}

/** The node ids by rank and order. */
fun buildLayerMatrix(g: LayoutGraph): ArrayList<ArrayList<String>> {
    val layering = ArrayList<ArrayList<String>>()
    for (rank in 0..maxRank(g)) layering.add(ArrayList())
    for (v in g.nodes()) {
        val node = g.node(v)
        val rank = node.rank
        if (rank != null) {
            val layer = layering[rank]
            // The nodes of a layer come in any order; the gaps are filled by the end.
            while (layer.size <= node.order) layer.add("")
            layer[node.order] = v
        }
    }
    return layering
}

fun maxRank(g: LayoutGraph): Int = maxOf(g.nodes().mapTo(ArrayList()) { g.node(it).rank ?: 0 })

fun normalizeRanks(g: LayoutGraph) {
    val min = minOf(g.nodes().mapTo(ArrayList()) { g.node(it).rank ?: Int.MAX_VALUE })
    for (v in g.nodes()) {
        val node = g.node(v)
        val rank = node.rank
        if (rank != null) node.rank = rank - min
    }
}

fun removeEmptyRanks(g: LayoutGraph) {
    // Ranks may not start at 0, so we need to offset them.
    val offset = minOf(g.nodes().mapNotNullTo(ArrayList()) { g.node(it).rank })
    val layers = ArrayList<ArrayList<String>?>()
    for (v in g.nodes()) {
        val rank = g.node(v).rank!! - offset
        while (layers.size <= rank) layers.add(null)
        val layer = layers[rank] ?: ArrayList<String>().also { layers[rank] = it }
        layer.add(v)
    }

    var delta = 0
    val nodeRankFactor = g.label.nodeRankFactor
    for (i in 0 until layers.size) {
        val vs = layers[i]
        if (vs == null) {
            if (i % nodeRankFactor != 0) delta--
        } else if (delta != 0) {
            for (v in vs) {
                val node = g.node(v)
                node.rank = node.rank!! + delta
            }
        }
    }
}

fun minOf(values: ArrayList<Int>): Int {
    var min = values[0]
    for (i in 1 until values.size) if (values[i] < min) min = values[i]
    return min
}

fun maxOf(values: ArrayList<Int>): Int {
    var max = values[0]
    for (i in 1 until values.size) if (values[i] > max) max = values[i]
    return max
}

/**
 * The comparison that orders dummy nodes as the previous layout did. A layout without a previous
 * one passes no old nodes; dynamic layout is not part of the port.
 */
@Suppress("UNUSED_PARAMETER")
fun compareByOldOrder(oldNodes: NodeMap?, a: NodeLabel, b: NodeLabel): Int {
    if (oldNodes == null) return 0
    throw UnsupportedOperationException("dynamic layout")
}
