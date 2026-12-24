// Entry of the Kotlin/JS port: the seeded program of libraries/dagre/reference.mjs. The input is
// read in place through an external interface; the rows are JS arrays. `run` is a native ES module
// export through @JsExport.

import dagre.EdgeLabel
import dagre.GraphLabel
import dagre.Ids
import dagre.LabelPos
import dagre.LayoutGraph
import dagre.LayoutOptions
import dagre.NodeLabel
import dagre.RankDir
import dagre.layout
import kotlin.math.floor
import kotlin.math.truncate

external interface Input {
    val seed: Int
    val salt: Int
    val graphs: Int
    val nodes: Int
    val window: Int
    val dense: Int
    val labels: Int
    val rankdir: String
    val nodesep: Double
    val ranksep: Double
    val detail: Boolean
}

/** mulberry32: a seeded generator of [0, 1). */
private class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        val s = state
        var t = (s xor (s ushr 15)) * (1 or s)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val r = t xor (t ushr 14)
        // the unsigned reading of r
        return (if (r < 0) r + 4294967296.0 else r.toDouble()) / 4294967296.0
    }

    fun int(n: Int): Int = floor(next() * n).toInt()
}

/** `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. */
private fun mix(hash: Int, value: Double): Int {
    // The remainder has the sign of the sum, so it takes one step at most to the int range.
    val sum = truncate(hash * 31 + value) % 4294967296.0
    return when {
        sum >= 2147483648.0 -> (sum - 4294967296.0).toInt()
        sum < -2147483648.0 -> (sum + 4294967296.0).toInt()
        else -> sum.toInt()
    }
}

private fun build(input: Input, seed: Int): LayoutGraph {
    val shape = Mulberry32(seed)
    val size = Mulberry32(seed + input.salt)
    val nodes = input.nodes
    val label = GraphLabel(
        rankdir = RankDir.valueOf(input.rankdir),
        nodesep = input.nodesep,
        ranksep = input.ranksep,
        marginx = 8.0,
        marginy = 8.0,
    )
    val graph = LayoutGraph(label, multigraph = true)
    for (i in 0 until nodes) {
        val width = 40 + floor(size.next() * 160)
        val height = 24 + floor(size.next() * 40)
        graph.setNode("n$i", NodeLabel(width, height))
    }
    fun edgeLabel(): EdgeLabel {
        if (shape.int(100) < input.labels) {
            val width = 20 + floor(size.next() * 60)
            val minlen = 1 + shape.int(2)
            val weight = 1.0 + shape.int(3)
            val labelpos = when (shape.int(3)) {
                0 -> LabelPos.L
                1 -> LabelPos.C
                else -> LabelPos.R
            }
            return EdgeLabel(minlen, weight, width, 14.0, labelpos = labelpos)
        }
        return EdgeLabel(weight = 1.0 + shape.int(2))
    }
    for (i in 1 until nodes) {
        val parents = if (shape.int(100) < input.dense) 2 else 1
        for (k in 0 until parents) {
            val parent = maxOf(0, i - 1 - shape.int(input.window))
            graph.setEdge("n$parent", "n$i", edgeLabel(), "e$k")
        }
        val odd = shape.int(100)
        if (odd < 3) {
            val target = shape.int(i)
            graph.setEdge("n$i", "n$target", edgeLabel(), "back")
        } else if (odd < 5) {
            graph.setEdge("n$i", "n$i", edgeLabel(), "self")
        }
    }
    return graph
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Array<Array<Any>> {
    val ids = Ids()
    val out = ArrayList<Array<Any>>()
    for (g in 0 until input.graphs) {
        val graph = build(input, input.seed + g)
        graph.label.previous = layout(graph, ids, LayoutOptions())
        var hash = 0
        var points = 0
        var sumX = 0.0
        var sumY = 0.0
        val nodes = ArrayList<Array<Any>>()
        for (v in graph.nodes()) {
            val node = graph.node(v)
            val x = node.x!!
            val y = node.y!!
            val rank = node.rank!!
            hash = mix(mix(mix(mix(hash, x * 64), y * 64), rank.toDouble()), node.order.toDouble())
            if (input.detail) nodes.add(arrayOf(v, x, y, rank, node.order))
        }
        val edges = ArrayList<Array<Any>>()
        for (e in graph.edges()) {
            val edge = graph.edge(e)
            val edgePoints = edge.points!!
            points += edgePoints.size
            for (p in edgePoints) {
                sumX += p.x
                sumY += p.y
                hash = mix(mix(hash, p.x * 64), p.y * 64)
            }
            if (input.detail) {
                val x = edge.x
                val labelPosition: Array<Any> = if (x != null) arrayOf(x, edge.y!!) else arrayOf()
                val pairs = Array<Any>(edgePoints.size) { arrayOf<Any>(edgePoints[it].x, edgePoints[it].y) }
                edges.add(arrayOf(e.v, e.w, e.name!!, labelPosition, pairs))
            }
        }
        val label = graph.label
        val counts = arrayOf<Any>(graph.nodeCount, graph.edgeCount, points, label.width, label.height, sumX, sumY, hash)
        out.add(if (input.detail) counts + arrayOf<Any>(nodes.toTypedArray(), edges.toTypedArray()) else counts)
    }
    return out.toTypedArray()
}
