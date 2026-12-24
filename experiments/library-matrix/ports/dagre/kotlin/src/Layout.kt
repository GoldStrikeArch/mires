// The pipeline of dagre's layout() for flat graphs.
package dagre

class LayoutOptions(val corePath: List<String>? = null, val constraints: List<Constraint> = emptyList())

/**
 * Lays out [g]: sets the coordinates of its nodes and edges and its size. Returns what a later
 * dynamic layout would start from.
 */
fun layout(g: LayoutGraph, ids: Ids, options: LayoutOptions): PreviousLayout {
    checkFlat(g)
    // The children of the clusters that are laid out on their own; their edges are set aside.
    val isolated = stringSetOf()
    for (e in g.edges()) check(e.v !in isolated && e.w !in isolated) { "clusters are not supported" }
    val layoutGraph = buildLayoutGraph(g)
    val result = runLayout(layoutGraph, ids, options)
    updateInputGraph(g, layoutGraph)
    return result
}

private fun checkFlat(g: LayoutGraph) {
    for (v in g.nodes()) check(g.children(v).isEmpty()) { "clusters are not supported" }
}

private fun runLayout(g: LayoutGraph, ids: Ids, options: LayoutOptions): PreviousLayout {
    makeSpaceForEdgeLabels(g)
    removeSelfEdges(g)
    Acyclic.run(g, ids)
    NestingGraph.run(g, ids)
    networkSimplex(asNonCompoundGraph(g))
    injectEdgeLabelProxies(g, ids)
    removeEmptyRanks(g)
    NestingGraph.cleanup(g)
    normalizeRanks(g)
    assignRankMinMax(g)
    removeEdgeLabelProxies(g)
    Normalize.run(g, ids)
    parentDummyChains(g)
    addBorderSegments(g)
    order(g, ids, options.constraints)
    insertSelfEdges(g, ids)
    adjustCoordinateSystem(g)
    position(g, options.corePath)
    positionSelfEdges(g)
    val rawNodes = copyNodes(g)
    removeBorderNodes(g)
    Normalize.undo(g)
    fixupEdgeLabelCoords(g)
    undoCoordinateSystem(g)
    translateGraph(g)
    assignNodeIntersects(g)
    reversePointsForReversedEdges(g)
    Acyclic.undo(g)
    return PreviousLayout(g, rawNodes)
}

/** A copy of the input graph with only the attributes that the layout uses. */
private fun buildLayoutGraph(input: LayoutGraph): LayoutGraph {
    val label = input.label
    val g = LayoutGraph(
        GraphLabel(
            label.rankdir, label.nodesep, label.edgesep, label.ranksep, label.marginx, label.marginy, label.rankalign,
            label.align,
        ),
        multigraph = true,
        compound = true,
    )
    for (v in input.nodes()) {
        val node = input.node(v)
        g.setNode(v, NodeLabel(node.width, node.height, node.rank))
        val parent = input.parent(v)
        if (parent != null) g.setParent(v, parent)
    }
    for (e in input.edges()) {
        val edge = input.edge(e)
        val copy = EdgeLabel(edge.minlen, edge.weight, edge.width, edge.height, edge.labeloffset, edge.labelpos)
        g.setEdge(e.v, e.w, copy, e.name)
    }
    return g
}

/** Copies the final layout information from the layout graph back to the input graph. */
private fun updateInputGraph(input: LayoutGraph, g: LayoutGraph) {
    for (v in input.nodes()) {
        val inputLabel = input.node(v)
        val layoutLabel = g.node(v)
        inputLabel.x = layoutLabel.x
        inputLabel.y = layoutLabel.y
        inputLabel.order = layoutLabel.order
        inputLabel.rank = layoutLabel.rank
        check(g.children(v).isEmpty()) { "clusters are not supported" }
    }
    for (e in input.edges()) {
        val inputLabel = input.edge(e)
        val layoutLabel = g.edge(e)
        inputLabel.points = layoutLabel.points
        if (layoutLabel.x != null) {
            inputLabel.x = layoutLabel.x
            inputLabel.y = layoutLabel.y
        }
    }
    input.label.width = g.label.width
    input.label.height = g.label.height
}

// --- before ranking

/**
 * Halves the rank separation and doubles minlen, which leaves a rank for each edge label, and adds
 * the label's offset to its size.
 */
private fun makeSpaceForEdgeLabels(g: LayoutGraph) {
    val graph = g.label
    graph.ranksep /= 2
    for (e in g.edges()) {
        val edge = g.edge(e)
        edge.minlen *= 2
        if (edge.labelpos != LabelPos.C) {
            if (graph.rankdir == RankDir.TB || graph.rankdir == RankDir.BT) {
                edge.width += edge.labeloffset
            } else {
                edge.height += edge.labeloffset
            }
        }
    }
}

private fun removeSelfEdges(g: LayoutGraph) {
    for (e in g.edges()) {
        if (e.v == e.w) {
            val node = g.node(e.v)
            val selfEdges = node.selfEdges ?: ArrayList<SelfEdge>().also { node.selfEdges = it }
            selfEdges.add(SelfEdge(e, g.edge(e)))
            g.removeEdge(e)
        }
    }
}

// --- edge label ranks

/** Adds a node in the middle of each edge that has a label, so that removeEmptyRanks keeps its rank. */
private fun injectEdgeLabelProxies(g: LayoutGraph, ids: Ids) {
    for (e in g.edges()) {
        val edge = g.edge(e)
        if (edge.width != 0.0 && edge.height != 0.0) {
            val vRank = g.node(e.v).rank!!
            val wRank = g.node(e.w).rank!!
            // The difference is even: every minlen was doubled.
            val label = NodeLabel(rank = (wRank - vRank) / 2 + vRank, edgeObj = e)
            addDummyNode(g, ids, Dummy.EDGE_PROXY, label, "_ep")
        }
    }
}

/** Gives each cluster the ranks of its borders. */
private fun assignRankMinMax(g: LayoutGraph) {
    for (v in g.nodes()) check(g.node(v).borderTop == null) { "clusters are not supported" }
    g.label.maxRank = 0
}

private fun removeEdgeLabelProxies(g: LayoutGraph) {
    for (v in g.nodes()) {
        val node = g.node(v)
        if (node.dummy == Dummy.EDGE_PROXY) {
            g.edge(node.edgeObj!!).labelRank = node.rank
            g.removeNode(v)
        }
    }
}

/** Adds the border nodes of each cluster at each of its ranks. */
private fun addBorderSegments(g: LayoutGraph) {
    fun dfs(v: String) {
        val children = g.children(v)
        val node = g.node(v)
        for (child in children) dfs(child)
        check(node.minRank == null) { "clusters are not supported" }
    }
    for (v in g.children(ROOT_ID)) dfs(v)
}

// --- self edges

private fun hasSelfEdgePoints(label: EdgeLabel): Boolean {
    val points = label.points
    return points != null && points.size == 7
}

private fun selfEdgePoints(x: Double, y: Double, dx: Double, dy: Double): ArrayList<Point> = arrayListOf(
    Point(x + dx, y - dy),
    Point(x + dx, y - dy),
    Point(x, y),
    Point(x - dx, y + dy),
    Point(x - dx, y + dy),
    Point(x, y),
    Point(x, y),
)

private fun insertSelfEdges(g: LayoutGraph, ids: Ids) {
    for (layer in buildLayerMatrix(g)) {
        var orderShift = 0
        for (i in 0 until layer.size) {
            val node = g.node(layer[i])
            if (node.rank == null) node.rank = 0
            node.order = i + orderShift
            val selfEdges = node.selfEdges ?: continue
            for (selfEdge in selfEdges) {
                val label = selfEdge.label
                val dummy = NodeLabel(label.width, label.height, node.rank, i + ++orderShift, selfEdge.e, label)
                addDummyNode(g, ids, Dummy.SELF_EDGE, dummy, "_se")
                if (!hasSelfEdgePoints(label)) label.points = selfEdgePoints(0.0, 0.0, 0.0, 10.0)
            }
            node.selfEdges = null
        }
    }
}

private fun finiteOr(value: Double?, other: Double): Double = if (value != null && value.isFinite()) value else other

private fun positionSelfEdges(g: LayoutGraph) {
    for (v in g.nodes()) {
        val node = g.node(v)
        if (node.dummy == Dummy.SELF_EDGE) {
            val e = node.edgeObj!!
            val label = node.edgeLabel!!
            val selfNode = g.node(e.v)
            val x = finiteOr(node.x, finiteOr(selfNode.x, 0.0))
            val y = finiteOr(node.y, finiteOr(selfNode.y, 0.0))
            val dx = finiteOr(selfNode.width, 0.0) / 2
            val dy = finiteOr(selfNode.height, 0.0) / 2
            label.points = selfEdgePoints(x, y, dx, dy)
            label.x = x
            label.y = y
            g.setEdge(e.v, e.w, label, e.name)
            g.removeNode(v)
        } else {
            val selfEdges = node.selfEdges ?: continue
            for (selfEdge in selfEdges) {
                if (hasSelfEdgePoints(selfEdge.label)) continue
                val dx = finiteOr(node.width, 0.0) / 2
                val dy = finiteOr(node.height, 0.0) / 2
                selfEdge.label.points = selfEdgePoints(finiteOr(node.x, 0.0), finiteOr(node.y, 0.0), dx, dy)
            }
        }
    }
}

private fun removeBorderNodes(g: LayoutGraph) {
    checkFlat(g)
    for (v in g.nodes()) if (g.node(v).dummy == Dummy.BORDER) g.removeNode(v)
}

// --- coordinate system

private fun adjustCoordinateSystem(g: LayoutGraph) {
    val rankdir = g.label.rankdir
    if (rankdir == RankDir.LR || rankdir == RankDir.RL) swapWidthHeight(g)
}

private fun undoCoordinateSystem(g: LayoutGraph) {
    val rankdir = g.label.rankdir
    if (rankdir == RankDir.BT || rankdir == RankDir.RL) reverseY(g)
    if (rankdir == RankDir.LR || rankdir == RankDir.RL) {
        swapXY(g)
        swapWidthHeight(g)
    }
}

private fun swapWidthHeight(g: LayoutGraph) {
    for (v in g.nodes()) {
        val node = g.node(v)
        val width = node.width
        node.width = node.height
        node.height = width
    }
    for (e in g.edges()) {
        val edge = g.edge(e)
        val width = edge.width
        edge.width = edge.height
        edge.height = width
    }
}

private fun reverseY(g: LayoutGraph) {
    for (v in g.nodes()) {
        val node = g.node(v)
        node.y = -node.y!!
    }
    for (e in g.edges()) {
        val edge = g.edge(e)
        edge.points?.forEach { it.y = -it.y }
        val y = edge.y
        if (y != null) edge.y = -y
    }
}

private fun swapXY(g: LayoutGraph) {
    for (v in g.nodes()) {
        val node = g.node(v)
        val x = node.x
        node.x = node.y
        node.y = x
    }
    for (e in g.edges()) {
        val edge = g.edge(e)
        edge.points?.forEach {
            val x = it.x
            it.x = it.y
            it.y = x
        }
        val x = edge.x
        if (x != null) {
            edge.x = edge.y
            edge.y = x
        }
    }
}

// --- final coordinates

/** Moves the center of each edge label away from the line by its offset. */
private fun fixupEdgeLabelCoords(g: LayoutGraph) {
    for (e in g.edges()) {
        val edge = g.edge(e)
        val x = edge.x ?: continue
        if (edge.labelpos == LabelPos.L || edge.labelpos == LabelPos.R) edge.width -= edge.labeloffset
        when (edge.labelpos) {
            LabelPos.L -> edge.x = x - (edge.width / 2 + edge.labeloffset)
            LabelPos.R -> edge.x = x + (edge.width / 2 + edge.labeloffset)
            LabelPos.C -> {}
        }
    }
}

private class Extremes {
    var minX = Double.POSITIVE_INFINITY
    var maxX = 0.0
    var minY = Double.POSITIVE_INFINITY
    var maxY = 0.0

    fun add(x: Double, y: Double, w: Double, h: Double) {
        minX = minOf(minX, x - w / 2)
        maxX = maxOf(maxX, x + w / 2)
        minY = minOf(minY, y - h / 2)
        maxY = maxOf(maxY, y + h / 2)
    }
}

private fun translateGraph(g: LayoutGraph) {
    val extremes = Extremes()
    val label = g.label
    val marginX = label.marginx
    val marginY = label.marginy

    for (v in g.nodes()) {
        val node = g.node(v)
        extremes.add(node.x!!, node.y!!, node.width, node.height)
    }
    for (e in g.edges()) {
        val edge = g.edge(e)
        val x = edge.x
        if (x != null) extremes.add(x, edge.y!!, edge.width, edge.height)
    }

    val minX = extremes.minX - marginX
    val minY = extremes.minY - marginY

    for (v in g.nodes()) {
        val node = g.node(v)
        node.x = node.x!! - minX
        node.y = node.y!! - minY
    }
    for (e in g.edges()) {
        val edge = g.edge(e)
        for (p in edge.points!!) {
            p.x -= minX
            p.y -= minY
        }
        val x = edge.x
        val y = edge.y
        if (x != null) edge.x = x - minX
        if (y != null) edge.y = y - minY
    }

    label.width = extremes.maxX - minX + marginX
    label.height = extremes.maxY - minY + marginY
}

/** Adds the points where each edge meets the borders of its nodes. */
private fun assignNodeIntersects(g: LayoutGraph) {
    for (e in g.edges()) {
        // Self edges have their points already.
        if (e.v == e.w) continue
        val edge = g.edge(e)
        val nodeV = g.node(e.v)
        val nodeW = g.node(e.w)
        val points = edge.points
        if (points == null) {
            edge.points = arrayListOf(
                intersectRect(nodeV, nodeW.x!!, nodeW.y!!),
                intersectRect(nodeW, nodeV.x!!, nodeV.y!!),
            )
        } else {
            val p1 = points[0]
            val p2 = points[points.size - 1]
            points.add(0, intersectRect(nodeV, p1.x, p1.y))
            points.add(intersectRect(nodeW, p2.x, p2.y))
        }
    }
}

private fun reversePointsForReversedEdges(g: LayoutGraph) {
    for (e in g.edges()) {
        val edge = g.edge(e)
        if (edge.reversed) edge.points!!.reverse()
    }
}
