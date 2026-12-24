// Coordinate assignment: y by rank, x after Brandes and Koepf, "Fast and Simple Horizontal
// Coordinate Assignment".
package dagre

private typealias Positions = LinkedHashMap<String, Double>
private typealias Conflicts = LinkedHashMap<String, LinkedHashSet<String>>

fun position(layoutGraph: LayoutGraph, corePath: List<String>?) {
    val g = asNonCompoundGraph(layoutGraph)
    positionY(g)
    for ((v, x) in positionX(g, corePath)) g.node(v).x = x
}

private fun positionY(g: LayoutGraph) {
    val layering = buildLayerMatrix(g)
    val rankSep = g.label.ranksep
    val rankAlign = g.label.rankalign
    var prevY = 0.0
    for (layer in layering) {
        var maxHeight = 0.0
        for (v in layer) {
            val height = g.node(v).height
            if (!(maxHeight > height)) maxHeight = height
        }
        for (v in layer) {
            val node = g.node(v)
            node.y = when (rankAlign) {
                RankAlign.TOP -> prevY + node.height / 2
                RankAlign.BOTTOM -> prevY + maxHeight - node.height / 2
                RankAlign.CENTER -> prevY + maxHeight / 2
            }
        }
        prevY += maxHeight + rankSep
    }
}

private fun positionX(g: LayoutGraph, corePath: List<String>?): Positions {
    val layering = buildLayerMatrix(g)
    val conflicts = findType1Conflicts(g, layering)
    conflicts.putAll(findType2Conflicts(g, layering))

    // The four alignments in the order ul, ur, dl, dr.
    val xss = ArrayList<Positions>()
    for (vert in 0..1) {
        val up = vert == 0
        var adjustedLayering = ArrayList(layering)
        if (!up) adjustedLayering.reverse()
        for (horiz in 0..1) {
            val right = horiz == 1
            if (right) adjustedLayering = adjustedLayering.mapTo(ArrayList()) { ArrayList(it).apply { reverse() } }
            val alignment = verticalAlignment(g, adjustedLayering, conflicts, up, corePath)
            var xs = horizontalCompaction(g, adjustedLayering, alignment, right)
            if (right) xs = mapPositions(xs) { -it }
            xss.add(xs)
        }
    }

    val smallestWidth = findSmallestWidthAlignment(g, xss)
    alignCoordinates(xss, smallestWidth)
    return balance(xss, g.label.align)
}

private inline fun mapPositions(xs: Positions, transform: (Double) -> Double): Positions {
    val result = linkedStringMapOf<Double>()
    for ((v, x) in xs) result[v] = transform(x)
    return result
}

// --- conflicts

/** Marks the edges where a non-inner segment crosses an inner segment, one between two dummy nodes. */
private fun findType1Conflicts(g: LayoutGraph, layering: ArrayList<ArrayList<String>>): Conflicts {
    val conflicts = linkedStringMapOf<LinkedHashSet<String>>()
    for (l in 1 until layering.size) {
        val prevLayer = layering[l - 1]
        val layer = layering[l]
        // The last visited node in the previous layer that is incident on an inner segment.
        var k0 = 0
        // The last node in this layer scanned for crossings with a type-1 segment.
        var scanPos = 0
        val prevLayerLength = prevLayer.size
        val lastNode = layer[layer.size - 1]
        for (i in 0 until layer.size) {
            val v = layer[i]
            val w = findOtherInnerSegmentNode(g, v)
            val k1 = if (w != null) g.node(w).order else prevLayerLength
            if (w != null || v == lastNode) {
                for (scanNode in layer.subList(scanPos, i + 1)) {
                    for (u in g.predecessors(scanNode)) {
                        val uLabel = g.node(u)
                        val uPos = uLabel.order
                        if ((uPos < k0 || k1 < uPos) && !(uLabel.dummy != null && g.node(scanNode).dummy != null)) {
                            addConflict(conflicts, u, scanNode)
                        }
                    }
                }
                scanPos = i + 1
                k0 = k1
            }
        }
    }
    return conflicts
}

/** Marks the edges where a segment between dummy nodes crosses the border of a cluster. */
private fun findType2Conflicts(g: LayoutGraph, layering: ArrayList<ArrayList<String>>): Conflicts {
    val conflicts = linkedStringMapOf<LinkedHashSet<String>>()
    fun isBorderDummy(v: String) = g.node(v).dummy == Dummy.BORDER
    if (!g.nodes().any { isBorderDummy(it) }) return conflicts

    fun scan(south: ArrayList<String>, southPos: Int, southEnd: Int, prevNorthBorder: Int, nextNorthBorder: Int) {
        for (i in southPos until southEnd) {
            val v = south[i]
            if (g.node(v).dummy != null) {
                for (u in g.predecessors(v)) {
                    val uNode = g.node(u)
                    if (uNode.dummy != null && (uNode.order < prevNorthBorder || uNode.order > nextNorthBorder)) {
                        addConflict(conflicts, u, v)
                    }
                }
            }
        }
    }

    for (l in 1 until layering.size) {
        val north = layering[l - 1]
        val south = layering[l]
        var prevNorthPos = -1
        var nextNorthPos = -1
        var southPos = 0
        for (southLookahead in 0 until south.size) {
            val v = south[southLookahead]
            if (isBorderDummy(v)) {
                val predecessors = g.predecessors(v)
                if (predecessors.size > 0) {
                    nextNorthPos = g.node(predecessors[0]).order
                    scan(south, southPos, southLookahead, prevNorthPos, nextNorthPos)
                    southPos = southLookahead
                    prevNorthPos = nextNorthPos
                }
            }
            scan(south, southPos, south.size, nextNorthPos, north.size)
        }
    }
    return conflicts
}

private fun findOtherInnerSegmentNode(g: LayoutGraph, v: String): String? {
    if (g.node(v).dummy != null) for (u in g.predecessors(v)) if (g.node(u).dummy != null) return u
    return null
}

private fun addConflict(conflicts: Conflicts, v: String, w: String) {
    val swap = v > w
    conflicts.getOrPut(if (swap) w else v) { linkedStringSetOf() }.add(if (swap) v else w)
}

private fun hasConflict(conflicts: Conflicts, v: String, w: String): Boolean {
    val swap = v > w
    val conflictsV = conflicts[if (swap) w else v]
    return conflictsV != null && conflictsV.contains(if (swap) v else w)
}

// --- alignment

private class Alignment {
    val root = linkedStringMapOf<String>()
    val align = linkedStringMapOf<String>()
}

/** Aligns nodes into vertical blocks with one of their median neighbours where possible. */
private fun verticalAlignment(
    g: LayoutGraph, layering: ArrayList<ArrayList<String>>, conflicts: Conflicts, up: Boolean,
    corePath: List<String>?,
): Alignment {
    val alignment = Alignment()
    val root = alignment.root
    val align = alignment.align
    val pos = linkedStringMapOf<Int>()

    // The position is cached here, because the graph and the layering may be out of sync: the
    // layering is manipulated to generate the extreme alignments.
    for (layer in layering) {
        for (order in 0 until layer.size) {
            val v = layer[order]
            root[v] = v
            align[v] = v
            pos[v] = order
        }
    }

    for (layer in layering) {
        var prevIdx = -1
        var alreadyAlignedIndex = -1
        var hasShifted = false
        var modifiedLayer = layer
        val coreNodeIndex = layer.indexOfFirst { includes(corePath, it) || isInCorePath(it, g, corePath) }
        if (coreNodeIndex > 0) {
            modifiedLayer = ArrayList(layer)
            modifiedLayer.add(0, modifiedLayer.removeAt(coreNodeIndex))
            hasShifted = true
        }
        for (v in modifiedLayer) {
            var ws = if (up) g.predecessors(v) else g.successors(v)
            if (ws.isEmpty()) continue
            if (includes(corePath, v)) ws = ws.filterTo(ArrayList()) { isInCorePath(it, g, corePath) }
            ws.sortWith { a, b -> pos[a]!! - pos[b]!! }
            // floor and ceil of (size - 1) / 2
            for (i in (ws.size - 1) / 2..ws.size / 2) {
                if (i >= ws.size) continue
                val w = ws[i]
                val posW = pos[w]!!
                if (align[v] == v && prevIdx < posW && posW != alreadyAlignedIndex && !hasConflict(conflicts, v, w)) {
                    val rootW = root[w]!!
                    align[w] = v
                    root[v] = rootW
                    align[v] = rootW
                    prevIdx = posW
                    if (hasShifted) {
                        prevIdx = -1
                        alreadyAlignedIndex = posW
                        hasShifted = false
                    }
                }
            }
        }
    }
    return alignment
}

private fun includes(corePath: List<String>?, v: String): Boolean = corePath != null && v in corePath

/** True for a dummy node of an edge between neighbours in the core path. */
private fun isInCorePath(v: String, g: LayoutGraph, corePath: List<String>?): Boolean {
    if (corePath == null) return false
    val node = g.node(v)
    val edge = node.edgeObj
    if (edge == null || node.edgeLabel!!.reversed) return false
    val source = corePath.indexOf(edge.v)
    val target = corePath.indexOf(edge.w)
    return source != -1 && target != -1 && source == (target + 1) % corePath.size ||
        source == (target - 1) % corePath.size
}

private typealias BlockGraph = Graph<Unit, Any, Double>

/**
 * Places the blocks with two sweeps over the graph of blocks: the first assigns the smallest
 * possible coordinates, the second moves blocks to the greatest ones to remove unused space.
 */
private fun horizontalCompaction(
    g: LayoutGraph, layering: ArrayList<ArrayList<String>>, alignment: Alignment, reverseSep: Boolean,
): Positions {
    val xs = linkedStringMapOf<Double>()
    val root = alignment.root
    val blockG = buildBlockGraph(g, layering, root, reverseSep)
    val borderType = if (reverseSep) BorderType.LEFT else BorderType.RIGHT

    // First pass, assign smallest coordinates
    iterate(blockG, { blockG.predecessors(it) }) { elem ->
        var x = 0.0
        for (e in blockG.inEdges(elem)) x = maxOf(x, (xs[e.v] ?: 0.0) + blockG.edge(e))
        xs[elem] = x
    }

    // Second pass, assign greatest coordinates
    iterate(blockG, { blockG.successors(it) }) { elem ->
        var min = Double.POSITIVE_INFINITY
        for (e in blockG.outEdges(elem)) min = minOf(min, (xs[e.w] ?: 0.0) - blockG.edge(e))
        if (min != Double.POSITIVE_INFINITY && g.node(elem).borderType != borderType) {
            xs[elem] = maxOf(xs[elem] ?: 0.0, min)
        }
    }

    // Assign x coordinates to all nodes
    for (v in ArrayList(alignment.align.keys)) xs[v] = xs[root[v]!!] ?: 0.0
    return xs
}

/** Calls [setXs] for every block after the blocks that [nextNodes] gives for it. */
private inline fun iterate(blockG: BlockGraph, nextNodes: (String) -> ArrayList<String>, setXs: (String) -> Unit) {
    val stack = blockG.nodes()
    val visited = stringSetOf()
    while (stack.size > 0) {
        val elem = stack.removeAt(stack.size - 1)
        if (visited.contains(elem)) {
            setXs(elem)
        } else {
            visited.add(elem)
            // The element goes back on the stack, to be processed again after its next nodes.
            stack.add(elem)
            for (next in nextNodes(elem)) stack.add(next)
        }
    }
}

private fun buildBlockGraph(
    g: LayoutGraph, layering: ArrayList<ArrayList<String>>, root: LinkedHashMap<String, String>, reverseSep: Boolean,
): BlockGraph {
    val blockGraph = BlockGraph(Unit)
    val nodeSep = g.label.nodesep
    val edgeSep = g.label.edgesep
    for (layer in layering) {
        var u: String? = null
        for (v in layer) {
            val vRoot = root[v]!!
            blockGraph.ensureNode(vRoot)
            if (u != null) {
                val uRoot = root[u]!!
                val prevMax = blockGraph.edge(uRoot, vRoot)
                blockGraph.setEdge(uRoot, vRoot, maxOf(sep(g, nodeSep, edgeSep, reverseSep, v, u), prevMax ?: 0.0))
            }
            u = v
        }
    }
    return blockGraph
}

/** The distance between the centers of the neighbours [v] and [w]. */
private fun sep(g: LayoutGraph, nodeSep: Double, edgeSep: Double, reverseSep: Boolean, v: String, w: String): Double {
    val vLabel = g.node(v)
    val wLabel = g.node(w)
    var sum = 0.0

    sum += vLabel.width / 2
    var delta = when (vLabel.labelpos) {
        LabelPos.L -> -vLabel.width / 2
        LabelPos.R -> vLabel.width / 2
        else -> 0.0
    }
    if (delta != 0.0) sum += if (reverseSep) delta else -delta

    sum += (if (vLabel.dummy != null) edgeSep else nodeSep) / 2
    sum += (if (wLabel.dummy != null) edgeSep else nodeSep) / 2

    sum += wLabel.width / 2
    delta = when (wLabel.labelpos) {
        LabelPos.L -> wLabel.width / 2
        LabelPos.R -> -wLabel.width / 2
        else -> 0.0
    }
    if (delta != 0.0) sum += if (reverseSep) delta else -delta
    return sum
}

// --- choice of the coordinates

/** Returns the alignment that has the smallest width of the given alignments. */
private fun findSmallestWidthAlignment(g: LayoutGraph, xss: ArrayList<Positions>): Positions {
    var minWidth = Double.POSITIVE_INFINITY
    var result = xss[0]
    for (xs in xss) {
        var max = Double.NEGATIVE_INFINITY
        var min = Double.POSITIVE_INFINITY
        for ((v, x) in xs) {
            val halfWidth = g.node(v).width / 2
            max = maxOf(x + halfWidth, max)
            min = minOf(x - halfWidth, min)
        }
        val width = max - min
        if (width < minWidth) {
            minWidth = width
            result = xs
        }
    }
    return result
}

private fun minValue(xs: Positions): Double {
    var min = Double.POSITIVE_INFINITY
    for (x in ArrayList(xs.values)) min = minOf(min, x)
    return min
}

private fun maxValue(xs: Positions): Double {
    var max = Double.NEGATIVE_INFINITY
    for (x in ArrayList(xs.values)) max = maxOf(max, x)
    return max
}

/**
 * Moves the left-biased alignments to the minimum coordinate of [alignTo] and the right-biased ones
 * to its maximum.
 */
private fun alignCoordinates(xss: ArrayList<Positions>, alignTo: Positions) {
    val alignToMin = minValue(alignTo)
    val alignToMax = maxValue(alignTo)
    for (i in 0 until xss.size) {
        val xs = xss[i]
        if (xs === alignTo) continue
        var delta = alignToMin - minValue(xs)
        if (i % 2 != 0) delta = alignToMax - maxValue(xs)
        if (delta != 0.0) xss[i] = mapPositions(xs) { it + delta }
    }
}

/** The mean of the two median coordinates of each node. */
private fun balance(xss: ArrayList<Positions>, align: Align?): Positions {
    val result = linkedStringMapOf<Double>()
    for (v in xss[0].keys) {
        if (align != null) {
            result[v] = xss[align.ordinal][v]!!
            continue
        }
        val xs = ArrayList<Double>()
        for (alignment in xss) xs.add(alignment[v] ?: 0.0)
        xs.sortWith { a, b -> if (a < b) -1 else if (a > b) 1 else 0 }
        result[v] = (xs[1] + xs[2]) / 2
    }
    return result
}
