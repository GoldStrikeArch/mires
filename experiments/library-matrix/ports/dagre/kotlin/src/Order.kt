// Orders the nodes of each rank to reduce edge crossings: sweeps over the layers by barycenter.
package dagre

private class LayerEdge(val weight: Double)

/**
 * One rank with its neighbours in the adjacent rank, below a root whose name is the label. The node
 * labels are those of the layout graph; the root has none.
 */
private typealias LayerGraph = Graph<String, NodeLabel, LayerEdge>

/** Constraints between clusters; it stays empty in a flat graph. */
private typealias ConstraintGraph = Graph<Unit, Any, Unit>

/** Keeps the node [left] to the left of the node [right]. */
class Constraint(val left: String, val right: String)

fun order(g: LayoutGraph, ids: Ids, constraints: List<Constraint>, oldNodes: NodeMap? = null) {
    val max = maxRank(g)
    val downLayerGraphs = buildLayerGraphs(g, ids, (1..max).toList(), true)
    val upLayerGraphs = buildLayerGraphs(g, ids, (max downTo 0).toList(), false)

    var layering = initOrder(g, oldNodes)
    assignOrder(g, layering)

    var bestCC = Double.POSITIVE_INFINITY
    var best = layering
    var i = 0
    var lastBest = 0
    while (lastBest < 4) {
        sweepLayerGraphs(if (i % 2 != 0) downLayerGraphs else upLayerGraphs, i % 4 >= 2, constraints, oldNodes)
        layering = buildLayerMatrix(g)
        val cc = crossCount(g, layering)
        if (cc < bestCC) {
            lastBest = 0
            best = ArrayList(layering)
            bestCC = cc
        } else if (cc == bestCC) {
            best = layering.mapTo(ArrayList()) { ArrayList(it) }
        }
        i++
        lastBest++
    }
    assignOrder(g, best)
}

private fun assignOrder(g: LayoutGraph, layering: ArrayList<ArrayList<String>>) {
    for (layer in layering) for (i in 0 until layer.size) g.node(layer[i]).order = i
}

// --- layer graphs

private fun buildLayerGraphs(g: LayoutGraph, ids: Ids, ranks: List<Int>, inEdges: Boolean): ArrayList<LayerGraph> {
    val nodesByRank = LinkedHashMap<Int, ArrayList<String>>()
    for (v in g.nodes()) {
        val node = g.node(v)
        val rank = node.rank
        if (rank != null) nodesByRank.getOrPut(rank) { ArrayList() }.add(v)
        check(node.minRank == null) { "clusters are not supported" }
    }
    return ranks.mapTo(ArrayList()) { buildLayerGraph(g, ids, it, inEdges, nodesByRank[it] ?: ArrayList()) }
}

private fun buildLayerGraph(
    g: LayoutGraph, ids: Ids, rank: Int, inEdges: Boolean, nodesWithRank: ArrayList<String>,
): LayerGraph {
    val root = createRootNode(g, ids)
    val result = LayerGraph(root, compound = true, defaultNodeLabel = { v -> g.nodeOrNull(v) })
    for (v in nodesWithRank) {
        val node = g.node(v)
        val parent = g.parent(v)
        if (node.rank == rank) {
            result.ensureNode(v)
            result.setParent(v, parent ?: root)
            // This assumes we have only short edges!
            for (e in if (inEdges) g.inEdges(v) else g.outEdges(v)) {
                val u = if (e.v == v) e.w else e.v
                val edge = result.edge(u, v)
                val weight = if (edge != null) edge.weight else 0.0
                result.setEdge(u, v, LayerEdge(g.edge(e).weight + weight))
            }
            check(node.minRank == null) { "clusters are not supported" }
        }
    }
    return result
}

private fun createRootNode(g: LayoutGraph, ids: Ids): String {
    var v = ids.unique("_root")
    while (g.hasNode(v)) v = ids.unique("_root")
    return v
}

// --- initial order

/** Assigns an initial order by a depth-first walk from the nodes with the smallest rank. */
private fun initOrder(g: LayoutGraph, oldNodes: NodeMap?): ArrayList<ArrayList<String>> {
    val visited = stringSetOf()
    val simpleNodes = g.nodes().filterTo(ArrayList()) { g.children(it).isEmpty() }
    val max = maxOf(simpleNodes.mapTo(ArrayList()) { g.node(it).rank!! })
    val layers = ArrayList<ArrayList<String>>()
    for (rank in 0..max) layers.add(ArrayList())

    fun dfs(v: String) {
        if (!visited.add(v)) return
        layers[g.node(v).rank!!].add(v)
        val successors = ArrayList(g.successors(v))
        successors.sortWith { a, b -> compareByOldOrder(oldNodes, g.node(a), g.node(b)) }
        for (w in successors) dfs(w)
    }

    simpleNodes.sortWith { a, b -> g.node(a).rank!! - g.node(b).rank!! }
    for (v in simpleNodes) dfs(v)
    return layers
}

// --- crossings

/** The weighted number of edge crossings between adjacent layers. */
private fun crossCount(g: LayoutGraph, layering: ArrayList<ArrayList<String>>): Double {
    var cc = 0.0
    for (i in 1 until layering.size) cc += twoLayerCrossCount(g, layering[i - 1], layering[i])
    return cc
}

private class SouthEntry(val pos: Int, val weight: Double)

private fun twoLayerCrossCount(g: LayoutGraph, northLayer: ArrayList<String>, southLayer: ArrayList<String>): Double {
    // Sort all of the edges between the north and south layers by their position in the north layer
    // and then the south. Map these edges to the position of their head in the south layer.
    val southPos = linkedStringMapOf<Int>()
    for (i in 0 until southLayer.size) southPos[southLayer[i]] = i
    val southEntries = ArrayList<SouthEntry>()
    for (v in northLayer) {
        val entries = g.outEdges(v).mapTo(ArrayList()) { SouthEntry(southPos[it.w]!!, g.edge(it).weight) }
        entries.sortWith { a, b -> a.pos - b.pos }
        southEntries.addAll(entries)
    }

    // Build the accumulator tree
    var firstIndex = 1
    while (firstIndex < southLayer.size) firstIndex = firstIndex shl 1
    val treeSize = 2 * firstIndex - 1
    firstIndex -= 1
    val tree = DoubleArray(treeSize)

    // Calculate the weighted crossings
    var cc = 0.0
    for (entry in southEntries) {
        var index = entry.pos + firstIndex
        tree[index] += entry.weight
        var weightSum = 0.0
        while (index > 0) {
            if (index and 1 != 0) weightSum += tree[index + 1]
            index = (index - 1) shr 1
            tree[index] += entry.weight
        }
        cc += entry.weight * weightSum
    }
    return cc
}

// --- sweeps

private fun sweepLayerGraphs(
    layerGraphs: ArrayList<LayerGraph>, biasRight: Boolean, constraints: List<Constraint>, oldNodes: NodeMap?,
) {
    val cg = ConstraintGraph(Unit)
    for (lg in layerGraphs) {
        for (constraint in constraints) cg.setEdge(constraint.left, constraint.right, Unit)
        val sorted = sortSubgraph(lg, lg.label, cg, oldNodes, biasRight)
        for (i in 0 until sorted.vs.size) lg.node(sorted.vs[i]).order = i
        addSubgraphConstraints(lg, cg, sorted.vs)
    }
}

private fun addSubgraphConstraints(g: LayerGraph, cg: ConstraintGraph, vs: ArrayList<String>) {
    val prev = linkedStringMapOf<String>()
    var rootPrev: String? = null
    for (v in vs) {
        var child = g.parent(v)
        while (child != null) {
            val parent = g.parent(child)
            val prevChild: String?
            if (parent != null) {
                prevChild = prev[parent]
                prev[parent] = child
            } else {
                prevChild = rootPrev
                rootPrev = child
            }
            if (prevChild != null && prevChild != child) {
                cg.setEdge(prevChild, child, Unit)
                break
            }
            child = parent
        }
    }
}

/** A node and the weighted mean position of its neighbours; the mean is null without neighbours. */
private class Barycenter(val v: String, var barycenter: Double?, var weight: Double)

private fun barycenter(g: LayerGraph, movable: ArrayList<String>): ArrayList<Barycenter> =
    movable.mapTo(ArrayList()) { v ->
        val inV = g.inEdges(v)
        if (inV.isEmpty()) {
            Barycenter(v, null, 0.0)
        } else {
            var sum = 0.0
            var weight = 0.0
            for (e in inV) {
                val edgeWeight = g.edge(e).weight
                sum += edgeWeight * g.node(e.v).order
                weight += edgeWeight
            }
            Barycenter(v, sum / weight, weight)
        }
    }

/** Nodes that move as one, with their common barycenter. */
private class Entry(var vs: ArrayList<String>, val i: Int, val barycenter: Double?, val weight: Double)

private class Sorted(val vs: ArrayList<String>, val barycenter: Double?, val weight: Double)

private fun sortSubgraph(
    g: LayerGraph, v: String, cg: ConstraintGraph, oldNodes: NodeMap?, biasRight: Boolean,
): Sorted {
    val movable = g.children(v)
    check(g.nodeOrNull(v)?.minRank == null) { "clusters are not supported" }
    val subgraphs = linkedStringMapOf<Sorted>()
    val barycenters = barycenter(g, movable)
    for (entry in barycenters) {
        if (g.children(entry.v).isEmpty()) continue
        val result = sortSubgraph(g, entry.v, cg, oldNodes, biasRight)
        subgraphs[entry.v] = result
        mergeBarycenters(entry, result)
    }
    val entries = resolveConflicts(barycenters, cg)
    expandSubgraphs(entries, subgraphs)

    // Dummy nodes of parallel edges with the same barycenter stay next to each other.
    val reversedPairs = linkedStringMapOf<Entry>()
    var i = 0
    while (i < entries.size) {
        var j = i + 1
        while (j < entries.size) {
            val barycenterI = entries[i].barycenter
            val barycenterJ = entries[j].barycenter
            if (barycenterI != null && barycenterI != 0.0 && barycenterJ != null && barycenterI == barycenterJ) {
                val nameI = entries[i].vs[0]
                val nameJ = entries[j].vs[0]
                val nodeI = g.node(nameI)
                val nodeJ = g.node(nameJ)
                if (nodeI.dummy == Dummy.EDGE && nodeJ.dummy == Dummy.EDGE &&
                    nodeI.edgeObj!!.v == nodeJ.edgeObj!!.v && nodeI.edgeObj.w == nodeJ.edgeObj.w
                ) {
                    if (nodeI.edgeLabel!!.reversed) {
                        reversedPairs[nameJ] = entries[i]
                        entries.removeAt(i)
                        i--
                        break
                    } else if (!reversedPairs.containsKey(nameI)) {
                        reversedPairs[nameI] = entries[j]
                        entries.removeAt(j)
                        j--
                    }
                }
            }
            j++
        }
        i++
    }
    return sort(entries, reversedPairs, oldNodes, g, biasRight)
}

private fun mergeBarycenters(target: Barycenter, other: Sorted) {
    val barycenter = target.barycenter
    val otherBarycenter = other.barycenter ?: return
    if (barycenter != null) {
        target.barycenter =
            (barycenter * target.weight + otherBarycenter * other.weight) / (target.weight + other.weight)
        target.weight += other.weight
    } else {
        target.barycenter = otherBarycenter
        target.weight = other.weight
    }
}

/** Replaces each cluster in the entries by its sorted nodes. */
private fun expandSubgraphs(entries: ArrayList<Entry>, subgraphs: LinkedHashMap<String, Sorted>) {
    for (entry in entries) {
        val vs = ArrayList<String>()
        for (v in entry.vs) {
            val subgraph = subgraphs[v]
            if (subgraph != null) vs.addAll(subgraph.vs) else vs.add(v)
        }
        entry.vs = vs
    }
}

private class ConflictEntry(var vs: ArrayList<String>, var i: Int, var barycenter: Double?, var weight: Double) {
    var indegree = 0
    val incoming = ArrayList<ConflictEntry>()
    val out = ArrayList<ConflictEntry>()
    var merged = false
}

/** Merges entries whose barycenters contradict the constraints. */
private fun resolveConflicts(entries: ArrayList<Barycenter>, cg: ConstraintGraph): ArrayList<Entry> {
    val mappedEntries = linkedStringMapOf<ConflictEntry>()
    for (i in 0 until entries.size) {
        val entry = entries[i]
        mappedEntries[entry.v] = ConflictEntry(arrayListOf(entry.v), i, entry.barycenter, entry.weight)
    }
    for (e in cg.edges()) {
        val entryV = mappedEntries[e.v]
        val entryW = mappedEntries[e.w]
        if (entryV != null && entryW != null) {
            entryW.indegree++
            entryV.out.add(entryW)
        }
    }
    val sourceSet = mappedEntries.values.filterTo(ArrayList()) { it.indegree == 0 }
    return doResolveConflicts(sourceSet)
}

private fun doResolveConflicts(sourceSet: ArrayList<ConflictEntry>): ArrayList<Entry> {
    val entries = ArrayList<ConflictEntry>()
    while (sourceSet.size > 0) {
        val entry = sourceSet.removeAt(sourceSet.size - 1)
        entries.add(entry)
        entry.incoming.reverse()
        for (u in entry.incoming) {
            if (u.merged) continue
            val uBarycenter = u.barycenter
            val barycenter = entry.barycenter
            if (uBarycenter == null || barycenter == null || uBarycenter >= barycenter) mergeEntries(entry, u)
        }
        for (w in entry.out) {
            w.incoming.add(entry)
            if (--w.indegree == 0) sourceSet.add(w)
        }
    }
    val result = ArrayList<Entry>()
    for (entry in entries) if (!entry.merged) result.add(Entry(entry.vs, entry.i, entry.barycenter, entry.weight))
    return result
}

private fun mergeEntries(target: ConflictEntry, source: ConflictEntry) {
    var sum = 0.0
    var weight = 0.0
    if (target.weight != 0.0) {
        sum += target.barycenter!! * target.weight
        weight += target.weight
    }
    if (source.weight != 0.0) {
        sum += source.barycenter!! * source.weight
        weight += source.weight
    }
    val vs = ArrayList(source.vs)
    vs.addAll(target.vs)
    target.vs = vs
    target.barycenter = sum / weight
    target.weight = weight
    target.i = minOf(source.i, target.i)
    source.merged = true
}

private fun sort(
    entries: ArrayList<Entry>, reversedPairs: LinkedHashMap<String, Entry>, oldNodes: NodeMap?, g: LayerGraph,
    biasRight: Boolean,
): Sorted {
    val sortable = ArrayList<Entry>()
    val unsortable = ArrayList<Entry>()
    for (entry in entries) if (entry.barycenter != null) sortable.add(entry) else unsortable.add(entry)
    unsortable.sortWith { a, b -> b.i - a.i }
    sortable.sortWith { a, b -> compareEntries(a, b, g, oldNodes, biasRight) }
    for ((key, value) in reversedPairs) {
        val keyIndex = sortable.indexOfFirst { it.vs[0] == key }
        sortable.add(keyIndex + 1, value)
    }

    val vs = ArrayList<ArrayList<String>>()
    var sum = 0.0
    var weight = 0.0
    var vsIndex = consumeUnsortable(vs, unsortable, 0)
    for (entry in sortable) {
        vsIndex += entry.vs.size
        vs.add(entry.vs)
        sum += entry.barycenter!! * entry.weight
        weight += entry.weight
        vsIndex = consumeUnsortable(vs, unsortable, vsIndex)
    }
    val flat = ArrayList<String>()
    for (part in vs) flat.addAll(part)
    return if (weight != 0.0) Sorted(flat, sum / weight, weight) else Sorted(flat, null, 0.0)
}

private fun compareEntries(a: Entry, b: Entry, g: LayerGraph, oldNodes: NodeMap?, biasRight: Boolean): Int {
    val barycenterA = a.barycenter!!
    val barycenterB = b.barycenter!!
    if (barycenterA < barycenterB) return -1
    if (barycenterA > barycenterB) return 1
    val byOldOrder = compareByOldOrder(oldNodes, g.node(a.vs[0]), g.node(b.vs[0]))
    if (byOldOrder != 0) return byOldOrder
    return if (!biasRight) a.i - b.i else b.i - a.i
}

private fun consumeUnsortable(vs: ArrayList<ArrayList<String>>, unsortable: ArrayList<Entry>, start: Int): Int {
    var index = start
    while (unsortable.size > 0 && unsortable[unsortable.size - 1].i <= index) {
        vs.add(unsortable.removeAt(unsortable.size - 1).vs)
        index++
    }
    return index
}
