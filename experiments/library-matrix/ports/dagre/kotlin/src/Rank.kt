// The network simplex ranker of Gansner, et al., "A Technique for Drawing Directed Graphs".
package dagre

/** The label of an edge that stands for all edges between its nodes. */
private class RankEdge(val weight: Double, val minlen: Int)

private typealias RankGraph = Graph<GraphLabel, NodeLabel, RankEdge>

private class TreeNode {
    var low = 0
    var lim = 0
    var parent: String? = null
}

private class TreeEdge {
    var cutvalue = 0.0
}

private typealias Tree = Graph<Unit, TreeNode, TreeEdge>

fun networkSimplex(graph: LayoutGraph) {
    val g = simplify(graph)
    longestPath(g)
    val t = feasibleTree(g)
    initLowLimValues(t)
    initCutValues(t, g)
    while (true) {
        val e = leaveEdge(t) ?: break
        exchangeEdges(t, g, e, enterEdge(t, g, e))
    }
}

private fun simplify(g: LayoutGraph): RankGraph {
    val simplified = RankGraph(g.label)
    for (v in g.nodes()) simplified.setNode(v, g.node(v))
    for (e in g.edges()) {
        val simple = simplified.edge(e.v, e.w) ?: RankEdge(0.0, 1)
        val label = g.edge(e)
        simplified.setEdge(e.v, e.w, RankEdge(simple.weight + label.weight, maxOf(simple.minlen, label.minlen)))
    }
    return simplified
}

/** Pushes every node to the lowest rank that its out-edges allow. */
private fun longestPath(g: RankGraph) {
    val visited = stringSetOf()
    fun dfs(v: String): Int {
        val label = g.node(v)
        if (!visited.add(v)) return label.rank!!
        val ranks = g.outEdges(v).mapTo(ArrayList()) { dfs(it.w) - g.edge(it).minlen }
        val rank = if (ranks.isEmpty()) 0 else minOf(ranks)
        label.rank = rank
        return rank
    }
    for (v in g.sources()) dfs(v)
}

private fun slack(g: RankGraph, e: Edge): Int = g.node(e.w).rank!! - g.node(e.v).rank!! - g.edge(e).minlen

// --- feasible tree

private fun feasibleTree(g: RankGraph): Tree {
    val tree = Tree(Unit, directed = false)
    val start = g.nodes()[0]
    val size = g.nodeCount
    tree.setNode(start, TreeNode())
    while (tightTree(tree, g) < size) {
        val edge = findMinSlackEdge(tree, g) ?: break
        val delta = if (tree.hasNode(edge.v)) slack(g, edge) else -slack(g, edge)
        shiftRanks(tree, g, delta)
    }
    return tree
}

/** Adds the nodes that tight edges connect to the tree; returns its size. */
private fun tightTree(tree: Tree, g: RankGraph): Int {
    fun dfs(v: String) {
        for (e in g.nodeEdges(v)) {
            val edgeV = e.v
            val w = if (v == edgeV) e.w else edgeV
            if (!tree.hasNode(w) && slack(g, e) == 0) {
                tree.setNode(w, TreeNode())
                tree.setEdge(v, w, TreeEdge())
                dfs(w)
            }
        }
    }
    for (v in tree.nodes()) dfs(v)
    return tree.nodeCount
}

/** The edge with the smallest slack that is incident on the tree. */
private fun findMinSlackEdge(tree: Tree, g: RankGraph): Edge? {
    var min = 0
    var result: Edge? = null
    for (e in g.edges()) {
        if (tree.hasNode(e.v) != tree.hasNode(e.w)) {
            val slack = slack(g, e)
            if (result == null || slack < min) {
                min = slack
                result = e
            }
        }
    }
    return result
}

private fun shiftRanks(tree: Tree, g: RankGraph, delta: Int) {
    for (v in tree.nodes()) {
        val node = g.node(v)
        node.rank = node.rank!! + delta
    }
}

// --- network simplex

/** Initializes cut values for all edges in the tree. */
private fun initCutValues(tree: Tree, g: RankGraph) {
    val visited = postorder(tree, tree.nodes())
    for (v in visited.subList(0, visited.size - 1)) assignCutValue(tree, g, v)
}

private fun assignCutValue(tree: Tree, g: RankGraph, child: String) {
    val parent = tree.node(child).parent!!
    tree.edge(child, parent)!!.cutvalue = calcCutValue(tree, g, child)
}

/** The cut value of the edge between [child] and its parent, from those of the child's edges. */
private fun calcCutValue(tree: Tree, g: RankGraph, child: String): Double {
    val parent = tree.node(child).parent!!
    // True if the child is on the tail end of the edge in the directed graph.
    var childIsTail = true
    var graphEdge = g.edge(child, parent)
    if (graphEdge == null) {
        childIsTail = false
        graphEdge = g.edge(parent, child)!!
    }
    var cutValue = graphEdge.weight

    val inEdges = g.inEdges(child)
    val outEdges = g.outEdges(child)
    val inCount = inEdges.size
    for (i in 0 until inCount + outEdges.size) {
        val edge = if (i < inCount) inEdges[i] else outEdges[i - inCount]
        val isOutEdge = edge.v == child
        // A self loop is in both lists.
        if (i >= inCount && edge.w == child) continue
        val other = if (isOutEdge) edge.w else edge.v
        if (other != parent) {
            val pointsToHead = isOutEdge == childIsTail
            val otherWeight = g.edge(edge).weight
            cutValue += if (pointsToHead) otherWeight else -otherWeight
            val treeEdge = tree.edge(child, other)
            if (treeEdge != null) {
                val otherCutValue = treeEdge.cutvalue
                cutValue += if (pointsToHead) -otherCutValue else otherCutValue
            }
        }
    }
    return cutValue
}

private fun initLowLimValues(tree: Tree) {
    dfsAssignLowLim(tree, stringSetOf(), 1, tree.nodes()[0], null)
}

private fun dfsAssignLowLim(tree: Tree, visited: HashSet<String>, firstLim: Int, v: String, parent: String?): Int {
    var nextLim = firstLim
    val label = tree.node(v)
    visited.add(v)
    for (w in tree.neighbors(v)) {
        if (!visited.contains(w)) nextLim = dfsAssignLowLim(tree, visited, nextLim, w, v)
    }
    label.low = firstLim
    label.lim = nextLim++
    label.parent = parent
    return nextLim
}

private fun leaveEdge(tree: Tree): Edge? {
    for (e in tree.edges()) if (tree.edge(e).cutvalue < 0) return e
    return null
}

private fun enterEdge(tree: Tree, g: RankGraph, edge: Edge): Edge {
    var v = edge.v
    var w = edge.w
    // Orient the tree edge as in the directed graph: v is the tail, w the head.
    if (!g.hasEdge(v, w)) {
        v = edge.w
        w = edge.v
    }
    val vLabel = tree.node(v)
    val wLabel = tree.node(w)
    // If the root is in the tail of the edge then flip the logic that checks for the head and tail
    // nodes in the candidates below.
    val flip = vLabel.lim > wLabel.lim
    val tailLabel = if (flip) wLabel else vLabel

    val candidates = g.edges().filterTo(ArrayList()) { e ->
        flip == isDescendant(tree.node(e.v), tailLabel) && flip != isDescendant(tree.node(e.w), tailLabel)
    }
    var min = candidates[0]
    for (i in 1 until candidates.size) if (slack(g, candidates[i]) < slack(g, min)) min = candidates[i]
    return min
}

private fun exchangeEdges(t: Tree, g: RankGraph, e: Edge, f: Edge) {
    t.removeEdge(e)
    t.setEdge(f.v, f.w, TreeEdge())
    initLowLimValues(t)
    initCutValues(t, g)
    updateRanks(t, g)
}

private fun updateRanks(t: Tree, g: RankGraph) {
    val root = t.nodes().find { t.node(it).parent == null } ?: return
    val vs = preorder(t, arrayListOf(root))
    for (v in vs.subList(1, vs.size)) {
        val parent = t.node(v).parent!!
        var edge = g.edge(v, parent)
        var flipped = false
        if (edge == null) {
            edge = g.edge(parent, v)!!
            flipped = true
        }
        g.node(v).rank = g.node(parent).rank!! + (if (flipped) edge.minlen else -edge.minlen)
    }
}

/** True if the node with [label] is in the subtree of the node with [root]. */
private fun isDescendant(label: TreeNode, root: TreeNode): Boolean = root.low <= label.lim && label.lim <= root.lim
