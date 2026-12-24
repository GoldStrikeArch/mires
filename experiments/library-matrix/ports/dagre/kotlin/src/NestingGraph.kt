package dagre

object NestingGraph {
    /** Connects all nodes to one root, so that the graph is connected for the ranker. */
    fun run(g: LayoutGraph, ids: Ids) {
        val root = addDummyNode(g, ids, Dummy.ROOT, NodeLabel(), "_root")
        val depths = treeDepths(g)
        val height = maxOf(ArrayList(depths.values)) - 1
        val nodeSep = 2 * height + 1
        g.label.nestingRoot = root

        // Multiply minlen by nodeSep to align nodes on non-border ranks.
        for (e in g.edges()) g.edge(e).minlen *= nodeSep
        val weight = sumWeights(g) + 1
        for (child in g.children(ROOT_ID)) connect(g, root, nodeSep, weight, child)
        g.label.nodeRankFactor = nodeSep
    }

    /** The weight is for the edges that keep a cluster together. */
    @Suppress("UNUSED_PARAMETER")
    private fun connect(g: LayoutGraph, root: String, nodeSep: Int, weight: Double, v: String) {
        check(g.children(v).isEmpty()) { "clusters are not supported" }
        if (v != root) g.setEdge(root, v, EdgeLabel(weight = 0.0, minlen = nodeSep))
    }

    private fun sumWeights(g: LayoutGraph): Double {
        var sum = 0.0
        for (e in g.edges()) sum += g.edge(e).weight
        return sum
    }

    private fun treeDepths(g: LayoutGraph): LinkedHashMap<String, Int> {
        val depths = linkedStringMapOf<Int>()
        fun dfs(v: String, depth: Int) {
            for (child in g.children(v)) dfs(child, depth + 1)
            depths[v] = depth
        }
        for (v in g.children(ROOT_ID)) dfs(v, 1)
        return depths
    }

    fun cleanup(g: LayoutGraph) {
        g.removeNode(g.label.nestingRoot!!)
        g.label.nestingRoot = null
        for (e in g.edges()) if (g.edge(e).nestingEdge) g.removeEdge(e)
    }
}
