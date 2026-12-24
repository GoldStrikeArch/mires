package dagre

private class Range(val low: Int, val lim: Int)

/**
 * Gives each dummy node the cluster that its edge crosses at that rank. In a flat graph the path
 * between the end points is the root alone, and the walk along the chains finds no parent.
 */
fun parentDummyChains(g: LayoutGraph) {
    val postorderNums = postorderRanges(g)
    for (chain in g.label.dummyChains) {
        var v = chain
        val edgeObj = g.node(v).edgeObj!!
        val path = findPath(g, postorderNums, edgeObj.v, edgeObj.w)
        while (v != edgeObj.w) {
            val node = g.node(v)
            for (parent in path) check(parent == null || node.rank == null) { "clusters are not supported" }
            v = g.successors(v)[0]
        }
    }
}

/** The path from [v] to [w] through their lowest common ancestor; null is the root. */
private fun findPath(g: LayoutGraph, postorderNums: LinkedHashMap<String, Range>, v: String, w: String): ArrayList<String?> {
    val vPath = ArrayList<String?>()
    val wPath = ArrayList<String?>()
    val vRange = postorderNums[v]!!
    val wRange = postorderNums[w]!!
    val low = minOf(vRange.low, wRange.low)
    val lim = maxOf(vRange.lim, wRange.lim)

    // Traverse up from v to find the lowest common ancestor.
    var parent = g.parent(v)
    vPath.add(parent)
    while (parent != null) {
        val range = postorderNums[parent]!!
        if (range.low <= low && lim <= range.lim) break
        parent = g.parent(parent)
        vPath.add(parent)
    }
    val lca = parent

    // Traverse from w to the lowest common ancestor.
    var wParent = g.parent(w)
    while (wParent != lca) {
        wPath.add(wParent)
        wParent = g.parent(wParent!!)
    }
    wPath.reverse()
    vPath.addAll(wPath)
    return vPath
}

private fun postorderRanges(g: LayoutGraph): LinkedHashMap<String, Range> {
    val result = linkedStringMapOf<Range>()
    var lim = 0
    fun dfs(v: String) {
        val low = lim
        for (child in g.children(v)) dfs(child)
        result[v] = Range(low, lim++)
    }
    for (v in g.children(ROOT_ID)) dfs(v)
    return result
}
