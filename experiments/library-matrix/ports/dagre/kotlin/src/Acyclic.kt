package dagre

object Acyclic {
    /** Reverses the back edges of a depth-first walk. */
    fun run(g: LayoutGraph, ids: Ids) {
        for (e in dfsFas(g)) {
            val label = g.edge(e)
            g.removeEdge(e)
            label.forwardName = e.name
            label.reversed = true
            g.setEdge(e.w, e.v, label, ids.unique("rev"))
        }
    }

    private fun dfsFas(g: LayoutGraph): ArrayList<Edge> {
        val fas = ArrayList<Edge>()
        val stack = stringSetOf()
        val visited = stringSetOf()

        fun dfs(v: String) {
            if (!visited.add(v)) return
            stack.add(v)
            for (e in g.outEdges(v)) if (stack.contains(e.w)) fas.add(e) else dfs(e.w)
            stack.remove(v)
        }

        for (v in g.sources()) dfs(v)
        for (v in g.nodes()) dfs(v)
        return fas
    }

    fun undo(g: LayoutGraph) {
        for (e in g.edges()) {
            val label = g.edge(e)
            if (label.reversed) {
                g.removeEdge(e)
                val forwardName = label.forwardName
                label.reversed = false
                label.forwardName = null
                g.setEdge(e.w, e.v, label, forwardName)
            }
        }
    }
}
