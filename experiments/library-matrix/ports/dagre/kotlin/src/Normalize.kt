package dagre

object Normalize {
    /** Breaks every long edge into segments of one rank, joined by dummy nodes. */
    fun run(g: LayoutGraph, ids: Ids) {
        g.label.dummyChains = ArrayList()
        for (e in g.edges()) normalizeEdge(g, ids, e)
    }

    private fun normalizeEdge(g: LayoutGraph, ids: Ids, e: Edge) {
        var v = e.v
        var vRank = g.node(v).rank!!
        val w = e.w
        val wRank = g.node(w).rank!!
        val name = e.name
        val edgeLabel = g.edge(e)
        val labelRank = edgeLabel.labelRank

        if (wRank == vRank + 1) return
        g.removeEdge(e)

        var i = 0
        vRank++
        while (vRank < wRank) {
            edgeLabel.points = ArrayList()
            val attrs = NodeLabel(rank = vRank, edgeObj = e, edgeLabel = edgeLabel)
            val dummy = addDummyNode(g, ids, Dummy.EDGE, attrs, "_d")
            if (vRank == labelRank) {
                attrs.width = edgeLabel.width
                attrs.height = edgeLabel.height
                attrs.dummy = Dummy.EDGE_LABEL
                attrs.labelpos = edgeLabel.labelpos
            }
            g.setEdge(v, dummy, EdgeLabel(weight = edgeLabel.weight), name)
            if (i == 0) g.label.dummyChains.add(dummy)
            v = dummy
            i++
            vRank++
        }
        g.setEdge(v, w, EdgeLabel(weight = edgeLabel.weight), name)
    }

    fun undo(g: LayoutGraph) {
        for (chain in g.label.dummyChains) {
            var v = chain
            var node = g.node(v)
            val origLabel = node.edgeLabel!!
            val edgeObj = node.edgeObj!!
            g.setEdge(edgeObj.v, edgeObj.w, origLabel, edgeObj.name)
            while (node.dummy != null) {
                val w = g.successors(v)[0]
                g.removeNode(v)
                origLabel.points!!.add(Point(node.x!!, node.y!!))
                if (node.dummy == Dummy.EDGE_LABEL) {
                    origLabel.x = node.x
                    origLabel.y = node.y
                    origLabel.width = node.width
                    origLabel.height = node.height
                }
                v = w
                node = g.node(v)
            }
        }
    }
}
