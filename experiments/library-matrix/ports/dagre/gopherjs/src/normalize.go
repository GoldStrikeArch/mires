package main

// normalize breaks every long edge into segments of one rank, joined by dummy nodes.
func normalize(g *LayoutGraph, ids *Ids) {
	g.label.dummyChains = nil
	for _, e := range g.edges() {
		normalizeEdge(g, ids, e)
	}
}

func normalizeEdge(g *LayoutGraph, ids *Ids, e *Edge) {
	v, w, name := e.v, e.w, e.name
	vRank, wRank := g.node(v).rank, g.node(w).rank
	edgeLabel := g.edge(e)
	if wRank == vRank+1 {
		return
	}

	g.removeEdge(e)
	first := true
	for vRank++; vRank < wRank; vRank++ {
		edgeLabel.points = []*Point{}
		attrs := &NodeLabel{edgeLabel: edgeLabel, edgeObj: e, hasRank: true, rank: vRank}
		dummy := addDummyNode(g, ids, dummyEdge, attrs, "_d")
		if edgeLabel.hasLabelRank && vRank == edgeLabel.labelRank {
			attrs.width = edgeLabel.width
			attrs.height = edgeLabel.height
			attrs.dummy = dummyEdgeLabel
			attrs.labelpos = edgeLabel.labelpos
		}
		g.setEdge(v, dummy, segmentLabel(edgeLabel.weight), name)
		if first {
			g.label.dummyChains = append(g.label.dummyChains, dummy)
			first = false
		}
		v = dummy
	}
	g.setEdge(v, w, segmentLabel(edgeLabel.weight), name)
}

func segmentLabel(weight float64) *EdgeLabel {
	label := newEdgeLabel()
	label.weight = weight
	return label
}

func undoNormalize(g *LayoutGraph) {
	for _, v := range g.label.dummyChains {
		node := g.node(v)
		origLabel := node.edgeLabel
		g.setEdge(node.edgeObj.v, node.edgeObj.w, origLabel, node.edgeObj.name)
		for node.dummy != "" {
			w := g.successors(v)[0]
			g.removeNode(v)
			origLabel.points = append(origLabel.points, &Point{node.x, node.y})
			if node.dummy == dummyEdgeLabel {
				origLabel.x = node.x
				origLabel.y = node.y
				origLabel.hasPosition = true
				origLabel.width = node.width
				origLabel.height = node.height
			}
			v = w
			node = g.node(v)
		}
	}
}
