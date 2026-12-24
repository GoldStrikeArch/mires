package main

// addNestingGraph connects all nodes to one root, so that the graph is connected for the ranker.
func addNestingGraph(g *LayoutGraph, ids *Ids) {
	root := addDummyNode(g, ids, dummyRoot, &NodeLabel{}, "_root")
	height := maxOf(treeDepths(g).values()) - 1
	nodeSep := 2*height + 1
	g.label.nestingRoot = root

	// Multiply minlen by nodeSep to align nodes on non-border ranks.
	for _, e := range g.edges() {
		g.edge(e).minlen *= nodeSep
	}
	weight := sumWeights(g) + 1
	for _, child := range g.children(rootParent) {
		connect(g, root, nodeSep, weight, child)
	}
	g.label.nodeRankFactor = nodeSep
}

// connect adds an edge from the root to v. The weight is for the edges that keep a cluster together.
func connect(g *LayoutGraph, root string, nodeSep int, weight float64, v string) {
	if len(g.children(v)) > 0 {
		panic(clustersUnsupported)
	}
	if v != root {
		label := newEdgeLabel()
		label.weight = 0
		label.minlen = nodeSep
		g.setEdge(root, v, label, "")
	}
}

func sumWeights(g *LayoutGraph) float64 {
	sum := 0.0
	for _, e := range g.edges() {
		sum += g.edge(e).weight
	}
	return sum
}

func treeDepths(g *LayoutGraph) *orderedMap[int] {
	depths := newOrderedMap[int]()
	for _, v := range g.children(rootParent) {
		assignDepths(g, depths, v, 1)
	}
	return depths
}

func assignDepths(g *LayoutGraph, depths *orderedMap[int], v string, depth int) {
	for _, child := range g.children(v) {
		assignDepths(g, depths, child, depth+1)
	}
	depths.set(v, depth)
}

func removeNestingGraph(g *LayoutGraph) {
	g.removeNode(g.label.nestingRoot)
	g.label.nestingRoot = ""
	for _, e := range g.edges() {
		if g.edge(e).nestingEdge {
			g.removeEdge(e)
		}
	}
}
