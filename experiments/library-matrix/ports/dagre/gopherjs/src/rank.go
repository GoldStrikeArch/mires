// The network simplex ranker of Gansner, et al., "A Technique for Drawing Directed Graphs".

package main

// RankEdge is the label of an edge that stands for all edges between its nodes.
type RankEdge struct {
	weight float64
	minlen int
}

type RankGraph = Graph[*GraphLabel, *NodeLabel, *RankEdge]

type TreeNode struct {
	low, lim int
	parent   string
}

type TreeEdge struct {
	cutvalue float64
}

type Tree = Graph[none, *TreeNode, *TreeEdge]

func networkSimplex(graph *LayoutGraph) {
	g := simplify(graph)
	longestPath(g)
	t := feasibleTree(g)
	initLowLimValues(t)
	initCutValues(t, g)
	for e := leaveEdge(t); e != nil; e = leaveEdge(t) {
		exchangeEdges(t, g, e, enterEdge(t, g, e))
	}
}

func simplify(g *LayoutGraph) *RankGraph {
	simplified := newGraph[*GraphLabel, *NodeLabel, *RankEdge](g.label, graphOptions{})
	for _, v := range g.nodes() {
		simplified.setNode(v, g.node(v))
	}
	for _, e := range g.edges() {
		weight, minlen := 0.0, 1
		if simple := simplified.findEdge(e.v, e.w); simple != nil {
			weight, minlen = simple.label.weight, simple.label.minlen
		}
		label := g.edge(e)
		if label.minlen > minlen {
			minlen = label.minlen
		}
		simplified.setEdge(e.v, e.w, &RankEdge{weight + label.weight, minlen}, "")
	}
	return simplified
}

// longestPath pushes every node to the lowest rank that its out-edges allow.
func longestPath(g *RankGraph) {
	visited := make(stringSet)
	for _, v := range g.sources() {
		longestPathFrom(g, visited, v)
	}
}

func longestPathFrom(g *RankGraph, visited stringSet, v string) int {
	label := g.node(v)
	if visited[v] {
		return label.rank
	}
	visited[v] = true
	outEdges := g.outEdges(v)
	ranks := make([]int, len(outEdges))
	for i, e := range outEdges {
		ranks[i] = longestPathFrom(g, visited, e.w) - g.edge(e).minlen
	}
	rank := 0
	if len(ranks) > 0 {
		rank = minOf(ranks)
	}
	label.rank = rank
	label.hasRank = true
	return rank
}

func slack(g *RankGraph, e *Edge) int {
	return g.node(e.w).rank - g.node(e.v).rank - g.edge(e).minlen
}

// --- feasible tree

func feasibleTree(g *RankGraph) *Tree {
	tree := newGraph[none, *TreeNode, *TreeEdge](nil, graphOptions{undirected: true})
	start := g.nodes()[0]
	size := g.nodeCount
	tree.setNode(start, &TreeNode{})
	for tightTree(tree, g) < size {
		edge := findMinSlackEdge(tree, g)
		if edge == nil {
			break
		}
		delta := slack(g, edge)
		if !tree.hasNode(edge.v) {
			delta = -delta
		}
		shiftRanks(tree, g, delta)
	}
	return tree
}

// tightTree adds the nodes that tight edges connect to the tree, and returns its size.
func tightTree(tree *Tree, g *RankGraph) int {
	for _, v := range tree.nodes() {
		growTightTree(tree, g, v)
	}
	return tree.nodeCount
}

func growTightTree(tree *Tree, g *RankGraph, v string) {
	for _, e := range g.nodeEdges(v) {
		w := e.v
		if v == w {
			w = e.w
		}
		if !tree.hasNode(w) && slack(g, e) == 0 {
			tree.setNode(w, &TreeNode{})
			tree.setEdge(v, w, &TreeEdge{}, "")
			growTightTree(tree, g, w)
		}
	}
}

// findMinSlackEdge returns the edge with the smallest slack that is incident on the tree, or nil.
func findMinSlackEdge(tree *Tree, g *RankGraph) *Edge {
	min := 0
	var result *Edge
	for _, e := range g.edges() {
		if tree.hasNode(e.v) != tree.hasNode(e.w) {
			edgeSlack := slack(g, e)
			if result == nil || edgeSlack < min {
				min = edgeSlack
				result = e
			}
		}
	}
	return result
}

func shiftRanks(tree *Tree, g *RankGraph, delta int) {
	for _, v := range tree.nodes() {
		g.node(v).rank += delta
	}
}

// --- network simplex

// initCutValues initializes the cut values of all edges in the tree.
func initCutValues(tree *Tree, g *RankGraph) {
	visited := tree.traverse(tree.nodes(), true)
	for _, v := range visited[:len(visited)-1] {
		assignCutValue(tree, g, v)
	}
}

func assignCutValue(tree *Tree, g *RankGraph, child string) {
	parent := tree.node(child).parent
	tree.findEdge(child, parent).label.cutvalue = calcCutValue(tree, g, child)
}

// calcCutValue returns the cut value of the edge between child and its parent, from those of the
// child's edges.
func calcCutValue(tree *Tree, g *RankGraph, child string) float64 {
	parent := tree.node(child).parent
	// True if the child is on the tail end of the edge in the directed graph.
	childIsTail := true
	graphEdge := g.findEdge(child, parent)
	if graphEdge == nil {
		childIsTail = false
		graphEdge = g.findEdge(parent, child)
	}
	cutValue := graphEdge.label.weight

	inEdges, outEdges := g.inEdges(child), g.outEdges(child)
	inCount := len(inEdges)
	total := inCount + len(outEdges)
	for i := 0; i < total; i++ {
		var edge *Edge
		if i < inCount {
			edge = inEdges[i]
		} else {
			edge = outEdges[i-inCount]
			// A self loop is in both lists.
			if edge.w == child {
				continue
			}
		}
		isOutEdge := edge.v == child
		other := edge.v
		if isOutEdge {
			other = edge.w
		}
		if other == parent {
			continue
		}
		pointsToHead := isOutEdge == childIsTail
		otherWeight := g.edge(edge).weight
		if pointsToHead {
			cutValue += otherWeight
		} else {
			cutValue -= otherWeight
		}
		if treeEdge := tree.findEdge(child, other); treeEdge != nil {
			otherCutValue := treeEdge.label.cutvalue
			if pointsToHead {
				cutValue -= otherCutValue
			} else {
				cutValue += otherCutValue
			}
		}
	}
	return cutValue
}

func initLowLimValues(tree *Tree) {
	assignLowLim(tree, make(stringSet), 1, tree.nodes()[0], "")
}

func assignLowLim(tree *Tree, visited stringSet, low int, v, parent string) int {
	nextLim := low
	label := tree.node(v)
	visited[v] = true
	for _, w := range tree.neighbors(v) {
		if !visited[w] {
			nextLim = assignLowLim(tree, visited, nextLim, w, v)
		}
	}
	label.low = low
	label.lim = nextLim
	label.parent = parent
	return nextLim + 1
}

// leaveEdge returns a tree edge with a negative cut value, or nil.
func leaveEdge(tree *Tree) *Edge {
	for _, e := range tree.edges() {
		if tree.edge(e).cutvalue < 0 {
			return e
		}
	}
	return nil
}

func enterEdge(tree *Tree, g *RankGraph, edge *Edge) *Edge {
	// Orient the tree edge as in the directed graph: v is the tail, w the head.
	v, w := edge.v, edge.w
	if !g.hasEdge(v, w) {
		v, w = w, v
	}
	vLabel, wLabel := tree.node(v), tree.node(w)
	tailLabel := vLabel
	flip := false
	// If the root is in the tail of the edge then flip the logic that checks for the head and tail
	// nodes in the candidates below.
	if vLabel.lim > wLabel.lim {
		tailLabel = wLabel
		flip = true
	}

	var candidates []*Edge
	for _, e := range g.edges() {
		if flip == isDescendant(tree.node(e.v), tailLabel) && flip != isDescendant(tree.node(e.w), tailLabel) {
			candidates = append(candidates, e)
		}
	}
	min := candidates[0]
	for i := 1; i < len(candidates); i++ {
		if slack(g, candidates[i]) < slack(g, min) {
			min = candidates[i]
		}
	}
	return min
}

func exchangeEdges(t *Tree, g *RankGraph, e, f *Edge) {
	t.removeEdge(e)
	t.setEdge(f.v, f.w, &TreeEdge{}, "")
	initLowLimValues(t)
	initCutValues(t, g)
	updateRanks(t, g)
}

func updateRanks(t *Tree, g *RankGraph) {
	root := ""
	for _, v := range t.nodes() {
		if t.node(v).parent == "" {
			root = v
			break
		}
	}
	if root == "" {
		return
	}
	for _, v := range t.traverse([]string{root}, false)[1:] {
		parent := t.node(v).parent
		edge := g.findEdge(v, parent)
		flipped := false
		if edge == nil {
			edge = g.findEdge(parent, v)
			flipped = true
		}
		rank := g.node(parent).rank
		if flipped {
			rank += edge.label.minlen
		} else {
			rank -= edge.label.minlen
		}
		g.node(v).rank = rank
	}
}

// isDescendant tells whether the node with this label is in the subtree of the node with the root
// label.
func isDescendant(label, root *TreeNode) bool {
	return root.low <= label.lim && label.lim <= root.lim
}
