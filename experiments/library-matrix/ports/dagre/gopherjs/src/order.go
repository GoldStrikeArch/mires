// Orders the nodes of each rank to reduce edge crossings: sweeps over the layers by barycenter.

package main

import "math"

type LayerEdge struct {
	weight float64
}

// LayerGraph is one rank with its neighbours in the adjacent rank, below a root whose name is the
// label. The node labels are those of the layout graph; the root has none.
type LayerGraph = Graph[string, *NodeLabel, *LayerEdge]

// ConstraintGraph holds constraints between clusters; it stays empty in a flat graph.
type ConstraintGraph = Graph[none, none, none]

// Constraint keeps the node left to the left of the node right.
type Constraint struct {
	left, right string
}

func order(g *LayoutGraph, ids *Ids, constraints []*Constraint, oldNodes *NodeMap) {
	max := maxRank(g)
	downRanks := make([]int, max)
	for i := range downRanks {
		downRanks[i] = i + 1
	}
	downLayerGraphs := buildLayerGraphs(g, ids, downRanks, true)
	upRanks := make([]int, max+1)
	for i := range upRanks {
		upRanks[i] = max - i
	}
	upLayerGraphs := buildLayerGraphs(g, ids, upRanks, false)

	layering := initOrder(g, oldNodes)
	assignOrder(g, layering)

	bestCC := math.Inf(1)
	best := layering
	for i, lastBest := 0, 0; lastBest < 4; i, lastBest = i+1, lastBest+1 {
		layerGraphs := upLayerGraphs
		if i%2 != 0 {
			layerGraphs = downLayerGraphs
		}
		sweepLayerGraphs(layerGraphs, i%4 >= 2, constraints, oldNodes)
		layering = buildLayerMatrix(g)
		cc := crossCount(g, layering)
		if cc < bestCC {
			lastBest = 0
			best = clone(layering)
			bestCC = cc
		} else if cc == bestCC {
			best = make([][]string, len(layering))
			for rank, layer := range layering {
				best[rank] = clone(layer)
			}
		}
	}
	assignOrder(g, best)
}

func assignOrder(g *LayoutGraph, layering [][]string) {
	for _, layer := range layering {
		for i, v := range layer {
			g.node(v).order = i
		}
	}
}

// --- layer graphs

func buildLayerGraphs(g *LayoutGraph, ids *Ids, ranks []int, inEdges bool) []*LayerGraph {
	nodesByRank := make(map[int][]string)
	for _, v := range g.nodes() {
		node := g.node(v)
		if node.hasRank {
			nodesByRank[node.rank] = append(nodesByRank[node.rank], v)
		}
		if node.hasMinRank {
			panic(clustersUnsupported)
		}
	}
	graphs := make([]*LayerGraph, len(ranks))
	for i, rank := range ranks {
		graphs[i] = buildLayerGraph(g, ids, rank, inEdges, nodesByRank[rank])
	}
	return graphs
}

func buildLayerGraph(g *LayoutGraph, ids *Ids, rank int, inEdges bool, nodesWithRank []string) *LayerGraph {
	root := createRootNode(g, ids)
	result := newGraph[string, *NodeLabel, *LayerEdge](root, graphOptions{compound: true})
	result.defaults = g.nodeLabels
	for _, v := range nodesWithRank {
		node := g.node(v)
		parent := g.parent(v)
		if !node.hasRank || node.rank != rank {
			continue
		}
		result.ensureNode(v)
		if parent == "" {
			parent = root
		}
		result.setParent(v, parent)
		// This assumes we have only short edges!
		var edges []*Edge
		if inEdges {
			edges = g.inEdges(v)
		} else {
			edges = g.outEdges(v)
		}
		for _, e := range edges {
			u := e.v
			if u == v {
				u = e.w
			}
			weight := 0.0
			if edge := result.findEdge(u, v); edge != nil {
				weight = edge.label.weight
			}
			result.setEdge(u, v, &LayerEdge{g.edge(e).weight + weight}, "")
		}
		if node.hasMinRank {
			panic(clustersUnsupported)
		}
	}
	return result
}

func createRootNode(g *LayoutGraph, ids *Ids) string {
	v := ids.unique("_root")
	for g.hasNode(v) {
		v = ids.unique("_root")
	}
	return v
}

// --- initial order

type byRank struct {
	g *LayoutGraph
}

func (by *byRank) compare(a, b string) int { return by.g.node(a).rank - by.g.node(b).rank }

type orderWalk struct {
	g        *LayoutGraph
	oldOrder *oldOrder
	visited  stringSet
	layers   [][]string
}

func (walk *orderWalk) dfs(v string) {
	if walk.visited[v] {
		return
	}
	walk.visited[v] = true
	rank := walk.g.node(v).rank
	walk.layers[rank] = append(walk.layers[rank], v)
	successors := clone(walk.g.successors(v))
	stableSort[string](successors, walk.oldOrder)
	for _, w := range successors {
		walk.dfs(w)
	}
}

// initOrder assigns an initial order by a depth-first walk from the nodes with the smallest rank.
func initOrder(g *LayoutGraph, oldNodes *NodeMap) [][]string {
	var simpleNodes []string
	for _, v := range g.nodes() {
		if len(g.children(v)) == 0 {
			simpleNodes = append(simpleNodes, v)
		}
	}
	ranks := make([]int, len(simpleNodes))
	for i, v := range simpleNodes {
		ranks[i] = g.node(v).rank
	}
	walk := &orderWalk{
		g:        g,
		oldOrder: &oldOrder{g, oldNodes},
		visited:  make(stringSet),
		layers:   make([][]string, maxOf(ranks)+1),
	}
	stableSort[string](simpleNodes, &byRank{g})
	for _, v := range simpleNodes {
		walk.dfs(v)
	}
	return walk.layers
}

// --- crossings

type southEntry struct {
	pos    int
	weight float64
}

type byPos struct{}

func (*byPos) compare(a, b *southEntry) int { return a.pos - b.pos }

// crossCount returns the weighted number of edge crossings between adjacent layers.
func crossCount(g *LayoutGraph, layering [][]string) float64 {
	cc := 0.0
	for i := 1; i < len(layering); i++ {
		cc += twoLayerCrossCount(g, layering[i-1], layering[i])
	}
	return cc
}

func twoLayerCrossCount(g *LayoutGraph, northLayer, southLayer []string) float64 {
	// Sort all of the edges between the north and south layers by their position in the north layer
	// and then the south. Map these edges to the position of their head in the south layer.
	southPos := make(map[string]int)
	for i, v := range southLayer {
		southPos[v] = i
	}
	var southEntries []*southEntry
	for _, v := range northLayer {
		outEdges := g.outEdges(v)
		entries := make([]*southEntry, len(outEdges))
		for i, e := range outEdges {
			entries[i] = &southEntry{southPos[e.w], g.edge(e).weight}
		}
		stableSort[*southEntry](entries, &byPos{})
		southEntries = append(southEntries, entries...)
	}

	// Build the accumulator tree
	firstIndex := 1
	for firstIndex < len(southLayer) {
		firstIndex <<= 1
	}
	treeSize := 2*firstIndex - 1
	firstIndex--
	tree := make([]float64, treeSize)

	// Calculate the weighted crossings
	cc := 0.0
	for _, entry := range southEntries {
		index := entry.pos + firstIndex
		tree[index] += entry.weight
		weightSum := 0.0
		for index > 0 {
			if index&1 != 0 {
				weightSum += tree[index+1]
			}
			index = (index - 1) >> 1
			tree[index] += entry.weight
		}
		cc += entry.weight * weightSum
	}
	return cc
}

// --- sweeps

func sweepLayerGraphs(layerGraphs []*LayerGraph, biasRight bool, constraints []*Constraint, oldNodes *NodeMap) {
	cg := newGraph[none, none, none](nil, graphOptions{})
	for _, lg := range layerGraphs {
		for _, constraint := range constraints {
			cg.setEdge(constraint.left, constraint.right, nil, "")
		}
		sorted := sortSubgraph(lg, lg.label, cg, oldNodes, biasRight)
		for i, v := range sorted.vs {
			lg.node(v).order = i
		}
		addSubgraphConstraints(lg, cg, sorted.vs)
	}
}

func addSubgraphConstraints(g *LayerGraph, cg *ConstraintGraph, vs []string) {
	prev := make(map[string]string)
	rootPrev := ""
	for _, v := range vs {
		child := g.parent(v)
		for child != "" {
			parent := g.parent(child)
			var prevChild string
			if parent != "" {
				prevChild = prev[parent]
				prev[parent] = child
			} else {
				prevChild = rootPrev
				rootPrev = child
			}
			if prevChild != "" && prevChild != child {
				cg.setEdge(prevChild, child, nil, "")
				break
			}
			child = parent
		}
	}
}

// barycenter is a node and the weighted mean position of its neighbours, absent without neighbours.
type barycenter struct {
	v      string
	has    bool
	value  float64
	weight float64
}

func barycenters(g *LayerGraph, movable []string) []*barycenter {
	result := make([]*barycenter, len(movable))
	for i, v := range movable {
		inV := g.inEdges(v)
		if len(inV) == 0 {
			result[i] = &barycenter{v: v}
			continue
		}
		sum, weight := 0.0, 0.0
		for _, e := range inV {
			edgeWeight := g.edge(e).weight
			sum += edgeWeight * float64(g.node(e.v).order)
			weight += edgeWeight
		}
		result[i] = &barycenter{v, true, sum / weight, weight}
	}
	return result
}

// sortEntry is a group of nodes that move as one, with their common barycenter.
type sortEntry struct {
	vs            []string
	i             int
	hasBarycenter bool
	barycenter    float64
	weight        float64
}

type sortResult struct {
	vs            []string
	hasBarycenter bool
	barycenter    float64
	weight        float64
}

func sortSubgraph(g *LayerGraph, v string, cg *ConstraintGraph, oldNodes *NodeMap, biasRight bool) *sortResult {
	movable := g.children(v)
	if node := g.nodeLabels.find(v); node != nil && node.value != nil && node.value.hasMinRank {
		panic(clustersUnsupported)
	}
	subgraphs := make(map[string]*sortResult)
	centers := barycenters(g, movable)
	for _, entry := range centers {
		if len(g.children(entry.v)) > 0 {
			result := sortSubgraph(g, entry.v, cg, oldNodes, biasRight)
			subgraphs[entry.v] = result
			mergeBarycenters(entry, result)
		}
	}
	entries := resolveConflicts(centers, cg)
	expandSubgraphs(entries, subgraphs)

	// Dummy nodes of parallel edges with the same barycenter stay next to each other.
	reversedPairs := newOrderedMap[*sortEntry]()
	for i := 0; i < len(entries); i++ {
		for j := i + 1; j < len(entries); j++ {
			a, b := entries[i], entries[j]
			if !sameBarycenter(a, b) {
				continue
			}
			nameI, nameJ := a.vs[0], b.vs[0]
			nodeI, nodeJ := g.node(nameI), g.node(nameJ)
			if nodeI.dummy != dummyEdge || nodeJ.dummy != dummyEdge ||
				nodeI.edgeObj.v != nodeJ.edgeObj.v || nodeI.edgeObj.w != nodeJ.edgeObj.w {
				continue
			}
			if nodeI.edgeLabel.reversed {
				reversedPairs.set(nameJ, a)
				entries = append(entries[:i], entries[i+1:]...)
				i--
				break
			} else if !reversedPairs.has(nameI) {
				reversedPairs.set(nameI, b)
				entries = append(entries[:j], entries[j+1:]...)
				j--
			}
		}
	}
	return sortEntries(entries, reversedPairs, oldNodes, g, biasRight)
}

func mergeBarycenters(target *barycenter, other *sortResult) {
	if !other.hasBarycenter {
		return
	}
	if target.has {
		weight := target.weight + other.weight
		target.value = (target.value*target.weight + other.barycenter*other.weight) / weight
		target.weight = weight
	} else {
		target.has = true
		target.value = other.barycenter
		target.weight = other.weight
	}
}

// expandSubgraphs replaces each cluster in the entries by its sorted nodes.
func expandSubgraphs(entries []*sortEntry, subgraphs map[string]*sortResult) {
	for _, entry := range entries {
		var vs []string
		for _, v := range entry.vs {
			if subgraph := subgraphs[v]; subgraph != nil {
				vs = append(vs, subgraph.vs...)
			} else {
				vs = append(vs, v)
			}
		}
		entry.vs = vs
	}
}

func sameBarycenter(a, b *sortEntry) bool {
	return a.hasBarycenter && b.hasBarycenter && a.barycenter != 0 && a.barycenter == b.barycenter
}

type conflictEntry struct {
	indegree      int
	in, out       []*conflictEntry
	vs            []string
	i             int
	hasBarycenter bool
	barycenter    float64
	weight        float64
	merged        bool
}

// resolveConflicts merges entries whose barycenters contradict the constraints.
func resolveConflicts(entries []*barycenter, cg *ConstraintGraph) []*sortEntry {
	mappedEntries := newOrderedMap[*conflictEntry]()
	for i, entry := range entries {
		mappedEntries.set(entry.v, &conflictEntry{
			vs:            []string{entry.v},
			i:             i,
			hasBarycenter: entry.has,
			barycenter:    entry.value,
			weight:        entry.weight,
		})
	}
	for _, e := range cg.edges() {
		entryV, entryW := mappedEntries.find(e.v), mappedEntries.find(e.w)
		if entryV != nil && entryW != nil {
			entryW.value.indegree++
			entryV.value.out = append(entryV.value.out, entryW.value)
		}
	}
	var sourceSet []*conflictEntry
	for _, entry := range mappedEntries.values() {
		if entry.indegree == 0 {
			sourceSet = append(sourceSet, entry)
		}
	}
	return doResolveConflicts(sourceSet)
}

func doResolveConflicts(sourceSet []*conflictEntry) []*sortEntry {
	var entries []*conflictEntry
	// The stack is sourceSet[:depth].
	depth := len(sourceSet)
	for depth > 0 {
		depth--
		entry := sourceSet[depth]
		entries = append(entries, entry)
		reverse(entry.in)
		for _, u := range entry.in {
			if !u.merged && (!u.hasBarycenter || !entry.hasBarycenter || u.barycenter >= entry.barycenter) {
				mergeEntries(entry, u)
			}
		}
		for _, w := range entry.out {
			w.in = append(w.in, entry)
			w.indegree--
			if w.indegree == 0 {
				sourceSet = append(sourceSet[:depth], w)
				depth++
			}
		}
	}

	var result []*sortEntry
	for _, entry := range entries {
		if !entry.merged {
			result = append(result, &sortEntry{entry.vs, entry.i, entry.hasBarycenter, entry.barycenter, entry.weight})
		}
	}
	return result
}

func mergeEntries(target, source *conflictEntry) {
	sum, weight := 0.0, 0.0
	if target.weight != 0 {
		sum += target.barycenter * target.weight
		weight += target.weight
	}
	if source.weight != 0 {
		sum += source.barycenter * source.weight
		weight += source.weight
	}
	target.vs = append(clone(source.vs), target.vs...)
	target.hasBarycenter = true
	target.barycenter = sum / weight
	target.weight = weight
	if source.i < target.i {
		target.i = source.i
	}
	source.merged = true
}

type byLastIndex struct{}

func (*byLastIndex) compare(a, b *sortEntry) int { return b.i - a.i }

type byBarycenter struct {
	g         *LayerGraph
	oldNodes  *NodeMap
	biasRight bool
}

func (by *byBarycenter) compare(a, b *sortEntry) int {
	if a.barycenter < b.barycenter {
		return -1
	}
	if a.barycenter > b.barycenter {
		return 1
	}
	if c := compareByOldOrder(by.oldNodes, by.g.node(a.vs[0]), by.g.node(b.vs[0])); c != 0 {
		return c
	}
	if by.biasRight {
		return b.i - a.i
	}
	return a.i - b.i
}

func sortEntries(entries []*sortEntry, reversedPairs *orderedMap[*sortEntry], oldNodes *NodeMap, g *LayerGraph, biasRight bool) *sortResult {
	var sortable, unsortable []*sortEntry
	for _, entry := range entries {
		if entry.hasBarycenter {
			sortable = append(sortable, entry)
		} else {
			unsortable = append(unsortable, entry)
		}
	}
	stableSort[*sortEntry](unsortable, &byLastIndex{})
	stableSort[*sortEntry](sortable, &byBarycenter{g, oldNodes, biasRight})
	for pair := reversedPairs.first; pair != nil; pair = pair.next {
		// An unknown key puts the entry first.
		index := 0
		for i, entry := range sortable {
			if entry.vs[0] == pair.key {
				index = i + 1
				break
			}
		}
		sortable = append(sortable, nil)
		copy(sortable[index+1:], sortable[index:])
		sortable[index] = pair.value
	}

	collector := &sortCollector{unsortable: unsortable, remaining: len(unsortable)}
	sum, weight := 0.0, 0.0
	collector.consumeUnsortable()
	for _, entry := range sortable {
		collector.index += len(entry.vs)
		collector.vs = append(collector.vs, entry.vs)
		sum += entry.barycenter * entry.weight
		weight += entry.weight
		collector.consumeUnsortable()
	}
	result := &sortResult{}
	for _, vs := range collector.vs {
		result.vs = append(result.vs, vs...)
	}
	if weight != 0 {
		result.hasBarycenter = true
		result.barycenter = sum / weight
		result.weight = weight
	}
	return result
}

// sortCollector gathers the sorted groups and puts the nodes without a barycenter at their old index.
type sortCollector struct {
	vs    [][]string
	index int
	// The entries without a barycenter that remain are unsortable[:remaining].
	unsortable []*sortEntry
	remaining  int
}

func (c *sortCollector) consumeUnsortable() {
	for c.remaining > 0 && c.unsortable[c.remaining-1].i <= c.index {
		c.remaining--
		c.vs = append(c.vs, c.unsortable[c.remaining].vs)
		c.index++
	}
}
