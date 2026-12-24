package main

import (
	"math"
	"strconv"
)

// Ids is the generator of uniqueId: one counter for all layouts of a run.
type Ids struct {
	counter int
}

func (ids *Ids) unique(prefix string) string {
	ids.counter++
	return prefix + strconv.Itoa(ids.counter)
}

const clustersUnsupported = "clusters are not supported"

func addDummyNode(g *LayoutGraph, ids *Ids, dummy string, attrs *NodeLabel, name string) string {
	v := name
	for g.hasNode(v) {
		v = ids.unique(name)
	}
	attrs.dummy = dummy
	g.setNode(v, attrs)
	return v
}

// asNonCompoundGraph returns the graph without its hierarchy, over the same labels.
func asNonCompoundGraph(g *LayoutGraph) *LayoutGraph {
	simplified := newGraph[*GraphLabel, *NodeLabel, *EdgeLabel](g.label, graphOptions{multigraph: g.multigraph})
	for _, v := range g.nodes() {
		if len(g.children(v)) == 0 {
			simplified.setNode(v, g.node(v))
		}
	}
	for _, e := range g.edges() {
		simplified.setEdge(e.v, e.w, g.edge(e), e.name)
	}
	return simplified
}

// intersectRect returns the point where the line from (px, py) to the center of rect crosses its
// border.
func intersectRect(rect *NodeLabel, px, py float64) *Point {
	x, y := rect.x, rect.y
	dx, dy := px-x, py-y
	w, h := rect.width/2, rect.height/2
	if dx == 0 && dy == 0 {
		panic("Not possible to find intersection inside of the rectangle")
	}
	if dx == 0 || math.Abs(dy)*w > math.Abs(dx)*h {
		if dy < 0 {
			h = -h
		}
		return &Point{x + h*dx/dy, y + h}
	}
	if dx < 0 {
		w = -w
	}
	return &Point{x + w, y + w*dy/dx}
}

// buildLayerMatrix returns the node ids by rank and order.
func buildLayerMatrix(g *LayoutGraph) [][]string {
	layering := make([][]string, maxRank(g)+1)
	for _, v := range g.nodes() {
		node := g.node(v)
		if !node.hasRank {
			continue
		}
		layer := layering[node.rank]
		// The nodes of a layer come in any order; the gaps are filled by the end.
		for len(layer) <= node.order {
			layer = append(layer, "")
		}
		layer[node.order] = v
		layering[node.rank] = layer
	}
	return layering
}

func maxRank(g *LayoutGraph) int {
	nodes := g.nodes()
	ranks := make([]int, len(nodes))
	for i, v := range nodes {
		// The rank is 0 where it is absent.
		ranks[i] = g.node(v).rank
	}
	return maxOf(ranks)
}

func normalizeRanks(g *LayoutGraph) {
	nodes := g.nodes()
	ranks := make([]int, len(nodes))
	for i, v := range nodes {
		if node := g.node(v); node.hasRank {
			ranks[i] = node.rank
		} else {
			ranks[i] = math.MaxInt32
		}
	}
	min := minOf(ranks)
	for _, v := range g.nodes() {
		if node := g.node(v); node.hasRank {
			node.rank -= min
		}
	}
}

func removeEmptyRanks(g *LayoutGraph) {
	// Ranks may not start at 0, so we need to offset them.
	var ranks []int
	for _, v := range g.nodes() {
		if node := g.node(v); node.hasRank {
			ranks = append(ranks, node.rank)
		}
	}
	offset := minOf(ranks)
	var layers [][]string
	for _, v := range g.nodes() {
		rank := g.node(v).rank - offset
		for len(layers) <= rank {
			layers = append(layers, nil)
		}
		layers[rank] = append(layers[rank], v)
	}

	delta := 0
	nodeRankFactor := g.label.nodeRankFactor
	for i, vs := range layers {
		if vs == nil {
			if i%nodeRankFactor != 0 {
				delta--
			}
		} else if delta != 0 {
			for _, v := range vs {
				g.node(v).rank += delta
			}
		}
	}
}

func minOf(values []int) int {
	min := values[0]
	for _, value := range values {
		if value < min {
			min = value
		}
	}
	return min
}

func maxOf(values []int) int {
	max := values[0]
	for _, value := range values {
		if value > max {
			max = value
		}
	}
	return max
}

func minFloat(a, b float64) float64 {
	if b < a {
		return b
	}
	return a
}

func maxFloat(a, b float64) float64 {
	if b > a {
		return b
	}
	return a
}

func reverse[T any](items []T) {
	for i, j := 0, len(items)-1; i < j; i, j = i+1, j-1 {
		items[i], items[j] = items[j], items[i]
	}
}

func clone[T any](items []T) []T {
	copied := make([]T, len(items))
	copy(copied, items)
	return copied
}

// oldOrder compares nodes as the previous layout ordered its dummy nodes. A layout without a previous
// one has no old nodes; dynamic layout is not part of the port.
type oldOrder struct {
	graph    *LayoutGraph
	oldNodes *NodeMap
}

func (o *oldOrder) compare(a, b string) int {
	return compareByOldOrder(o.oldNodes, o.graph.node(a), o.graph.node(b))
}

func compareByOldOrder(oldNodes *NodeMap, a, b *NodeLabel) int {
	if oldNodes != nil {
		panic("dynamic layout is not supported")
	}
	return 0
}
