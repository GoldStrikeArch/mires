// The pipeline of dagre's layout() for flat graphs.

package main

import "math"

// Options are the options of a layout; corePath is nil without a core path.
type Options struct {
	corePath    []string
	constraints []*Constraint
}

// layout sets the coordinates of the nodes and edges of g and its size. It returns what a later
// dynamic layout would start from.
func layout(g *LayoutGraph, ids *Ids, options *Options) *PreviousLayout {
	checkFlat(g)
	// The children of the clusters that are laid out on their own; their edges are set aside.
	isolated := make(stringSet)
	for _, e := range g.edges() {
		if isolated[e.v] || isolated[e.w] {
			panic(clustersUnsupported)
		}
	}
	layoutGraph := buildLayoutGraph(g)
	result := runLayout(layoutGraph, ids, options)
	updateInputGraph(g, layoutGraph)
	return result
}

func checkFlat(g *LayoutGraph) {
	for _, v := range g.nodes() {
		if len(g.children(v)) > 0 {
			panic(clustersUnsupported)
		}
	}
}

func runLayout(g *LayoutGraph, ids *Ids, options *Options) *PreviousLayout {
	makeSpaceForEdgeLabels(g)
	removeSelfEdges(g)
	makeAcyclic(g, ids)
	addNestingGraph(g, ids)
	networkSimplex(asNonCompoundGraph(g))
	injectEdgeLabelProxies(g, ids)
	removeEmptyRanks(g)
	removeNestingGraph(g)
	normalizeRanks(g)
	assignRankMinMax(g)
	removeEdgeLabelProxies(g)
	normalize(g, ids)
	parentDummyChains(g)
	addBorderSegments(g)
	order(g, ids, options.constraints, nil)
	insertSelfEdges(g, ids)
	adjustCoordinateSystem(g)
	position(g, options.corePath)
	positionSelfEdges(g)
	rawNodes := copyNodes(g)
	removeBorderNodes(g)
	undoNormalize(g)
	fixupEdgeLabelCoords(g)
	undoCoordinateSystem(g)
	translateGraph(g)
	assignNodeIntersects(g)
	reversePointsForReversedEdges(g)
	undoAcyclic(g)
	return &PreviousLayout{g, rawNodes}
}

// buildLayoutGraph copies the input graph with only the attributes that the layout uses.
func buildLayoutGraph(input *LayoutGraph) *LayoutGraph {
	label := input.label
	g := newGraph[*GraphLabel, *NodeLabel, *EdgeLabel](&GraphLabel{
		rankdir:        label.rankdir,
		nodesep:        label.nodesep,
		edgesep:        label.edgesep,
		ranksep:        label.ranksep,
		marginx:        label.marginx,
		marginy:        label.marginy,
		nodeRankFactor: 1,
		rankalign:      label.rankalign,
		align:          label.align,
	}, graphOptions{multigraph: true, compound: true})
	for _, v := range input.nodes() {
		node := input.node(v)
		g.setNode(v, &NodeLabel{width: node.width, height: node.height, hasRank: node.hasRank, rank: node.rank})
		if parent := input.parent(v); parent != "" {
			g.setParent(v, parent)
		}
	}
	for _, e := range input.edges() {
		edge := input.edge(e)
		g.setEdge(e.v, e.w, &EdgeLabel{
			minlen:      edge.minlen,
			weight:      edge.weight,
			width:       edge.width,
			height:      edge.height,
			labeloffset: edge.labeloffset,
			labelpos:    edge.labelpos,
		}, e.name)
	}
	return g
}

// updateInputGraph copies the final layout information from the layout graph back to the input graph.
func updateInputGraph(input, g *LayoutGraph) {
	for _, v := range input.nodes() {
		inputLabel, layoutLabel := input.node(v), g.node(v)
		inputLabel.x = layoutLabel.x
		inputLabel.y = layoutLabel.y
		inputLabel.hasPosition = layoutLabel.hasPosition
		inputLabel.order = layoutLabel.order
		inputLabel.rank = layoutLabel.rank
		inputLabel.hasRank = layoutLabel.hasRank
		if len(g.children(v)) > 0 {
			panic(clustersUnsupported)
		}
	}
	for _, e := range input.edges() {
		inputLabel, layoutLabel := input.edge(e), g.edge(e)
		inputLabel.points = layoutLabel.points
		if layoutLabel.hasPosition {
			inputLabel.x = layoutLabel.x
			inputLabel.y = layoutLabel.y
			inputLabel.hasPosition = true
		}
	}
	input.label.width = g.label.width
	input.label.height = g.label.height
}

// --- before ranking

// makeSpaceForEdgeLabels halves the rank separation and doubles minlen, which leaves a rank for each
// edge label, and adds the label's offset to its size.
func makeSpaceForEdgeLabels(g *LayoutGraph) {
	graph := g.label
	graph.ranksep /= 2
	for _, e := range g.edges() {
		edge := g.edge(e)
		edge.minlen *= 2
		if edge.labelpos != labelposC {
			if graph.rankdir == rankdirTB || graph.rankdir == rankdirBT {
				edge.width += edge.labeloffset
			} else {
				edge.height += edge.labeloffset
			}
		}
	}
}

func removeSelfEdges(g *LayoutGraph) {
	for _, e := range g.edges() {
		if e.v == e.w {
			node := g.node(e.v)
			node.selfEdges = append(node.selfEdges, &SelfEdge{e, g.edge(e)})
			g.removeEdge(e)
		}
	}
}

// --- edge label ranks

// injectEdgeLabelProxies adds a node in the middle of each edge that has a label, so that
// removeEmptyRanks keeps its rank.
func injectEdgeLabelProxies(g *LayoutGraph, ids *Ids) {
	for _, e := range g.edges() {
		edge := g.edge(e)
		if edge.width != 0 && edge.height != 0 {
			vRank, wRank := g.node(e.v).rank, g.node(e.w).rank
			// The difference is even: every minlen was doubled.
			label := &NodeLabel{hasRank: true, rank: (wRank-vRank)/2 + vRank, edgeObj: e}
			addDummyNode(g, ids, dummyEdgeProxy, label, "_ep")
		}
	}
}

// assignRankMinMax gives each cluster the ranks of its borders.
func assignRankMinMax(g *LayoutGraph) {
	for _, v := range g.nodes() {
		if g.node(v).borderTop != "" {
			panic(clustersUnsupported)
		}
	}
	g.label.maxRank = 0
}

func removeEdgeLabelProxies(g *LayoutGraph) {
	for _, v := range g.nodes() {
		node := g.node(v)
		if node.dummy == dummyEdgeProxy {
			edge := g.edge(node.edgeObj)
			edge.labelRank = node.rank
			edge.hasLabelRank = true
			g.removeNode(v)
		}
	}
}

// addBorderSegments adds the border nodes of each cluster at each of its ranks.
func addBorderSegments(g *LayoutGraph) {
	for _, v := range g.children(rootParent) {
		addBorders(g, v)
	}
}

func addBorders(g *LayoutGraph, v string) {
	children := g.children(v)
	node := g.node(v)
	for _, child := range children {
		addBorders(g, child)
	}
	if node.hasMinRank {
		panic(clustersUnsupported)
	}
}

// --- self edges

const selfEdgePointCount = 7

func selfEdgePoints(x, y, dx, dy float64) []*Point {
	return []*Point{
		{x + dx, y - dy}, {x + dx, y - dy}, {x, y}, {x - dx, y + dy}, {x - dx, y + dy}, {x, y}, {x, y},
	}
}

func insertSelfEdges(g *LayoutGraph, ids *Ids) {
	for _, layer := range buildLayerMatrix(g) {
		orderShift := 0
		for i, v := range layer {
			node := g.node(v)
			if !node.hasRank {
				node.rank = 0
				node.hasRank = true
			}
			node.order = i + orderShift
			for _, selfEdge := range node.selfEdges {
				label := selfEdge.label
				orderShift++
				addDummyNode(g, ids, dummySelfEdge, &NodeLabel{
					width:     label.width,
					height:    label.height,
					hasRank:   node.hasRank,
					rank:      node.rank,
					order:     i + orderShift,
					edgeObj:   selfEdge.e,
					edgeLabel: label,
				}, "_se")
				if len(label.points) != selfEdgePointCount {
					label.points = selfEdgePoints(0, 0, 0, 10)
				}
			}
			node.selfEdges = nil
		}
	}
}

func isFinite(value float64) bool { return value-value == 0 }

// finiteOr returns a value that is present and finite, or other.
func finiteOr(has bool, value, other float64) float64 {
	if has && isFinite(value) {
		return value
	}
	return other
}

func positionSelfEdges(g *LayoutGraph) {
	for _, v := range g.nodes() {
		node := g.node(v)
		if node.dummy != dummySelfEdge {
			for _, selfEdge := range node.selfEdges {
				if len(selfEdge.label.points) != selfEdgePointCount {
					x, y := finiteOr(node.hasPosition, node.x, 0), finiteOr(node.hasPosition, node.y, 0)
					dx, dy := finiteOr(true, node.width, 0)/2, finiteOr(true, node.height, 0)/2
					selfEdge.label.points = selfEdgePoints(x, y, dx, dy)
				}
			}
			continue
		}
		e, label := node.edgeObj, node.edgeLabel
		selfNode := g.node(e.v)
		x := finiteOr(node.hasPosition, node.x, finiteOr(selfNode.hasPosition, selfNode.x, 0))
		y := finiteOr(node.hasPosition, node.y, finiteOr(selfNode.hasPosition, selfNode.y, 0))
		dx := finiteOr(true, selfNode.width, 0) / 2
		dy := finiteOr(true, selfNode.height, 0) / 2
		label.points = selfEdgePoints(x, y, dx, dy)
		label.x = x
		label.y = y
		label.hasPosition = true
		g.setEdge(e.v, e.w, label, e.name)
		g.removeNode(v)
	}
}

func removeBorderNodes(g *LayoutGraph) {
	checkFlat(g)
	for _, v := range g.nodes() {
		if g.node(v).dummy == dummyBorder {
			g.removeNode(v)
		}
	}
}

// --- coordinate system

func adjustCoordinateSystem(g *LayoutGraph) {
	if rankdir := g.label.rankdir; rankdir == rankdirLR || rankdir == rankdirRL {
		swapWidthHeight(g)
	}
}

func undoCoordinateSystem(g *LayoutGraph) {
	rankdir := g.label.rankdir
	if rankdir == rankdirBT || rankdir == rankdirRL {
		reverseY(g)
	}
	if rankdir == rankdirLR || rankdir == rankdirRL {
		swapXY(g)
		swapWidthHeight(g)
	}
}

func swapWidthHeight(g *LayoutGraph) {
	for _, v := range g.nodes() {
		node := g.node(v)
		node.width, node.height = node.height, node.width
	}
	for _, e := range g.edges() {
		edge := g.edge(e)
		edge.width, edge.height = edge.height, edge.width
	}
}

func reverseY(g *LayoutGraph) {
	for _, v := range g.nodes() {
		node := g.node(v)
		node.y = -node.y
	}
	for _, e := range g.edges() {
		edge := g.edge(e)
		for _, p := range edge.points {
			p.y = -p.y
		}
		if edge.hasPosition {
			edge.y = -edge.y
		}
	}
}

func swapXY(g *LayoutGraph) {
	for _, v := range g.nodes() {
		node := g.node(v)
		node.x, node.y = node.y, node.x
	}
	for _, e := range g.edges() {
		edge := g.edge(e)
		for _, p := range edge.points {
			p.x, p.y = p.y, p.x
		}
		if edge.hasPosition {
			edge.x, edge.y = edge.y, edge.x
		}
	}
}

// --- final coordinates

// fixupEdgeLabelCoords moves the center of each edge label away from the line by its offset.
func fixupEdgeLabelCoords(g *LayoutGraph) {
	for _, e := range g.edges() {
		edge := g.edge(e)
		if !edge.hasPosition {
			continue
		}
		if edge.labelpos == labelposL || edge.labelpos == labelposR {
			edge.width -= edge.labeloffset
		}
		switch edge.labelpos {
		case labelposL:
			edge.x -= edge.width/2 + edge.labeloffset
		case labelposR:
			edge.x += edge.width/2 + edge.labeloffset
		}
	}
}

// extremes is the bounding box of the boxes added to it.
type extremes struct {
	minX, maxX, minY, maxY float64
}

func (box *extremes) add(x, y, w, h float64) {
	box.minX = minFloat(box.minX, x-w/2)
	box.maxX = maxFloat(box.maxX, x+w/2)
	box.minY = minFloat(box.minY, y-h/2)
	box.maxY = maxFloat(box.maxY, y+h/2)
}

func translateGraph(g *LayoutGraph) {
	box := &extremes{minX: math.Inf(1), minY: math.Inf(1)}
	label := g.label
	for _, v := range g.nodes() {
		node := g.node(v)
		box.add(node.x, node.y, node.width, node.height)
	}
	for _, e := range g.edges() {
		if edge := g.edge(e); edge.hasPosition {
			box.add(edge.x, edge.y, edge.width, edge.height)
		}
	}

	minX, minY := box.minX-label.marginx, box.minY-label.marginy

	for _, v := range g.nodes() {
		node := g.node(v)
		node.x -= minX
		node.y -= minY
	}
	for _, e := range g.edges() {
		edge := g.edge(e)
		for _, p := range edge.points {
			p.x -= minX
			p.y -= minY
		}
		if edge.hasPosition {
			edge.x -= minX
			edge.y -= minY
		}
	}

	label.width = box.maxX - minX + label.marginx
	label.height = box.maxY - minY + label.marginy
}

// assignNodeIntersects adds the points where each edge meets the borders of its nodes.
func assignNodeIntersects(g *LayoutGraph) {
	for _, e := range g.edges() {
		// Self edges have their points already.
		if e.v == e.w {
			continue
		}
		edge := g.edge(e)
		nodeV, nodeW := g.node(e.v), g.node(e.w)
		if edge.points == nil {
			edge.points = []*Point{intersectRect(nodeV, nodeW.x, nodeW.y), intersectRect(nodeW, nodeV.x, nodeV.y)}
			continue
		}
		p1, p2 := edge.points[0], edge.points[len(edge.points)-1]
		points := make([]*Point, 0, len(edge.points)+2)
		points = append(points, intersectRect(nodeV, p1.x, p1.y))
		points = append(points, edge.points...)
		edge.points = append(points, intersectRect(nodeW, p2.x, p2.y))
	}
}

func reversePointsForReversedEdges(g *LayoutGraph) {
	for _, e := range g.edges() {
		if edge := g.edge(e); edge.reversed {
			reverse(edge.points)
		}
	}
}
