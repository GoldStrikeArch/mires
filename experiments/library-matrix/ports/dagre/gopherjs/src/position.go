// Coordinate assignment: y by rank, x after Brandes and Koepf, "Fast and Simple Horizontal Coordinate
// Assignment".

package main

import "math"

// Positions holds the x coordinate of each node.
type Positions = orderedMap[float64]

type Conflicts = orderedMap[stringSet]

type Alignment struct {
	root  map[string]string
	align *orderedMap[string]
}

func position(layoutGraph *LayoutGraph, corePath []string) {
	g := asNonCompoundGraph(layoutGraph)
	positionY(g)
	for e := positionX(g, corePath).first; e != nil; e = e.next {
		node := g.node(e.key)
		node.x = e.value
		node.hasPosition = true
	}
}

func positionY(g *LayoutGraph) {
	layering := buildLayerMatrix(g)
	rankSep := g.label.ranksep
	rankAlign := g.label.rankalign
	prevY := 0.0
	for _, layer := range layering {
		maxHeight := 0.0
		for _, v := range layer {
			maxHeight = maxFloat(maxHeight, g.node(v).height)
		}
		for _, v := range layer {
			node := g.node(v)
			switch rankAlign {
			case rankalignTop:
				node.y = prevY + node.height/2
			case rankalignBottom:
				node.y = prevY + maxHeight - node.height/2
			default:
				node.y = prevY + maxHeight/2
			}
		}
		prevY += maxHeight + rankSep
	}
}

func positionX(g *LayoutGraph, corePath []string) *Positions {
	layering := buildLayerMatrix(g)
	conflicts := findType1Conflicts(g, layering)
	for e := findType2Conflicts(g, layering).first; e != nil; e = e.next {
		conflicts.set(e.key, e.value)
	}

	// The four alignments in the order ul, ur, dl, dr.
	xss := make([]*Positions, 0, 4)
	for vert := 0; vert < 2; vert++ {
		up := vert == 0
		adjustedLayering := layering
		if !up {
			adjustedLayering = clone(layering)
			reverse(adjustedLayering)
		}
		for horiz := 0; horiz < 2; horiz++ {
			right := horiz == 1
			if right {
				mirrored := make([][]string, len(adjustedLayering))
				for i, layer := range adjustedLayering {
					mirrored[i] = clone(layer)
					reverse(mirrored[i])
				}
				adjustedLayering = mirrored
			}
			alignment := verticalAlignment(g, adjustedLayering, conflicts, up, corePath)
			xs := horizontalCompaction(g, adjustedLayering, alignment, right)
			if right {
				negated := newOrderedMap[float64]()
				for e := xs.first; e != nil; e = e.next {
					negated.set(e.key, -e.value)
				}
				xs = negated
			}
			xss = append(xss, xs)
		}
	}

	smallestWidth := findSmallestWidthAlignment(g, xss)
	alignCoordinates(xss, smallestWidth)
	return balance(xss, g.label.align)
}

// --- conflicts

// findType1Conflicts marks the edges where a non-inner segment crosses an inner segment, one between
// two dummy nodes.
func findType1Conflicts(g *LayoutGraph, layering [][]string) *Conflicts {
	conflicts := newOrderedMap[stringSet]()
	for l := 1; l < len(layering); l++ {
		layer := layering[l]
		// The last visited node in the previous layer that is incident on an inner segment.
		k0 := 0
		// The last node in this layer scanned for crossings with a type-1 segment.
		scanPos := 0
		prevLayerLength := len(layering[l-1])
		lastNode := layer[len(layer)-1]
		for i, v := range layer {
			w := findOtherInnerSegmentNode(g, v)
			k1 := prevLayerLength
			if w != "" {
				k1 = g.node(w).order
			}
			if w == "" && v != lastNode {
				continue
			}
			for _, scanNode := range layer[scanPos : i+1] {
				for _, u := range g.predecessors(scanNode) {
					uLabel := g.node(u)
					uPos := uLabel.order
					if (uPos < k0 || k1 < uPos) && !(uLabel.dummy != "" && g.node(scanNode).dummy != "") {
						addConflict(conflicts, u, scanNode)
					}
				}
			}
			scanPos = i + 1
			k0 = k1
		}
	}
	return conflicts
}

// findType2Conflicts marks the edges where a segment between dummy nodes crosses the border of a
// cluster.
func findType2Conflicts(g *LayoutGraph, layering [][]string) *Conflicts {
	conflicts := newOrderedMap[stringSet]()
	hasBorder := false
	for _, v := range g.nodes() {
		if g.node(v).dummy == dummyBorder {
			hasBorder = true
			break
		}
	}
	if !hasBorder {
		return conflicts
	}
	for l := 1; l < len(layering); l++ {
		north, south := layering[l-1], layering[l]
		prevNorthPos, nextNorthPos := -1, -1
		southPos := 0
		for southLookahead, v := range south {
			if g.node(v).dummy == dummyBorder {
				if predecessors := g.predecessors(v); len(predecessors) > 0 {
					nextNorthPos = g.node(predecessors[0]).order
					scanType2(g, conflicts, south[southPos:southLookahead], prevNorthPos, nextNorthPos)
					southPos = southLookahead
					prevNorthPos = nextNorthPos
				}
			}
			scanType2(g, conflicts, south[southPos:], nextNorthPos, len(north))
		}
	}
	return conflicts
}

func scanType2(g *LayoutGraph, conflicts *Conflicts, south []string, prevNorthBorder, nextNorthBorder int) {
	for _, v := range south {
		if g.node(v).dummy == "" {
			continue
		}
		for _, u := range g.predecessors(v) {
			uNode := g.node(u)
			if uNode.dummy != "" && (uNode.order < prevNorthBorder || uNode.order > nextNorthBorder) {
				addConflict(conflicts, u, v)
			}
		}
	}
}

// findOtherInnerSegmentNode returns the dummy predecessor of a dummy node, or "".
func findOtherInnerSegmentNode(g *LayoutGraph, v string) string {
	if g.node(v).dummy == "" {
		return ""
	}
	for _, u := range g.predecessors(v) {
		if g.node(u).dummy != "" {
			return u
		}
	}
	return ""
}

func addConflict(conflicts *Conflicts, v, w string) {
	if v > w {
		v, w = w, v
	}
	conflictsV := conflicts.find(v)
	if conflictsV == nil {
		conflicts.set(v, make(stringSet))
		conflictsV = conflicts.find(v)
	}
	conflictsV.value[w] = true
}

func hasConflict(conflicts *Conflicts, v, w string) bool {
	if v > w {
		v, w = w, v
	}
	conflictsV := conflicts.find(v)
	return conflictsV != nil && conflictsV.value[w]
}

// --- alignment

type byPosition struct {
	pos map[string]int
}

func (by *byPosition) compare(a, b string) int { return by.pos[a] - by.pos[b] }

// verticalAlignment aligns nodes into vertical blocks with one of their median neighbours where
// possible.
func verticalAlignment(g *LayoutGraph, layering [][]string, conflicts *Conflicts, up bool, corePath []string) *Alignment {
	root := make(map[string]string)
	align := newOrderedMap[string]()
	pos := make(map[string]int)

	// The position is cached here, because the graph and the layering may be out of sync: the
	// layering is manipulated to generate the extreme alignments.
	for _, layer := range layering {
		for order, v := range layer {
			root[v] = v
			align.set(v, v)
			pos[v] = order
		}
	}

	for _, layer := range layering {
		prevIdx, alreadyAlignedIndex := -1, -1
		hasShifted := false
		coreNodeIndex := -1
		for i, v := range layer {
			if includes(corePath, v) || isInCorePath(v, g, corePath) {
				coreNodeIndex = i
				break
			}
		}
		if coreNodeIndex > 0 {
			modifiedLayer := []string{layer[coreNodeIndex]}
			modifiedLayer = append(modifiedLayer, layer[:coreNodeIndex]...)
			layer = append(modifiedLayer, layer[coreNodeIndex+1:]...)
			hasShifted = true
		}
		for _, v := range layer {
			var ws []string
			if up {
				ws = g.predecessors(v)
			} else {
				ws = g.successors(v)
			}
			if len(ws) == 0 {
				continue
			}
			if includes(corePath, v) {
				var inPath []string
				for _, w := range ws {
					if isInCorePath(w, g, corePath) {
						inPath = append(inPath, w)
					}
				}
				ws = inPath
			}
			stableSort[string](ws, &byPosition{pos})
			// floor and ceil of (len - 1) / 2
			for i, last := (len(ws)-1)/2, len(ws)>>1; i <= last && i < len(ws); i++ {
				w := ws[i]
				posW := pos[w]
				if align.get(v) == v && prevIdx < posW && posW != alreadyAlignedIndex && !hasConflict(conflicts, v, w) {
					rootW := root[w]
					align.set(w, v)
					root[v] = rootW
					align.set(v, rootW)
					prevIdx = posW
					if hasShifted {
						prevIdx = -1
						alreadyAlignedIndex = posW
						hasShifted = false
					}
				}
			}
		}
	}
	return &Alignment{root, align}
}

func indexOf(items []string, wanted string) int {
	for i, item := range items {
		if item == wanted {
			return i
		}
	}
	return -1
}

func includes(corePath []string, v string) bool { return corePath != nil && indexOf(corePath, v) != -1 }

// isInCorePath tells whether v is a dummy node of an edge between neighbours in the core path.
func isInCorePath(v string, g *LayoutGraph, corePath []string) bool {
	if corePath == nil {
		return false
	}
	node := g.node(v)
	edge := node.edgeObj
	if edge == nil || node.edgeLabel.reversed {
		return false
	}
	source, target := indexOf(corePath, edge.v), indexOf(corePath, edge.w)
	return source != -1 && target != -1 && source == (target+1)%len(corePath) ||
		source == (target-1)%len(corePath)
}

// BlockGraph has the blocks as nodes and their smallest distances as edge labels.
type BlockGraph = Graph[none, none, float64]

// horizontalCompaction places the blocks with two sweeps over the graph of blocks: the first assigns
// the smallest possible coordinates, the second moves blocks to the greatest ones to remove unused
// space.
func horizontalCompaction(g *LayoutGraph, layering [][]string, alignment *Alignment, reverseSep bool) *Positions {
	xs := newOrderedMap[float64]()
	blockG := buildBlockGraph(g, layering, alignment.root, reverseSep)
	borderType := borderRight
	if reverseSep {
		borderType = borderLeft
	}
	iterateBlocks(blockG, &smallestPass{blockG, xs})
	iterateBlocks(blockG, &greatestPass{g, blockG, xs, borderType})

	// Assign x coordinates to all nodes
	for _, v := range alignment.align.keys() {
		xs.set(v, valueOr(xs, alignment.root[v], 0))
	}
	return xs
}

// blockPass is one sweep: setX is called for every block after the blocks that next gives for it.
type blockPass interface {
	next(elem string) []string
	setX(elem string)
}

func iterateBlocks[P blockPass](blockG *BlockGraph, pass P) {
	stack := blockG.nodes()
	depth := len(stack)
	visited := make(stringSet)
	for depth > 0 {
		elem := stack[depth-1]
		if visited[elem] {
			depth--
			pass.setX(elem)
			continue
		}
		// The element stays on the stack, to be processed again after its next nodes.
		visited[elem] = true
		for _, next := range pass.next(elem) {
			if depth < len(stack) {
				stack[depth] = next
			} else {
				stack = append(stack, next)
			}
			depth++
		}
	}
}

// smallestPass is the first pass: it assigns the smallest coordinates.
type smallestPass struct {
	blockG *BlockGraph
	xs     *Positions
}

func (p *smallestPass) next(elem string) []string { return p.blockG.predecessors(elem) }

func (p *smallestPass) setX(elem string) {
	x := 0.0
	for _, e := range p.blockG.inEdges(elem) {
		x = maxFloat(x, valueOr(p.xs, e.v, 0)+p.blockG.edge(e))
	}
	p.xs.set(elem, x)
}

// greatestPass is the second pass: it assigns the greatest coordinates.
type greatestPass struct {
	g          *LayoutGraph
	blockG     *BlockGraph
	xs         *Positions
	borderType string
}

func (p *greatestPass) next(elem string) []string { return p.blockG.successors(elem) }

func (p *greatestPass) setX(elem string) {
	min := math.Inf(1)
	for _, e := range p.blockG.outEdges(elem) {
		min = minFloat(min, valueOr(p.xs, e.w, 0)-p.blockG.edge(e))
	}
	node := p.g.node(elem)
	if min != math.Inf(1) && node.borderType != p.borderType {
		p.xs.set(elem, maxFloat(valueOr(p.xs, elem, 0), min))
	}
}

func buildBlockGraph(g *LayoutGraph, layering [][]string, root map[string]string, reverseSep bool) *BlockGraph {
	blockGraph := newGraph[none, none, float64](nil, graphOptions{})
	nodeSep, edgeSep := g.label.nodesep, g.label.edgesep
	for _, layer := range layering {
		u := ""
		for _, v := range layer {
			vRoot := root[v]
			blockGraph.ensureNode(vRoot)
			if u != "" {
				uRoot := root[u]
				prevMax := 0.0
				if edge := blockGraph.findEdge(uRoot, vRoot); edge != nil {
					prevMax = edge.label
				}
				blockGraph.setEdge(uRoot, vRoot, maxFloat(sep(g, nodeSep, edgeSep, reverseSep, v, u), prevMax), "")
			}
			u = v
		}
	}
	return blockGraph
}

// sep returns the distance between the centers of the neighbours v and w.
func sep(g *LayoutGraph, nodeSep, edgeSep float64, reverseSep bool, v, w string) float64 {
	vLabel, wLabel := g.node(v), g.node(w)
	sum, delta := 0.0, 0.0

	sum += vLabel.width / 2
	switch vLabel.labelpos {
	case labelposL:
		delta = -vLabel.width / 2
	case labelposR:
		delta = vLabel.width / 2
	}
	if delta != 0 {
		if reverseSep {
			sum += delta
		} else {
			sum -= delta
		}
	}
	delta = 0

	if vLabel.dummy != "" {
		sum += edgeSep / 2
	} else {
		sum += nodeSep / 2
	}
	if wLabel.dummy != "" {
		sum += edgeSep / 2
	} else {
		sum += nodeSep / 2
	}

	sum += wLabel.width / 2
	switch wLabel.labelpos {
	case labelposL:
		delta = wLabel.width / 2
	case labelposR:
		delta = -wLabel.width / 2
	}
	if delta != 0 {
		if reverseSep {
			sum += delta
		} else {
			sum -= delta
		}
	}
	return sum
}

// --- choice of the coordinates

// findSmallestWidthAlignment returns the alignment that has the smallest width.
func findSmallestWidthAlignment(g *LayoutGraph, xss []*Positions) *Positions {
	minWidth := math.Inf(1)
	var result *Positions
	for _, xs := range xss {
		max, min := math.Inf(-1), math.Inf(1)
		for e := xs.first; e != nil; e = e.next {
			halfWidth := g.node(e.key).width / 2
			max = maxFloat(e.value+halfWidth, max)
			min = minFloat(e.value-halfWidth, min)
		}
		if width := max - min; width < minWidth {
			minWidth = width
			result = xs
		}
	}
	return result
}

func minValue(xs *Positions) float64 {
	min := math.Inf(1)
	for _, x := range xs.values() {
		min = minFloat(min, x)
	}
	return min
}

func maxValue(xs *Positions) float64 {
	max := math.Inf(-1)
	for _, x := range xs.values() {
		max = maxFloat(max, x)
	}
	return max
}

// alignCoordinates moves the left-biased alignments to the minimum coordinate of alignTo and the
// right-biased ones to its maximum.
func alignCoordinates(xss []*Positions, alignTo *Positions) {
	alignToMin, alignToMax := minValue(alignTo), maxValue(alignTo)
	for i, xs := range xss {
		if xs == alignTo {
			continue
		}
		delta := alignToMin - minValue(xs)
		if i%2 != 0 {
			delta = alignToMax - maxValue(xs)
		}
		if delta != 0 {
			moved := newOrderedMap[float64]()
			for e := xs.first; e != nil; e = e.next {
				moved.set(e.key, e.value+delta)
			}
			xss[i] = moved
		}
	}
}

type byValue struct{}

func (*byValue) compare(a, b float64) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

// balance returns the mean of the two median coordinates of each node.
func balance(xss []*Positions, align int) *Positions {
	result := newOrderedMap[float64]()
	for _, v := range xss[0].keys() {
		if align != alignNone {
			result.set(v, xss[align].get(v))
			continue
		}
		xs := make([]float64, len(xss))
		for i, alignment := range xss {
			xs[i] = valueOr(alignment, v, 0)
		}
		stableSort[float64](xs, &byValue{})
		result.set(v, (xs[1]+xs[2])/2)
	}
	return result
}
