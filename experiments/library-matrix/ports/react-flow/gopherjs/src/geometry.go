package main

import "math"

// utils/general.ts and utils/graph.ts of @xyflow/system.

func clamp(value, low, high float64) float64 { return min(max(value, low), high) }

func clampPosition(p *xyPosition, extent *coordinateExtent, size *dimensions) *xyPosition {
	return &xyPosition{
		clamp(p.x, extent.min.x, extent.max.x-size.width),
		clamp(p.y, extent.min.y, extent.max.y-size.height),
	}
}

func nodeWidth(node *flowNode) number {
	if node.measured != nil && isSet(node.measured.width) {
		return node.measured.width
	}
	return node.width
}

func nodeHeight(node *flowNode) number {
	if node.measured != nil && isSet(node.measured.height) {
		return node.measured.height
	}
	return node.height
}

func nodeDimensions(node *flowNode) *dimensions {
	return &dimensions{numberOr(nodeWidth(node), 0), numberOr(nodeHeight(node), 0)}
}

func nodeHasDimensions(node *flowNode) bool {
	return isSet(nodeWidth(node)) && isSet(nodeHeight(node))
}

func nodePositionWithOrigin(node *flowNode, origin *xyPosition) *xyPosition {
	size := nodeDimensions(node)
	offsetX := size.width * origin.x
	offsetY := size.height * origin.y
	return &xyPosition{node.position.x - offsetX, node.position.y - offsetY}
}

func nodeToBox(node *flowNode) *box {
	p := node.internals.positionAbsolute
	return &box{p.x, p.y, p.x + numberOr(nodeWidth(node), 0), p.y + numberOr(nodeHeight(node), 0)}
}

func boundsOfBoxes(a, b *box) *box {
	return &box{min(a.x, b.x), min(a.y, b.y), max(a.x2, b.x2), max(a.y2, b.y2)}
}

func boxToRect(b *box) *rect { return &rect{b.x, b.y, b.x2 - b.x, b.y2 - b.y} }

func rectsOverlappingArea(aX, aY, aWidth, aHeight, bX, bY, bWidth, bHeight float64) float64 {
	xOverlap := max(0, min(aX+aWidth, bX+bWidth)-max(aX, bX))
	yOverlap := max(0, min(aY+aHeight, bY+bHeight)-max(aY, bY))
	return math.Ceil(xOverlap * yOverlap)
}

func overlappingArea(a, b *rect) float64 {
	return rectsOverlappingArea(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)
}

func nodesInside(nodes *nodeLookup, area *rect, t *transform, partially bool) []*flowNode {
	paneX := (area.x - t.x) / t.zoom
	paneY := (area.y - t.y) / t.zoom
	paneWidth := area.width / t.zoom
	paneHeight := area.height / t.zoom
	var visible []*flowNode
	for e := nodes.first; e != nil; e = e.next {
		node := e.value
		if node.hidden {
			continue
		}
		width := numberOr(nodeWidth(node), 0)
		height := numberOr(nodeHeight(node), 0)
		p := node.internals.positionAbsolute
		overlap := rectsOverlappingArea(paneX, paneY, paneWidth, paneHeight, p.x, p.y, width, height)
		full := width * height
		partiallyVisible := partially && overlap > 0
		forceInitialRender := node.internals.handleBounds == nil
		isVisible := forceInitialRender || partiallyVisible || overlap >= full
		if isVisible || node.dragging {
			visible = append(visible, node)
		}
	}
	return visible
}
