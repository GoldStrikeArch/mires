package main

import "math"

// utils/edges/{positions,bezier-edge,general}.ts of @xyflow/system.

type edgePosition struct {
	sourceX, sourceY, targetX, targetY float64
	sourcePosition, targetPosition     position
}

// bezierPath is a path with the position of its label.
type bezierPath struct {
	path                             string
	labelX, labelY, offsetX, offsetY float64
}

func isNodeInitialized(node *flowNode) bool {
	return (node.internals.handleBounds != nil || len(node.handles) > 0) &&
		(node.measured != nil && numberOr(node.measured.width, 0) != 0 || numberOr(node.width, 0) != 0)
}

func findHandle(bounds []*handleBounds, id *string) *handleBounds {
	if id == nil {
		if len(bounds) == 0 {
			return nil
		}
		return bounds[0]
	}
	for _, handle := range bounds {
		if sameHandle(handle.id, id) {
			return handle
		}
	}
	return nil
}

func handlePosition(node *flowNode, handle *handleBounds) *xyPosition {
	x := handle.x + node.internals.positionAbsolute.x
	y := handle.y + node.internals.positionAbsolute.y
	switch handle.position {
	case positionTop:
		return &xyPosition{x + handle.width/2, y}
	case positionRight:
		return &xyPosition{x + handle.width, y + handle.height/2}
	case positionBottom:
		return &xyPosition{x + handle.width/2, y + handle.height}
	default:
		return &xyPosition{x, y + handle.height/2}
	}
}

func edgePositionOf(sourceNode, targetNode *flowNode, sourceHandleID, targetHandleID *string, mode connectionMode) *edgePosition {
	if !isNodeInitialized(sourceNode) || !isNodeInitialized(targetNode) {
		return nil
	}
	var sources, targets []*handleBounds
	if bounds := sourceNode.internals.handleBounds; bounds != nil {
		sources = bounds.source
	}
	if bounds := targetNode.internals.handleBounds; bounds != nil {
		targets = bounds.target
		if mode != connectionStrict {
			targets = append(targets[:len(targets):len(targets)], bounds.source...)
		}
	}
	sourceHandle := findHandle(sources, sourceHandleID)
	targetHandle := findHandle(targets, targetHandleID)
	if sourceHandle == nil || targetHandle == nil {
		return nil
	}
	source := handlePosition(sourceNode, sourceHandle)
	target := handlePosition(targetNode, targetHandle)
	return &edgePosition{source.x, source.y, target.x, target.y, sourceHandle.position, targetHandle.position}
}

func controlOffset(distance, curvature float64) float64 {
	if distance >= 0 {
		return 0.5 * distance
	}
	return curvature * 25 * math.Sqrt(-distance)
}

func controlWithCurvature(p position, x1, y1, x2, y2, c float64) *xyPosition {
	switch p {
	case positionLeft:
		return &xyPosition{x1 - controlOffset(x1-x2, c), y1}
	case positionRight:
		return &xyPosition{x1 + controlOffset(x2-x1, c), y1}
	case positionTop:
		return &xyPosition{x1, y1 - controlOffset(y1-y2, c)}
	default:
		return &xyPosition{x1, y1 + controlOffset(y2-y1, c)}
	}
}

func getBezierPath(sourceX, sourceY float64, sourcePosition position, targetX, targetY float64, targetPosition position, curvature float64) *bezierPath {
	source := controlWithCurvature(sourcePosition, sourceX, sourceY, targetX, targetY, curvature)
	target := controlWithCurvature(targetPosition, targetX, targetY, sourceX, sourceY, curvature)
	// getBezierEdgeCenter
	centerX := sourceX*0.125 + source.x*0.375 + target.x*0.375 + targetX*0.125
	centerY := sourceY*0.125 + source.y*0.375 + target.y*0.375 + targetY*0.125
	path := "M" + formatFloat(sourceX) + "," + formatFloat(sourceY) +
		" C" + formatFloat(source.x) + "," + formatFloat(source.y) +
		" " + formatFloat(target.x) + "," + formatFloat(target.y) +
		" " + formatFloat(targetX) + "," + formatFloat(targetY)
	return &bezierPath{path, centerX, centerY, math.Abs(centerX - sourceX), math.Abs(centerY - sourceY)}
}

func elevatedNodeZ(node *flowNode, elevateOnSelect bool) float64 {
	if node.parentID != nil || elevateOnSelect && node.selected == yes {
		return node.internals.z
	}
	return 0
}

func elevatedEdgeZIndex(sourceNode, targetNode *flowNode, selected bool, zIndex float64, elevateOnSelect bool, mode zIndexMode) float64 {
	if mode == zIndexManual {
		return zIndex
	}
	edgeZ := zIndex
	if elevateOnSelect && selected {
		edgeZ = zIndex + 1000
	}
	return edgeZ + max(elevatedNodeZ(sourceNode, elevateOnSelect), elevatedNodeZ(targetNode, elevateOnSelect))
}

func isEdgeVisible(sourceNode, targetNode *flowNode, width, height float64, t *transform) bool {
	edgeBox := boundsOfBoxes(nodeToBox(sourceNode), nodeToBox(targetNode))
	if edgeBox.x == edgeBox.x2 {
		edgeBox.x2++
	}
	if edgeBox.y == edgeBox.y2 {
		edgeBox.y2++
	}
	view := &rect{-t.x / t.zoom, -t.y / t.zoom, width / t.zoom, height / t.zoom}
	return overlappingArea(view, boxToRect(edgeBox)) > 0
}
