package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

// utils/store.ts of @xyflow/system: node adoption (flat graphs) and the connection lookup.

const selectedNodeZ = 1000

var infiniteExtent = &coordinateExtent{
	&xyPosition{math.Inf(-1), math.Inf(-1)}, &xyPosition{math.Inf(1), math.Inf(1)},
}

// adoptOptions has zero values for absent options; mergeOptions fills them in.
type adoptOptions struct {
	nodeOrigin                          *xyPosition
	nodeExtent                          *coordinateExtent
	elevateNodesOnSelect, checkEquality flag
	zIndexMode                          zIndexMode
}

var defaultOptions = &adoptOptions{&xyPosition{0, 0}, infiniteExtent, yes, yes, zIndexBasic}

type adoption struct {
	nodesInitialized, hasSelectedNodes bool
	updatedNodes                       *orderedSet
}

func mergeOptions(base, incoming *adoptOptions) *adoptOptions {
	merged := *base
	if incoming.nodeOrigin != nil {
		merged.nodeOrigin = incoming.nodeOrigin
	}
	if incoming.nodeExtent != nil {
		merged.nodeExtent = incoming.nodeExtent
	}
	if incoming.elevateNodesOnSelect != unset {
		merged.elevateNodesOnSelect = incoming.elevateNodesOnSelect
	}
	if incoming.checkEquality != unset {
		merged.checkEquality = incoming.checkEquality
	}
	if incoming.zIndexMode != "" {
		merged.zIndexMode = incoming.zIndexMode
	}
	return &merged
}

func positionAbsolute(node *flowNode, origin *xyPosition, extent *coordinateExtent) *xyPosition {
	return clampPosition(nodePositionWithOrigin(node, origin), extent, nodeDimensions(node))
}

func parseHandles(userNode, internalNode *flowNode) *nodeHandleBounds {
	if userNode.handles == nil {
		if userNode.measured == nil || internalNode == nil {
			return nil
		}
		return internalNode.internals.handleBounds
	}
	bounds := &nodeHandleBounds{}
	for _, handle := range userNode.handles {
		b := &handleBounds{handle.id, numberOr(handle.width, 1), numberOr(handle.height, 1), userNode.id, handle.x, handle.y,
			handle.position, handle.kind}
		if handle.kind == handleSource {
			bounds.source = append(bounds.source, b)
		} else {
			bounds.target = append(bounds.target, b)
		}
	}
	return bounds
}

func calculateZ(node *flowNode, selectedZ float64, mode zIndexMode) float64 {
	zIndex := 0.0
	if isSet(node.zIndex) && !math.IsInf(float64(node.zIndex), 0) {
		zIndex = float64(node.zIndex)
	}
	if mode == zIndexManual || node.selected != yes {
		return zIndex
	}
	return zIndex + selectedZ
}

func updateNode(node *flowNode, nodes *nodeLookup, updated *orderedSet) {
	if !updated.has(node.id) {
		updated.set(node.id, nil)
	}
	// React compares snapshots by identity across both renders and subscription checks.
	node.snapshot = js.MakeWrapper(node)
	nodes.set(node.id, node)
}

func adoptUserNodes(userNodes []*flowNode, nodes *nodeLookup, parents *parentLookup, options *adoptOptions) *adoption {
	merged := mergeOptions(defaultOptions, options)
	previous := nodes.clone()
	for _, userNode := range userNodes {
		if userNode.parentID != nil {
			panic("sub-flows are not part of this port")
		}
	}
	selectedZ := 0.0
	if merged.elevateNodesOnSelect == yes && merged.zIndexMode != zIndexManual {
		selectedZ = selectedNodeZ
	}
	result := &adoption{nodesInitialized: len(userNodes) > 0, updatedNodes: newOrderedMap[*struct{}]()}
	nodes.clear()
	parents.clear()
	for _, userNode := range userNodes {
		internalNode := previous.get(userNode.id)
		if merged.checkEquality == yes && internalNode != nil && userNode == internalNode.internals.userNode {
			nodes.set(userNode.id, internalNode)
		} else {
			size := &measured{absent, absent}
			if userNode.measured != nil {
				size.width, size.height = userNode.measured.width, userNode.measured.height
			}
			bounds := parseHandles(userNode, internalNode)
			internalNode = userNode.clone()
			internalNode.measured = size
			internalNode.internals = &internals{
				positionAbsolute: positionAbsolute(userNode, merged.nodeOrigin, merged.nodeExtent),
				handleBounds:     bounds,
				z:                calculateZ(userNode, selectedZ, merged.zIndexMode),
				userNode:         userNode,
			}
			updateNode(internalNode, nodes, result.updatedNodes)
		}
		size := internalNode.measured
		if (size == nil || !isSet(size.width) || !isSet(size.height)) && !internalNode.hidden {
			result.nodesInitialized = false
		}
		result.hasSelectedNodes = result.hasSelectedNodes || userNode.selected == yes
	}
	for e := previous.first; e != nil; e = e.next {
		node := nodes.get(e.key)
		if node == nil {
			result.updatedNodes.set(e.key, nil)
		} else if node.internals.isParent && !parents.has(e.key) {
			next, nextInternals := *node, *node.internals
			nextInternals.isParent = false
			next.internals = &nextInternals
			updateNode(&next, nodes, result.updatedNodes)
		}
	}
	return result
}

// connectionMap returns the connections of a key, cloned the first time an update touches them.
func connectionMap(key string, lookup *connectionLookup, updatedKeys stringSet) *connections {
	existing := lookup.get(key)
	if existing != nil && updatedKeys[key] {
		return existing
	}
	var m *connections
	if existing != nil {
		m = existing.clone()
	} else {
		m = newOrderedMap[*connection]()
	}
	updatedKeys[key] = true
	lookup.set(key, m)
	return m
}

func addConnection(kind handleKind, c *connection, key string, lookup *connectionLookup, nodeID string, handleID *string, updatedKeys stringSet) {
	connectionMap(nodeID, lookup, updatedKeys).set(key, c)
	connectionMap(nodeID+"-"+string(kind), lookup, updatedKeys).set(key, c)
	if handleID != nil {
		connectionMap(nodeID+"-"+string(kind)+"-"+*handleID, lookup, updatedKeys).set(key, c)
	}
}

func removeConnection(kind handleKind, connectionKey string, lookup *connectionLookup, nodeID string, handleID *string, updatedKeys stringSet) {
	keys := []string{nodeID, nodeID + "-" + string(kind)}
	if handleID != nil {
		keys = append(keys, nodeID+"-"+string(kind)+"-"+*handleID)
	}
	for _, key := range keys {
		if !lookup.has(key) {
			continue
		}
		m := connectionMap(key, lookup, updatedKeys)
		m.delete(connectionKey)
		if m.size() == 0 {
			lookup.delete(key)
		}
	}
}

func orNull(handleID *string) string {
	if handleID == nil {
		return "null"
	}
	return *handleID
}

func syncEdgeConnections(lookup *connectionLookup, edge *flowEdge, add bool, updatedKeys stringSet) {
	c := &connection{edge.id, edge.source, edge.target, edge.sourceHandle, edge.targetHandle}
	sourceKey := c.source + "-" + orNull(c.sourceHandle) + "--" + c.target + "-" + orNull(c.targetHandle)
	targetKey := c.target + "-" + orNull(c.targetHandle) + "--" + c.source + "-" + orNull(c.sourceHandle)
	if add {
		addConnection(handleSource, c, targetKey, lookup, c.source, c.sourceHandle, updatedKeys)
		addConnection(handleTarget, c, sourceKey, lookup, c.target, c.targetHandle, updatedKeys)
	} else {
		removeConnection(handleSource, targetKey, lookup, c.source, c.sourceHandle, updatedKeys)
		removeConnection(handleTarget, sourceKey, lookup, c.target, c.targetHandle, updatedKeys)
	}
}

func sameHandle(a, b *string) bool { return a == b || a != nil && b != nil && *a == *b }

// updateConnectionLookup returns the ids of the edges that changed.
func updateConnectionLookup(lookup *connectionLookup, edges *edgeLookup, userEdges []*flowEdge) *orderedSet {
	previous := edges.clone()
	updatedEdges := newOrderedMap[*struct{}]()
	updatedKeys := stringSet{}
	var toAdd []*flowEdge
	edges.clear()
	for _, edge := range userEdges {
		existing := previous.get(edge.id)
		if existing == edge {
			edges.set(edge.id, edge)
			continue
		}
		if existing == nil || existing.source != edge.source || existing.target != edge.target ||
			!sameHandle(existing.sourceHandle, edge.sourceHandle) || !sameHandle(existing.targetHandle, edge.targetHandle) {
			if existing != nil {
				syncEdgeConnections(lookup, existing, false, updatedKeys)
			}
			toAdd = append(toAdd, edge)
		}
		edge.snapshot = js.MakeWrapper(edge)
		edges.set(edge.id, edge)
		updatedEdges.set(edge.id, nil)
	}
	for e := previous.first; e != nil; e = e.next {
		if !edges.has(e.value.id) {
			syncEdgeConnections(lookup, e.value, false, updatedKeys)
			updatedEdges.set(e.value.id, nil)
		}
	}
	for _, edge := range toAdd {
		syncEdgeConnections(lookup, edge, true, updatedKeys)
	}
	return updatedEdges
}
