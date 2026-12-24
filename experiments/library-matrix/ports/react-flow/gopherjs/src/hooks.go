package main

import "github.com/gopherjs/gopherjs/js"

// The contexts and hooks of @xyflow/react. The subscribe closures of useInternalNode and useEdge and
// the snapshot functions given to useStore are new on every render, as in the original.

type handleConfig struct{ rfID, noPanClassName string }

var (
	storeContext        = react.Call("createContext", nil)
	handleConfigContext = react.Call("createContext", nil)
	nodeIDContext       = react.Call("createContext", nil)
)

func useStores() *stores { return useContext[stores](storeContext) }

// useStore takes the snapshot function instead of a selector: a selector would be a Go func value that
// the snapshot function calls, which makes the latter resumable. In the original the selector is new on
// every render, so its useCallback never returns an earlier snapshot function; neither does this one.
func useStore[S, T any](s *store[S], selectState func() T) *js.Object {
	getSnapshot := react.Call("useCallback", selectState, array.Call("of", s.identity, selectState))
	return react.Call("useSyncExternalStore", s.subscribe, getSnapshot, getSnapshot)
}

func sameIDs(a, b *idList) bool {
	if a == nil || len(a.items) != len(b.items) {
		return false
	}
	for i, id := range a.items {
		if id != b.items[i] {
			return false
		}
	}
	return true
}

// shallowIDs returns the list of the previous snapshot if the new one is equal.
func shallowIDs(previous *js.Object, next *idList) *js.Object {
	if current := previous.Get("current"); sameIDs(record[idList](current), next) {
		return current
	}
	snapshot := js.MakeWrapper(next)
	previous.Set("current", snapshot)
	return snapshot
}

func useInternalNode(id string) *flowNode {
	s := useStores()
	getSnapshot := func() *js.Object {
		if node := s.nodes.state.nodeLookup.get(id); node != nil {
			return node.snapshot
		}
		return nil
	}
	subscribe := func(listener *js.Object) func() { return s.nodeListeners.subscribe(id, listener) }
	return useSyncExternalStore[flowNode](subscribe, getSnapshot)
}

func useEdge(id string) *flowEdge {
	s := useStores()
	getSnapshot := func() *js.Object {
		if edge := s.edges.state.edgeLookup.get(id); edge != nil {
			return edge.snapshot
		}
		return nil
	}
	subscribe := func(listener *js.Object) func() { return s.edgeListeners.subscribe(id, listener) }
	return useSyncExternalStore[flowEdge](subscribe, getSnapshot)
}

// useStateIf subscribes to the whole state of a store, or to nil.
func useStateIf[S any](s *store[S], wanted bool) *S {
	return record[S](useStore(s, func() *js.Object {
		if wanted {
			return s.snapshot
		}
		return nil
	}))
}

func useVisibleNodeIDs(onlyVisible bool) []string {
	s := useStores()
	viewport := useStateIf(s.viewport, onlyVisible)
	previous := react.Call("useRef", nil)
	return record[idList](useStore(s.nodes, func() *js.Object {
		lookup := s.nodes.state.nodeLookup
		if !onlyVisible {
			return shallowIDs(previous, &idList{lookup.keys()})
		}
		nodes := nodesInside(lookup, &rect{0, 0, viewport.width, viewport.height}, viewport.transform, true)
		ids := make([]string, len(nodes))
		for i, node := range nodes {
			ids[i] = node.id
		}
		return shallowIDs(previous, &idList{ids})
	})).items
}

func useVisibleEdgeIDs(onlyVisible bool) []string {
	s := useStores()
	viewport := useStateIf(s.viewport, onlyVisible)
	nodes := useStateIf(s.nodes, onlyVisible)
	previous := react.Call("useRef", nil)
	return record[idList](useStore(s.edges, func() *js.Object {
		edges := s.edges.state.edges.items
		if !onlyVisible {
			ids := make([]string, len(edges))
			for i, edge := range edges {
				ids[i] = edge.id
			}
			return shallowIDs(previous, &idList{ids})
		}
		var ids []string
		for _, edge := range edges {
			sourceNode := nodes.nodeLookup.get(edge.source)
			targetNode := nodes.nodeLookup.get(edge.target)
			if sourceNode != nil && targetNode != nil &&
				isEdgeVisible(sourceNode, targetNode, viewport.width, viewport.height, viewport.transform) {
				ids = append(ids, edge.id)
			}
		}
		return shallowIDs(previous, &idList{ids})
	})).items
}
