package main

import "github.com/gopherjs/gopherjs/js"

// store/index.ts and store/pubsub.ts of @xyflow/react, and zustand's vanilla store.

// listeners are the listeners of a store, in the order in which they were added. As with a JavaScript
// Set, a walk visits a listener that is added meanwhile and skips one that is removed. Go maps have
// no order, hence the links. The listeners are JS functions, which Invoke calls directly; a call of a
// Go func value could block, so that all its callers would compile to resumable functions.
type listeners struct {
	head, last *listener
	size       int
}

type listener struct {
	function       *js.Object
	previous, next *listener
	removed        bool
}

func newListeners() *listeners {
	head := &listener{}
	return &listeners{head: head, last: head}
}

func (l *listeners) add(function *js.Object) *listener {
	e := &listener{function: function, previous: l.last}
	l.last.next = e
	l.last = e
	l.size++
	return e
}

// subscribe returns the function that removes the listener.
func (l *listeners) subscribe(function *js.Object) func() {
	e := l.add(function)
	return func() { l.remove(e) }
}

func (l *listeners) remove(e *listener) {
	if e.removed {
		return
	}
	e.removed = true
	e.previous.next = e.next
	if e.next != nil {
		e.next.previous = e.previous
	} else {
		l.last = e.previous
	}
	l.size--
}

func (l *listeners) notify() {
	for e := l.head.next; e != nil; {
		e.function.Invoke()
		// A removed entry leads back to the last one before it that is still there.
		place := e
		for place.removed {
			place = place.previous
		}
		e = place.next
	}
}

// store holds a state that setState replaces.
type store[S any] struct {
	state     *S
	listeners *listeners
	// subscribe is one function per store, so that React subscribes once.
	subscribe          func(*js.Object) func()
	identity, snapshot *js.Object
}

func newStore[S any](state *S) *store[S] {
	l := newListeners()
	s := &store[S]{state: state, listeners: l, subscribe: l.subscribe, snapshot: js.MakeWrapper(state)}
	s.identity = js.MakeWrapper(s)
	return s
}

func (s *store[S]) setState(next *S) {
	s.state = next
	s.snapshot = js.MakeWrapper(next)
	s.listeners.notify()
}

// pubSub has listeners per element id.
type pubSub struct{ listeners map[string]*listeners }

func newPubSub() *pubSub { return &pubSub{map[string]*listeners{}} }

func (p *pubSub) subscribe(id string, function *js.Object) func() {
	set := p.listeners[id]
	if set == nil {
		set = newListeners()
		p.listeners[id] = set
	}
	e := set.add(function)
	return func() {
		set.remove(e)
		if set.size == 0 {
			delete(p.listeners, id)
		}
	}
}

func (p *pubSub) publish(ids *orderedSet) {
	for e := ids.first; e != nil; e = e.next {
		if set := p.listeners[e.key]; set != nil {
			set.notify()
		}
	}
}

type viewportState struct {
	transform     *transform
	width, height float64
}

type nodesState struct {
	nodes            *nodeList
	nodeLookup       *nodeLookup
	parentLookup     *parentLookup
	nodesInitialized bool
}

type edgesState struct {
	edges            *edgeList
	edgeLookup       *edgeLookup
	connectionLookup *connectionLookup
}

// connectionHandle is one end of a connection that is being dragged.
type connectionHandle struct {
	nodeID string
	kind   handleKind
}

type connectionState struct {
	fromHandle, toHandle *connectionHandle
	inProgress           bool
}

// optionsState has the change callbacks as JS functions, as useCallback returns them; nil is absent.
type optionsState struct {
	rfID, noPanClassName                                                                 string
	nodesDraggable, nodesConnectable, elementsSelectable, nodesFocusable, edgesFocusable bool
	connectionMode                                                                       connectionMode
	onNodesChange, onEdgesChange                                                         *js.Object
}

type dragItem struct{ position *xyPosition }

// stores are the five stores, the subscriptions per id and the actions.
type stores struct {
	viewport                                      *store[viewportState]
	nodes                                         *store[nodesState]
	edges                                         *store[edgesState]
	connection                                    *store[connectionState]
	options                                       *store[optionsState]
	nodeListeners, edgeListeners, handleListeners *pubSub
}

func newStores(t *transform, width, height float64) *stores {
	return &stores{
		viewport: newStore(&viewportState{t, width, height}),
		nodes: newStore(&nodesState{
			nodes: &nodeList{}, nodeLookup: newOrderedMap[*flowNode](), parentLookup: newOrderedMap[*nodeLookup](),
		}),
		edges: newStore(&edgesState{
			edges: &edgeList{}, edgeLookup: newOrderedMap[*flowEdge](), connectionLookup: newOrderedMap[*connections](),
		}),
		connection: newStore(&connectionState{}),
		options: newStore(&optionsState{
			rfID: "1", noPanClassName: "nopan", nodesDraggable: true, nodesConnectable: true, elementsSelectable: true,
			nodesFocusable: true, edgesFocusable: true, connectionMode: connectionStrict,
		}),
		nodeListeners: newPubSub(), edgeListeners: newPubSub(), handleListeners: newPubSub(),
	}
}

func (s *stores) emitNodeChanges(changes []*change[*flowNode]) {
	if callback := s.options.state.onNodesChange; len(changes) > 0 && callback != nil {
		callback.Invoke(js.MakeWrapper(newChangeset(changes)))
	}
}

func (s *stores) emitEdgeChanges(changes []*change[*flowEdge]) {
	if callback := s.options.state.onEdgesChange; len(changes) > 0 && callback != nil {
		callback.Invoke(js.MakeWrapper(newChangeset(changes)))
	}
}

func (s *stores) setNodes(nodes *nodeList) {
	state := s.nodes.state
	result := adoptUserNodes(nodes.items, state.nodeLookup, state.parentLookup, &adoptOptions{
		nodeOrigin: &xyPosition{0, 0}, nodeExtent: infiniteExtent, elevateNodesOnSelect: yes, checkEquality: yes,
		zIndexMode: zIndexBasic,
	})
	next := *s.nodes.state
	next.nodes, next.nodesInitialized = nodes, result.nodesInitialized
	s.nodes.setState(&next)
	s.nodeListeners.publish(result.updatedNodes)
}

func (s *stores) setEdges(edges *edgeList) {
	state := s.edges.state
	updatedEdges := updateConnectionLookup(state.connectionLookup, state.edgeLookup, edges.items)
	next := *s.edges.state
	next.edges = edges
	s.edges.setState(&next)
	s.edgeListeners.publish(updatedEdges)
}

func (s *stores) updateNodePositions(items *orderedMap[*dragItem], dragging bool) {
	var changes []*change[*flowNode]
	for e := items.first; e != nil; e = e.next {
		changes = append(changes, &change[*flowNode]{
			id: e.key, kind: changePosition, position: e.value.position, dragging: dragging,
		})
	}
	s.emitNodeChanges(changes)
}

func (s *stores) addSelectedNodes(ids []string) {
	s.emitNodeChanges(selectionChanges(s.nodes.state.nodeLookup, setOf(ids)))
	s.emitEdgeChanges(selectionChanges(s.edges.state.edgeLookup, stringSet{}))
}

func (s *stores) addSelectedEdges(ids []string) {
	s.emitEdgeChanges(selectionChanges(s.edges.state.edgeLookup, setOf(ids)))
	s.emitNodeChanges(selectionChanges(s.nodes.state.nodeLookup, stringSet{}))
}
