package main

import "github.com/gopherjs/gopherjs/js"

// The components of @xyflow/react and the controlled application of
// libraries/react-flow/reference.mjs.
//
// Component props are plain JS objects. The tagged fields read them directly,
// so React.memo sees the same shallow prop boundary as the original.
func memo[P any](render func(props *P) *js.Object) *js.Object {
	return react.Call("memo", render)
}

func classes(names ...string) string {
	joined := names[0]
	for _, name := range names[1:] {
		if name != "" {
			joined += " " + name
		}
	}
	return joined
}

func when(condition bool, name string) string {
	if condition {
		return name
	}
	return ""
}

// components/Handle, components/Nodes/DefaultNode

type handleProps struct {
	*js.Object
	Kind          handleKind `js:"kind"`
	Position      position   `js:"position"`
	IsConnectable bool       `js:"isConnectable"`
}

func isHandle(handle *connectionHandle, nodeID string, kind handleKind) bool {
	return handle != nil && handle.nodeID == nodeID && handle.kind == kind
}

var handle = memo(func(props *handleProps) *js.Object {
	kind, isConnectable := props.Kind, props.IsConnectable
	s := useStores()
	config := useContext[handleConfig](handleConfigContext)
	nodeID := react.Call("useContext", nodeIDContext).String()
	getSnapshot := func() *js.Object { return s.connection.snapshot }
	subscribe := func(listener *js.Object) func() {
		return s.handleListeners.subscribe(nodeID+"-null-"+string(kind), listener)
	}
	connection := useSyncExternalStore[connectionState](subscribe, getSnapshot)
	from, to := connection.fromHandle, connection.toHandle
	isEnd := from == nil || from.kind != kind
	side := "source"
	if kind == handleTarget {
		side = "target"
	}
	html := object.New()
	html.Set("data-handleid", nil)
	html.Set("data-nodeid", nodeID)
	html.Set("data-handlepos", string(props.Position))
	html.Set("data-id", config.rfID+"-"+nodeID+"-null-"+string(kind))
	html.Set("className", classes(
		"react-flow__handle",
		"react-flow__handle-"+string(props.Position),
		"nodrag",
		config.noPanClassName,
		side,
		when(isConnectable, "connectable"),
		"connectablestart",
		"connectableend",
		when(isHandle(from, nodeID, kind), "connectingfrom"),
		when(isHandle(to, nodeID, kind), "connectingto"),
		when(isConnectable && (!connection.inProgress || isEnd), "connectionindicator"),
	))
	return tag("div", html)
})

func handleElement(kind handleKind, position position, isConnectable bool) *js.Object {
	props := object.New()
	props.Set("kind", string(kind))
	props.Set("position", string(position))
	props.Set("isConnectable", isConnectable)
	return jsx(handle, props)
}

type defaultNodeProps struct {
	*js.Object
	Data          *nodeData `js:"data"`
	IsConnectable bool      `js:"isConnectable"`
}

func defaultNode(props *defaultNodeProps) *js.Object {
	html := object.New()
	html.Set("children", array.Call("of",
		handleElement(handleTarget, positionTop, props.IsConnectable),
		props.Data.label,
		handleElement(handleSource, positionBottom, props.IsConnectable),
	))
	return jsxs(fragment, html)
}

// components/NodeWrapper, container/NodeRenderer

type nodeWrapperProps struct {
	*js.Object
	ID                 string `js:"id"`
	NoPanClassName     string `js:"noPanClassName"`
	RFID               string `js:"rfID"`
	NodesDraggable     bool   `js:"nodesDraggable"`
	NodesConnectable   bool   `js:"nodesConnectable"`
	NodesFocusable     bool   `js:"nodesFocusable"`
	ElementsSelectable bool   `js:"elementsSelectable"`
}

var nodeWrapper = memo(func(props *nodeWrapperProps) *js.Object {
	id := props.ID
	node := useInternalNode(id)
	s := useStores()
	nodeRef := react.Call("useRef", nil)
	isDraggable := flagOr(node.draggable, props.NodesDraggable)
	isSelectable := flagOr(node.selectable, props.ElementsSelectable)
	isConnectable := flagOr(node.connectable, props.NodesConnectable)
	isFocusable := flagOr(node.focusable, props.NodesFocusable)
	size := nodeDimensions(node)
	at := node.internals.positionAbsolute

	data := object.New()
	data.Set("id", id)
	data.Set("data", node.data.snapshot)
	data.Set("type", "default")
	data.Set("positionAbsoluteX", at.x)
	data.Set("positionAbsoluteY", at.y)
	data.Set("selected", flagOr(node.selected, false))
	data.Set("selectable", isSelectable)
	data.Set("draggable", isDraggable)
	data.Set("isConnectable", isConnectable)
	data.Set("dragging", node.dragging)
	data.Set("zIndex", node.internals.z)
	data.Set("width", size.width)
	data.Set("height", size.height)

	provider := object.New()
	provider.Set("value", id)
	provider.Set("children", jsx(defaultNode, data))

	style := object.New()
	style.Set("zIndex", node.internals.z)
	style.Set("transform", "translate("+formatFloat(at.x)+"px,"+formatFloat(at.y)+"px)")
	if isSelectable || isDraggable {
		style.Set("pointerEvents", "all")
	} else {
		style.Set("pointerEvents", "none")
	}
	if nodeHasDimensions(node) {
		style.Set("visibility", "visible")
	} else {
		style.Set("visibility", "hidden")
	}
	setNumber(style, "width", node.width)
	setNumber(style, "height", node.height)

	html := object.New()
	html.Set("className", classes(
		"react-flow__node",
		"react-flow__node-default",
		when(isDraggable, props.NoPanClassName),
		when(node.selected == yes, "selected"),
		when(isSelectable, "selectable"),
		when(isDraggable, "draggable"),
		when(node.dragging, "dragging"),
	))
	html.Set("ref", nodeRef)
	html.Set("style", style)
	html.Set("data-id", id)
	html.Set("data-testid", "rf__node-"+id)
	html.Set("onClick", func() {
		if isSelectable && s.nodes.state.nodeLookup.get(id).selected != yes {
			s.addSelectedNodes([]string{id})
		}
	})
	setFocusable(html, isFocusable, js.Undefined)
	html.Set("aria-roledescription", "node")
	html.Set("aria-describedby", "react-flow__node-desc-"+props.RFID)
	html.Set("children", jsx(nodeIDContext.Get("Provider"), provider))
	return tag("div", html)
})

// setFocusable sets the tab index and the role of a node or an edge.
func setFocusable(html *js.Object, isFocusable bool, otherRole interface{}) {
	if isFocusable {
		html.Set("tabIndex", 0)
		html.Set("role", "group")
	} else {
		html.Set("tabIndex", js.Undefined)
		html.Set("role", otherRole)
	}
}

type rendererProps struct {
	*js.Object
	OnlyRenderVisibleElements bool `js:"onlyRenderVisibleElements"`
}

func rendererElement(kind *js.Object, onlyRenderVisibleElements bool) *js.Object {
	props := object.New()
	props.Set("onlyRenderVisibleElements", onlyRenderVisibleElements)
	return jsx(kind, props)
}

var nodeRenderer = memo(func(props *rendererProps) *js.Object {
	options := useStores().options
	rfID := useStore(options, func() string { return options.state.rfID })
	noPanClassName := useStore(options, func() string { return options.state.noPanClassName })
	nodesDraggable := useStore(options, func() bool { return options.state.nodesDraggable })
	nodesConnectable := useStore(options, func() bool { return options.state.nodesConnectable })
	nodesFocusable := useStore(options, func() bool { return options.state.nodesFocusable })
	elementsSelectable := useStore(options, func() bool { return options.state.elementsSelectable })
	nodeIDs := useVisibleNodeIDs(props.OnlyRenderVisibleElements)
	children := array.New(len(nodeIDs))
	for i, id := range nodeIDs {
		p := object.New()
		p.Set("id", id)
		p.Set("noPanClassName", noPanClassName)
		p.Set("rfID", rfID)
		p.Set("nodesDraggable", nodesDraggable)
		p.Set("nodesConnectable", nodesConnectable)
		p.Set("nodesFocusable", nodesFocusable)
		p.Set("elementsSelectable", elementsSelectable)
		children.SetIndex(i, jsxKeyed(nodeWrapper, p, id))
	}
	style := object.New()
	style.Set("position", "absolute")
	style.Set("width", "100%")
	style.Set("height", "100%")
	style.Set("top", 0)
	style.Set("left", 0)
	html := object.New()
	html.Set("className", "react-flow__nodes")
	html.Set("style", style)
	html.Set("children", children)
	return tag("div", html)
})

// components/Edges, components/EdgeWrapper, container/EdgeRenderer

type bezierEdgeProps struct {
	*js.Object
	SourceX          float64  `js:"sourceX"`
	SourceY          float64  `js:"sourceY"`
	TargetX          float64  `js:"targetX"`
	TargetY          float64  `js:"targetY"`
	SourcePosition   position `js:"sourcePosition"`
	TargetPosition   position `js:"targetPosition"`
	InteractionWidth number   `js:"interactionWidth"`
}

func pathElement(path, class string, interactionWidth number) *js.Object {
	props := object.New()
	props.Set("d", path)
	props.Set("fill", "none")
	if isSet(interactionWidth) {
		props.Set("strokeOpacity", 0)
		props.Set("strokeWidth", float64(interactionWidth))
	}
	props.Set("className", class)
	return tag("path", props)
}

var bezierEdge = memo(func(props *bezierEdgeProps) *js.Object {
	path := getBezierPath(props.SourceX, props.SourceY, props.SourcePosition, props.TargetX, props.TargetY,
		props.TargetPosition, 0.25).path
	html := object.New()
	html.Set("children", array.Call("of",
		pathElement(path, "react-flow__edge-path", absent),
		pathElement(path, "react-flow__edge-interaction", number(numberOr(props.InteractionWidth, 20))),
	))
	return jsxs(fragment, html)
})

type edgeWrapperProps struct {
	*js.Object
	ID                 string         `js:"id"`
	EdgesFocusable     bool           `js:"edgesFocusable"`
	ElementsSelectable bool           `js:"elementsSelectable"`
	NoPanClassName     string         `js:"noPanClassName"`
	RFID               string         `js:"rfID"`
	ConnectionMode     connectionMode `js:"connectionMode"`
}

type edgeGeometry struct {
	position *edgePosition
	zIndex   float64
}

var edgeWrapper = memo(func(props *edgeWrapperProps) *js.Object {
	id, mode := props.ID, props.ConnectionMode
	edge := useEdge(id)
	isFocusable := flagOr(edge.focusable, props.EdgesFocusable)
	isSelectable := flagOr(edge.selectable, props.ElementsSelectable)
	edgeRef := react.Call("useRef", nil)
	s := useStores()
	sourceNode := useInternalNode(edge.source)
	targetNode := useInternalNode(edge.target)
	geometry := record[edgeGeometry](react.Call("useMemo", func() *js.Object {
		if sourceNode == nil || targetNode == nil {
			return nil
		}
		at := edgePositionOf(sourceNode, targetNode, nil, nil, mode)
		zIndex := elevatedEdgeZIndex(sourceNode, targetNode, edge.selected == yes, numberOr(edge.zIndex, 0), true, zIndexBasic)
		if at == nil {
			return nil
		}
		return js.MakeWrapper(&edgeGeometry{at, zIndex})
	}, array.Call("of", sourceNode.identity(), targetNode.identity(), edge.snapshot, id, mode)))
	if geometry == nil {
		return nil
	}
	at := geometry.position

	bezier := object.New()
	bezier.Set("id", id)
	bezier.Set("source", edge.source)
	bezier.Set("target", edge.target)
	bezier.Set("selected", edge.selected)
	bezier.Set("selectable", isSelectable)
	bezier.Set("sourceX", at.sourceX)
	bezier.Set("sourceY", at.sourceY)
	bezier.Set("targetX", at.targetX)
	bezier.Set("targetY", at.targetY)
	bezier.Set("sourcePosition", at.sourcePosition)
	bezier.Set("targetPosition", at.targetPosition)
	bezier.Set("interactionWidth", float64(edge.interactionWidth))

	g := object.New()
	g.Set("className", classes(
		"react-flow__edge",
		"react-flow__edge-default",
		props.NoPanClassName,
		when(edge.selected == yes, "selected"),
		when(isSelectable, "selectable"),
	))
	g.Set("onClick", func() {
		if isSelectable {
			s.addSelectedEdges([]string{id})
		}
	})
	setFocusable(g, isFocusable, "img")
	g.Set("aria-roledescription", "edge")
	g.Set("data-id", id)
	g.Set("data-testid", "rf__edge-"+id)
	g.Set("aria-label", "Edge from "+edge.source+" to "+edge.target)
	if isFocusable {
		g.Set("aria-describedby", "react-flow__edge-desc-"+props.RFID)
	} else {
		g.Set("aria-describedby", js.Undefined)
	}
	g.Set("ref", edgeRef)
	g.Set("children", jsx(bezierEdge, bezier))

	style := object.New()
	style.Set("zIndex", geometry.zIndex)
	svg := object.New()
	svg.Set("style", style)
	svg.Set("children", tag("g", g))
	return tag("svg", svg)
})

var edgeRenderer = memo(func(props *rendererProps) *js.Object {
	options := useStores().options
	rfID := useStore(options, func() string { return options.state.rfID })
	noPanClassName := useStore(options, func() string { return options.state.noPanClassName })
	edgesFocusable := useStore(options, func() bool { return options.state.edgesFocusable })
	elementsSelectable := useStore(options, func() bool { return options.state.elementsSelectable })
	mode := useStore(options, func() connectionMode { return options.state.connectionMode })
	edgeIDs := useVisibleEdgeIDs(props.OnlyRenderVisibleElements)
	children := array.New(len(edgeIDs))
	for i, id := range edgeIDs {
		p := object.New()
		p.Set("id", id)
		p.Set("edgesFocusable", edgesFocusable)
		p.Set("elementsSelectable", elementsSelectable)
		p.Set("noPanClassName", noPanClassName)
		p.Set("rfID", rfID)
		p.Set("connectionMode", mode)
		children.SetIndex(i, jsxKeyed(edgeWrapper, p, id))
	}
	html := object.New()
	html.Set("className", "react-flow__edges")
	html.Set("children", children)
	return tag("div", html)
})

// container/Viewport: writes the transform to the DOM, so panning alone does not render

func toTransformString(t *transform) string {
	return "translate(" + formatFloat(t.x) + "px," + formatFloat(t.y) + "px) scale(" + formatFloat(t.zoom) + ")"
}

type viewportProps struct {
	*js.Object
	Children *js.Object `js:"children"`
}

func viewport(props *viewportProps) *js.Object {
	store := useStores().viewport
	viewportRef := react.Call("useRef", nil)
	initial := react.Call("useState", func() *js.Object { return js.MakeWrapper(store.state.transform) }).Index(0)
	react.Call("useLayoutEffect", func() func() {
		var previous *transform
		apply := js.MakeFunc(func(_ *js.Object, _ []*js.Object) any {
			t := store.state.transform
			if previous != nil && t.x == previous.x && t.y == previous.y && t.zoom == previous.zoom {
				return nil
			}
			previous = t
			if node := viewportRef.Get("current"); node != nil {
				node.Get("style").Set("transform", toTransformString(t))
			}
			return nil
		})
		apply.Invoke()
		return store.listeners.subscribe(apply)
	}, array.Call("of", store.identity))
	style := object.New()
	style.Set("transform", toTransformString(record[transform](initial)))
	html := object.New()
	html.Set("ref", viewportRef)
	html.Set("className", "react-flow__viewport")
	html.Set("style", style)
	html.Set("children", props.Children)
	return tag("div", html)
}

// components/StoreUpdater, components/ReactFlowProvider, container/ReactFlow

type storeUpdaterProps struct {
	*js.Object
	Nodes         *js.Object `js:"nodes"`
	Edges         *js.Object `js:"edges"`
	OnNodesChange *js.Object `js:"onNodesChange"`
	OnEdgesChange *js.Object `js:"onEdgesChange"`
}

func storeUpdater(props *storeUpdaterProps) *js.Object {
	nodes, edges, onNodesChange, onEdgesChange := props.Nodes, props.Edges, props.OnNodesChange, props.OnEdgesChange
	s := useStores()
	previous := react.Call("useRef", object.New())
	react.Call("useEffect", func() {
		last := previous.Get("current")
		if nodes != last.Get("nodes") {
			s.setNodes(record[nodeList](nodes))
		}
		if edges != last.Get("edges") {
			s.setEdges(record[edgeList](edges))
		}
		if onNodesChange != last.Get("onNodesChange") {
			next := *s.options.state
			next.onNodesChange = onNodesChange
			s.options.setState(&next)
		}
		if onEdgesChange != last.Get("onEdgesChange") {
			next := *s.options.state
			next.onEdgesChange = onEdgesChange
			s.options.setState(&next)
		}
		next := object.New()
		next.Set("nodes", nodes)
		next.Set("edges", edges)
		next.Set("onNodesChange", onNodesChange)
		next.Set("onEdgesChange", onEdgesChange)
		previous.Set("current", next)
	}, array.Call("of", nodes, edges, onNodesChange, onEdgesChange))
	return nil
}

var graphView = memo(func(props *rendererProps) *js.Object {
	options := useStores().options
	rfID := useStore(options, func() string { return options.state.rfID })
	noPanClassName := useStore(options, func() string { return options.state.noPanClassName })
	config := react.Call("useMemo", func() *js.Object {
		return js.MakeWrapper(&handleConfig{rfID.String(), noPanClassName.String()})
	}, array.Call("of", rfID, noPanClassName))
	children := object.New()
	children.Set("children", array.Call("of",
		rendererElement(edgeRenderer, props.OnlyRenderVisibleElements),
		rendererElement(nodeRenderer, props.OnlyRenderVisibleElements),
	))
	provider := object.New()
	provider.Set("value", config)
	provider.Set("children", jsxs(viewport, children))
	return jsx(handleConfigContext.Get("Provider"), provider)
})

type reactFlowProps struct {
	*js.Object
	Stores                    *js.Object `js:"stores"`
	Nodes                     *js.Object `js:"nodes"`
	Edges                     *js.Object `js:"edges"`
	OnNodesChange             *js.Object `js:"onNodesChange"`
	OnEdgesChange             *js.Object `js:"onEdgesChange"`
	OnlyRenderVisibleElements bool       `js:"onlyRenderVisibleElements"`
}

func reactFlow(props *reactFlowProps) *js.Object {
	updater := object.New()
	updater.Set("nodes", props.Nodes)
	updater.Set("edges", props.Edges)
	updater.Set("onNodesChange", props.OnNodesChange)
	updater.Set("onEdgesChange", props.OnEdgesChange)
	html := object.New()
	html.Set("className", "react-flow")
	html.Set("children", rendererElement(graphView, props.OnlyRenderVisibleElements))
	provider := object.New()
	provider.Set("value", props.Stores)
	provider.Set("children", array.Call("of", jsx(storeUpdater, updater), tag("div", html)))
	return jsxs(storeContext.Get("Provider"), provider)
}

// appHandle is what the application shows to the driver, as an instance ref would.
type appHandle struct {
	nodes              *nodeList
	edges              *edgeList
	setNodes, setEdges *js.Object
}

type appProps struct {
	*js.Object
	InitialNodes              *js.Object `js:"initialNodes"`
	InitialEdges              *js.Object `js:"initialEdges"`
	Handle                    *appHandle `js:"handle"`
	Stores                    *js.Object `js:"stores"`
	OnlyRenderVisibleElements bool       `js:"onlyRenderVisibleElements"`
}

func updateNodes(setNodes *js.Object, changes *changeset[*flowNode]) {
	setNodes.Invoke(func(current *nodeList) *js.Object { return js.MakeWrapper(&nodeList{changes.applyTo(current.items)}) })
}

func updateEdges(setEdges *js.Object, changes *changeset[*flowEdge]) {
	setEdges.Invoke(func(current *edgeList) *js.Object { return js.MakeWrapper(&edgeList{changes.applyTo(current.items)}) })
}

// app is the application: controlled nodes and edges.
func app(props *appProps) *js.Object {
	nodesState := react.Call("useState", props.InitialNodes)
	edgesState := react.Call("useState", props.InitialEdges)
	nodes, setNodes := nodesState.Index(0), nodesState.Index(1)
	edges, setEdges := edgesState.Index(0), edgesState.Index(1)
	onNodesChange := react.Call("useCallback",
		func(changes *changeset[*flowNode]) { updateNodes(setNodes, changes) }, array.New())
	onEdgesChange := react.Call("useCallback",
		func(changes *changeset[*flowEdge]) { updateEdges(setEdges, changes) }, array.New())
	*props.Handle = appHandle{
		record[nodeList](nodes), record[edgeList](edges), setNodes, setEdges,
	}
	flow := object.New()
	flow.Set("stores", props.Stores)
	flow.Set("nodes", nodes)
	flow.Set("edges", edges)
	flow.Set("onNodesChange", onNodesChange)
	flow.Set("onEdgesChange", onEdgesChange)
	flow.Set("onlyRenderVisibleElements", props.OnlyRenderVisibleElements)
	return jsx(reactFlow, flow)
}
