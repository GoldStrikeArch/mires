// The components of @xyflow/react and the controlled application of libraries/react-flow/reference.mjs.

/** A plain JS object filled in place, the usual way to write props. */
internal inline fun <T : Any> props(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)

/** Props of an HTML or SVG element. */
internal external interface Html {
    var className: String
    var ref: Ref<Node?>
    var style: Style
    var onClick: () -> Unit
    var tabIndex: Int?
    var role: String?
    var d: String
    var fill: String
    var strokeOpacity: Int
    var strokeWidth: Double
    var children: Any?
}

internal external interface Style {
    var position: String
    var zIndex: Double
    var transform: String
    var pointerEvents: String
    var visibility: String
    var width: Any?
    var height: Any?
    var top: Int
    var left: Int
}

internal external interface ProviderProps {
    var value: Any?
    var children: Any
}

private fun classes(vararg names: String?): String = names.filterNotNull().joinToString(" ")

// components/Handle, components/Nodes/DefaultNode

internal external interface HandleProps {
    var type: HandleType
    var position: Position
    var isConnectable: Boolean
}

private fun isHandle(handle: ConnectionHandle?, nodeId: String, type: HandleType): Boolean =
    handle != null && handle.nodeId == nodeId && handle.type === type

private val Handle = memo<HandleProps> { p ->
    val type = p.type
    val position = p.position
    val isConnectable = p.isConnectable
    val stores = useStores()
    val config = useContext(HandleConfigContext)!!
    val rfId = config.rfId
    val noPanClassName = config.noPanClassName
    val nodeId = useContext(NodeIdContext)!!
    val getSnapshot = { stores.connectionStore.state }
    val connection = useSyncExternalStore(
        { listener -> stores.handleListeners.subscribe("$nodeId-null-${type.value}", listener) }, getSnapshot, getSnapshot,
    )
    val fromHandle = connection.fromHandle
    val toHandle = connection.toHandle
    val isTarget = type === HandleType.Target
    val isEnd = fromHandle == null || fromHandle.type !== type
    jsx("div", props<Html> {
        asDynamic()["data-handleid"] = null
        asDynamic()["data-nodeid"] = nodeId
        asDynamic()["data-handlepos"] = position.value
        asDynamic()["data-id"] = "$rfId-$nodeId-null-${type.value}"
        className = classes(
            "react-flow__handle",
            "react-flow__handle-${position.value}",
            "nodrag",
            noPanClassName,
            if (isTarget) "target" else "source",
            if (isConnectable) "connectable" else null,
            "connectablestart",
            "connectableend",
            if (isHandle(fromHandle, nodeId, type)) "connectingfrom" else null,
            if (isHandle(toHandle, nodeId, type)) "connectingto" else null,
            if (isConnectable && (!connection.inProgress || isEnd)) "connectionindicator" else null,
        )
    })
}

internal external interface DefaultNodeProps {
    var id: String
    var data: NodeData
    var type: String
    var positionAbsoluteX: Double
    var positionAbsoluteY: Double
    var selected: Boolean
    var selectable: Boolean
    var draggable: Boolean
    var isConnectable: Boolean
    var dragging: Boolean
    var zIndex: Double
    var width: Double
    var height: Double
}

private fun handle(type: HandleType, position: Position, isConnectable: Boolean): dynamic =
    jsx(Handle, props<HandleProps> {
        this.type = type
        this.position = position
        this.isConnectable = isConnectable
    })

private val DefaultNode: (DefaultNodeProps) -> dynamic = { p ->
    jsxs(Fragment, props<Html> {
        children = arrayOf<Any>(
            handle(HandleType.Target, Position.Top, p.isConnectable),
            p.data.label,
            handle(HandleType.Source, Position.Bottom, p.isConnectable),
        )
    })
}

// components/NodeWrapper, container/NodeRenderer

internal external interface NodeWrapperProps {
    var id: String
    var noPanClassName: String
    var rfId: String
    var nodesDraggable: Boolean
    var nodesConnectable: Boolean
    var nodesFocusable: Boolean
    var elementsSelectable: Boolean
}

private val NodeWrapper = memo<NodeWrapperProps> { p ->
    val id = p.id
    val node = useInternalNode(id)!!
    val internals = node.internals
    val stores = useStores()
    val nodeRef = useRef<Node?>(null)
    val isDraggable = node.draggable ?: p.nodesDraggable
    val isSelectable = node.selectable ?: p.elementsSelectable
    val isConnectable = node.connectable ?: p.nodesConnectable
    val isFocusable = node.focusable ?: p.nodesFocusable
    val dimensions = getNodeDimensions(node)
    val position = internals.positionAbsolute
    jsx("div", props<Html> {
        className = classes(
            "react-flow__node",
            "react-flow__node-default",
            if (isDraggable) p.noPanClassName else null,
            if (node.selected == true) "selected" else null,
            if (isSelectable) "selectable" else null,
            if (isDraggable) "draggable" else null,
            if (node.dragging == true) "dragging" else null,
        )
        ref = nodeRef
        style = props<Style> {
            zIndex = internals.z
            transform = "translate(${position.x}px,${position.y}px)"
            pointerEvents = if (isSelectable || isDraggable) "all" else "none"
            visibility = if (nodeHasDimensions(node)) "visible" else "hidden"
            width = node.width
            height = node.height
        }
        asDynamic()["data-id"] = id
        asDynamic()["data-testid"] = "rf__node-$id"
        onClick = {
            if (isSelectable && stores.nodesStore.state.nodeLookup[id]!!.selected != true) {
                stores.addSelectedNodes(listOf(id))
            }
        }
        tabIndex = if (isFocusable) 0 else null
        role = if (isFocusable) "group" else null
        asDynamic()["aria-roledescription"] = "node"
        asDynamic()["aria-describedby"] = "react-flow__node-desc-${p.rfId}"
        children = jsx(NodeIdContext.Provider, props<ProviderProps> {
            value = id
            children = jsx(DefaultNode, props<DefaultNodeProps> {
                this.id = id
                data = node.data
                type = "default"
                positionAbsoluteX = position.x
                positionAbsoluteY = position.y
                selected = node.selected ?: false
                selectable = isSelectable
                draggable = isDraggable
                this.isConnectable = isConnectable
                dragging = node.dragging ?: false
                zIndex = internals.z
                width = dimensions.width
                height = dimensions.height
            })
        })
    })
}

internal external interface RendererProps {
    var onlyRenderVisibleElements: Boolean
}

private val NodeRenderer = memo<RendererProps> { p ->
    val optionsStore = useStores().optionsStore
    val rfId = useStore(optionsStore) { it.rfId }
    val noPanClassName = useStore(optionsStore) { it.noPanClassName }
    val nodesDraggable = useStore(optionsStore) { it.nodesDraggable }
    val nodesConnectable = useStore(optionsStore) { it.nodesConnectable }
    val nodesFocusable = useStore(optionsStore) { it.nodesFocusable }
    val elementsSelectable = useStore(optionsStore) { it.elementsSelectable }
    val nodeIds = useVisibleNodeIds(p.onlyRenderVisibleElements)
    jsx("div", props<Html> {
        className = "react-flow__nodes"
        style = props<Style> {
            position = "absolute"
            width = "100%"
            height = "100%"
            top = 0
            left = 0
        }
        children = Array<Any>(nodeIds.size) { index ->
            val id = nodeIds[index]
            jsx(NodeWrapper, props<NodeWrapperProps> {
                this.id = id
                this.noPanClassName = noPanClassName
                this.rfId = rfId
                this.nodesDraggable = nodesDraggable
                this.nodesConnectable = nodesConnectable
                this.nodesFocusable = nodesFocusable
                this.elementsSelectable = elementsSelectable
            }, id)
        }
    })
}

// components/Edges, components/EdgeWrapper, container/EdgeRenderer

internal external interface BezierEdgeProps {
    var id: String
    var source: String
    var target: String
    var selected: Boolean?
    var selectable: Boolean
    var sourceX: Double
    var sourceY: Double
    var targetX: Double
    var targetY: Double
    var sourcePosition: Position
    var targetPosition: Position
    var interactionWidth: Double?
}

private val BezierEdge = memo<BezierEdgeProps> { p ->
    val path = getBezierPath(p.sourceX, p.sourceY, p.sourcePosition, p.targetX, p.targetY, p.targetPosition).path
    jsxs(Fragment, props<Html> {
        children = arrayOf<Any>(
            jsx("path", props<Html> {
                d = path
                fill = "none"
                className = "react-flow__edge-path"
            }),
            jsx("path", props<Html> {
                d = path
                fill = "none"
                strokeOpacity = 0
                strokeWidth = p.interactionWidth ?: 20.0
                className = "react-flow__edge-interaction"
            }),
        )
    })
}

internal external interface EdgeWrapperProps {
    var id: String
    var edgesFocusable: Boolean
    var elementsSelectable: Boolean
    var noPanClassName: String
    var rfId: String
    var connectionMode: ConnectionMode
}

private class EdgeGeometry(val position: EdgePosition, val zIndex: Double)

private val EdgeWrapper = memo<EdgeWrapperProps> { p ->
    val id = p.id
    val connectionMode = p.connectionMode
    val edge = useEdge(id)!!
    val isFocusable = edge.focusable ?: p.edgesFocusable
    val isSelectable = edge.selectable ?: p.elementsSelectable
    val edgeRef = useRef<Node?>(null)
    val stores = useStores()
    val sourceNode = useInternalNode(edge.source)
    val targetNode = useInternalNode(edge.target)
    val geometry = useMemo<EdgeGeometry?>({
        if (sourceNode == null || targetNode == null) {
            null
        } else {
            val position = getEdgePosition(sourceNode, targetNode, null, null, connectionMode)
            val zIndex = getElevatedEdgeZIndex(
                sourceNode, targetNode, edge.selected ?: false, edge.zIndex ?: 0.0, true, ZIndexMode.Basic,
            )
            if (position == null) null else EdgeGeometry(position, zIndex)
        }
    }, arrayOf<Any?>(sourceNode, targetNode, edge, id, connectionMode))
    if (geometry == null) {
        null
    } else {
        val position = geometry.position
        jsx("svg", props<Html> {
            style = props<Style> { zIndex = geometry.zIndex }
            children = jsx("g", props<Html> {
                className = classes(
                    "react-flow__edge",
                    "react-flow__edge-default",
                    p.noPanClassName,
                    if (edge.selected == true) "selected" else null,
                    if (isSelectable) "selectable" else null,
                )
                onClick = { if (isSelectable) stores.addSelectedEdges(listOf(id)) }
                tabIndex = if (isFocusable) 0 else null
                role = if (isFocusable) "group" else "img"
                asDynamic()["aria-roledescription"] = "edge"
                asDynamic()["data-id"] = id
                asDynamic()["data-testid"] = "rf__edge-$id"
                asDynamic()["aria-label"] = "Edge from ${edge.source} to ${edge.target}"
                asDynamic()["aria-describedby"] = if (isFocusable) "react-flow__edge-desc-${p.rfId}" else null
                ref = edgeRef
                children = jsx(BezierEdge, props<BezierEdgeProps> {
                    this.id = id
                    source = edge.source
                    target = edge.target
                    selected = edge.selected
                    selectable = isSelectable
                    sourceX = position.sourceX
                    sourceY = position.sourceY
                    targetX = position.targetX
                    targetY = position.targetY
                    sourcePosition = position.sourcePosition
                    targetPosition = position.targetPosition
                    interactionWidth = edge.interactionWidth
                })
            })
        })
    }
}

private val EdgeRenderer = memo<RendererProps> { p ->
    val optionsStore = useStores().optionsStore
    val rfId = useStore(optionsStore) { it.rfId }
    val noPanClassName = useStore(optionsStore) { it.noPanClassName }
    val edgesFocusable = useStore(optionsStore) { it.edgesFocusable }
    val elementsSelectable = useStore(optionsStore) { it.elementsSelectable }
    val connectionMode = useStore(optionsStore) { it.connectionMode }
    val edgeIds = useVisibleEdgeIds(p.onlyRenderVisibleElements)
    jsx("div", props<Html> {
        className = "react-flow__edges"
        children = Array<Any>(edgeIds.size) { index ->
            val id = edgeIds[index]
            jsx(EdgeWrapper, props<EdgeWrapperProps> {
                this.id = id
                this.edgesFocusable = edgesFocusable
                this.elementsSelectable = elementsSelectable
                this.noPanClassName = noPanClassName
                this.rfId = rfId
                this.connectionMode = connectionMode
            }, id)
        }
    })
}

// container/Viewport: writes the transform to the DOM, so panning alone does not render

private fun toTransformString(transform: Transform): String =
    "translate(${transform.x}px,${transform.y}px) scale(${transform.zoom})"

private val Viewport: (Html) -> dynamic = { p ->
    val viewportStore = useStores().viewportStore
    val viewportRef = useRef<Node?>(null)
    val initialTransform = useState({ viewportStore.state.transform })[0].unsafeCast<Transform>()
    useLayoutEffect({
        var previous: Transform? = null
        val apply = {
            val transform = viewportStore.state.transform
            val before = previous
            if (before == null || transform.x != before.x || transform.y != before.y || transform.zoom != before.zoom) {
                previous = transform
                viewportRef.current?.style?.transform = toTransformString(transform)
            }
        }
        apply()
        viewportStore.subscribe(apply)
    }, arrayOf<Any>(viewportStore))
    jsx("div", props<Html> {
        ref = viewportRef
        className = "react-flow__viewport"
        style = props<Style> { transform = toTransformString(initialTransform) }
        children = p.children
    })
}

// components/StoreUpdater, components/ReactFlowProvider, container/ReactFlow

internal external interface FlowProps {
    var nodes: List<FlowNode>
    var edges: List<FlowEdge>
    var onNodesChange: OnNodesChange
    var onEdgesChange: OnEdgesChange
}

private class Previous(
    val nodes: List<FlowNode>?, val edges: List<FlowEdge>?, val onNodesChange: OnNodesChange?,
    val onEdgesChange: OnEdgesChange?,
)

private val StoreUpdater: (FlowProps) -> dynamic = { p ->
    val nodes = p.nodes
    val edges = p.edges
    val onNodesChange = p.onNodesChange
    val onEdgesChange = p.onEdgesChange
    val stores = useStores()
    val previous = useRef(Previous(null, null, null, null))
    useEffect({
        val optionsStore = stores.optionsStore
        if (nodes !== previous.current.nodes) stores.setNodes(nodes)
        if (edges !== previous.current.edges) stores.setEdges(edges)
        if (onNodesChange !== previous.current.onNodesChange) {
            optionsStore.setState(optionsStore.state.copy(onNodesChange = onNodesChange))
        }
        if (onEdgesChange !== previous.current.onEdgesChange) {
            optionsStore.setState(optionsStore.state.copy(onEdgesChange = onEdgesChange))
        }
        previous.current = Previous(nodes, edges, onNodesChange, onEdgesChange)
        undefined
    }, arrayOf<Any>(nodes, edges, onNodesChange, onEdgesChange))
    null
}

private val GraphView = memo<RendererProps> { p ->
    val optionsStore = useStores().optionsStore
    val rfId = useStore(optionsStore) { it.rfId }
    val noPanClassName = useStore(optionsStore) { it.noPanClassName }
    val config = useMemo({
        props<HandleConfig> {
            this.rfId = rfId
            this.noPanClassName = noPanClassName
        }
    }, arrayOf<Any>(rfId, noPanClassName))
    jsx(HandleConfigContext.Provider, props<ProviderProps> {
        value = config
        children = jsxs(Viewport, props<Html> {
            children = arrayOf<Any>(
                jsx(EdgeRenderer, props<RendererProps> { onlyRenderVisibleElements = p.onlyRenderVisibleElements }),
                jsx(NodeRenderer, props<RendererProps> { onlyRenderVisibleElements = p.onlyRenderVisibleElements }),
            )
        })
    })
}

internal external interface ReactFlowProps : FlowProps {
    var stores: Stores
    var onlyRenderVisibleElements: Boolean
}

private val ReactFlow: (ReactFlowProps) -> dynamic = { p ->
    jsxs(StoreContext.Provider, props<ProviderProps> {
        value = p.stores
        children = arrayOf<Any>(
            jsx(StoreUpdater, props<FlowProps> {
                nodes = p.nodes
                edges = p.edges
                onNodesChange = p.onNodesChange
                onEdgesChange = p.onEdgesChange
            }),
            jsx("div", props<Html> {
                className = "react-flow"
                children = jsx(GraphView, props<RendererProps> {
                    onlyRenderVisibleElements = p.onlyRenderVisibleElements
                })
            }),
        )
    })
}

internal typealias SetState<T> = ((T) -> T) -> Unit

/** What the application shows to the driver, as an instance ref would. */
internal class AppState(
    val nodes: List<FlowNode>, val edges: List<FlowEdge>, val setNodes: SetState<List<FlowNode>>,
    val setEdges: SetState<List<FlowEdge>>,
)

internal class AppHandle {
    lateinit var current: AppState
}

internal external interface AppProps {
    var initialNodes: List<FlowNode>
    var initialEdges: List<FlowEdge>
    var handle: AppHandle
    var stores: Stores
    var onlyRenderVisibleElements: Boolean
}

/** The application: controlled nodes and edges. */
internal val App: (AppProps) -> dynamic = { p ->
    val nodesState = useState(p.initialNodes)
    val edgesState = useState(p.initialEdges)
    val nodes = nodesState[0].unsafeCast<List<FlowNode>>()
    val setNodes = nodesState[1].unsafeCast<SetState<List<FlowNode>>>()
    val edges = edgesState[0].unsafeCast<List<FlowEdge>>()
    val setEdges = edgesState[1].unsafeCast<SetState<List<FlowEdge>>>()
    val onNodesChange =
        useCallback<OnNodesChange>({ changes -> setNodes { current -> changes.applyTo(current) } }, emptyArray<Any>())
    val onEdgesChange =
        useCallback<OnEdgesChange>({ changes -> setEdges { current -> changes.applyTo(current) } }, emptyArray<Any>())
    p.handle.current = AppState(nodes, edges, setNodes, setEdges)
    jsx(ReactFlow, props<ReactFlowProps> {
        stores = p.stores
        this.nodes = nodes
        this.edges = edges
        this.onNodesChange = onNodesChange
        this.onEdgesChange = onEdgesChange
        onlyRenderVisibleElements = p.onlyRenderVisibleElements
    })
}
