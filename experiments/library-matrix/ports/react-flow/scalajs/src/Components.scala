// The components of @xyflow/react and the controlled application of libraries/react-flow/reference.mjs.
package reactflow

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

import JsxRuntime.{Fragment, jsx, jsxs}

private object Classes:
  def join(names: js.Array[js.UndefOr[String]]): String = names.filter(_.isDefined).join(" ")
  def when(condition: Boolean, name: String): js.UndefOr[String] = if condition then name else js.undefined

import Classes.when

private type Click = js.Function0[Unit]

// components/Handle, components/Nodes/DefaultNode

trait HandleProps extends js.Object:
  val `type`: HandleType
  val position: Position
  val isConnectable: Boolean

private def isHandle(handle: js.UndefOr[ConnectionHandle], nodeId: String, kind: HandleType): Boolean =
  handle.isDefined && handle.get.nodeId == nodeId && (handle.get.kind eq kind)

val HandleView = React.memo[HandleProps] { props =>
  val kind = props.`type`
  val position = props.position
  val isConnectable = props.isConnectable
  val stores = useStores()
  val config = React.useContext(HandleConfigContext)
  val rfId = config.rfId
  val noPanClassName = config.noPanClassName
  val nodeId = React.useContext(NodeIdContext)
  val getSnapshot: js.Function0[ConnectionState] = () => stores.connectionStore.getState
  val connection = React.useSyncExternalStore(
    listener => stores.handleListeners.subscribe(s"$nodeId-null-${kind.name}", listener), getSnapshot, getSnapshot)
  val fromHandle = connection.fromHandle
  val toHandle = connection.toHandle
  val isTarget = kind eq HandleType.Target
  val isEnd = fromHandle.isEmpty || (fromHandle.get.kind ne kind)
  jsx("div", literal(
    `data-handleid` = null,
    `data-nodeid` = nodeId,
    `data-handlepos` = position.name,
    `data-id` = s"$rfId-$nodeId-null-${kind.name}",
    className = Classes.join(js.Array(
      "react-flow__handle",
      s"react-flow__handle-${position.name}",
      "nodrag",
      noPanClassName,
      if isTarget then "target" else "source",
      when(isConnectable, "connectable"),
      "connectablestart",
      "connectableend",
      when(isHandle(fromHandle, nodeId, kind), "connectingfrom"),
      when(isHandle(toHandle, nodeId, kind), "connectingto"),
      when(isConnectable && (!connection.inProgress || isEnd), "connectionindicator")
    ))
  ))
}

trait DefaultNodeProps extends js.Object:
  val data: NodeData
  val isConnectable: Boolean

private def handle(kind: HandleType, position: Position, isConnectable: Boolean): Element =
  jsx(HandleView, literal(
    `type` = kind.asInstanceOf[js.Any], position = position.asInstanceOf[js.Any], isConnectable = isConnectable))

val DefaultNode: Component[DefaultNodeProps] = props =>
  jsxs(Fragment, literal(children = js.Array[js.Any](
    handle(HandleType.Target, Position.Top, props.isConnectable),
    props.data.label,
    handle(HandleType.Source, Position.Bottom, props.isConnectable)
  )))

// components/NodeWrapper, container/NodeRenderer

trait NodeWrapperProps extends js.Object:
  val id: String
  val noPanClassName: String
  val rfId: String
  val nodesDraggable: Boolean
  val nodesConnectable: Boolean
  val nodesFocusable: Boolean
  val elementsSelectable: Boolean

val NodeWrapper = React.memo[NodeWrapperProps] { props =>
  val id = props.id
  val node = useInternalNode(id).get
  val internals = node.internals
  val stores = useStores()
  val nodeRef = React.useRef[DomNode](null)
  val isDraggable = node.draggable.getOrElse(props.nodesDraggable)
  val isSelectable = node.selectable.getOrElse(props.elementsSelectable)
  val isConnectable = node.connectable.getOrElse(props.nodesConnectable)
  val isFocusable = node.focusable.getOrElse(props.nodesFocusable)
  val dimensions = Geometry.getNodeDimensions(node)
  val onClick: Click = () =>
    if isSelectable && !stores.nodesStore.getState.nodeLookup.get(id).get.selected.getOrElse(false) then
      stores.addSelectedNodes(js.Array(id))
  val position = internals.positionAbsolute
  jsx("div", literal(
    className = Classes.join(js.Array(
      "react-flow__node",
      "react-flow__node-default",
      when(isDraggable, props.noPanClassName),
      when(node.selected.getOrElse(false), "selected"),
      when(isSelectable, "selectable"),
      when(isDraggable, "draggable"),
      when(node.dragging.getOrElse(false), "dragging")
    )),
    ref = nodeRef,
    style = literal(
      zIndex = internals.z,
      transform = s"translate(${position.x}px,${position.y}px)",
      pointerEvents = if isSelectable || isDraggable then "all" else "none",
      visibility = if Geometry.nodeHasDimensions(node) then "visible" else "hidden",
      width = node.width,
      height = node.height
    ),
    `data-id` = id,
    `data-testid` = s"rf__node-$id",
    onClick = onClick,
    tabIndex = if isFocusable then 0 else js.undefined,
    role = if isFocusable then "group" else js.undefined,
    `aria-roledescription` = "node",
    `aria-describedby` = s"react-flow__node-desc-${props.rfId}",
    children = jsx(NodeIdContext.Provider, literal(
      value = id,
      children = jsx(DefaultNode, literal(
        id = id,
        data = node.data.asInstanceOf[js.Any],
        `type` = "default",
        positionAbsoluteX = position.x,
        positionAbsoluteY = position.y,
        selected = node.selected.getOrElse(false),
        selectable = isSelectable,
        draggable = isDraggable,
        isConnectable = isConnectable,
        dragging = node.dragging.getOrElse(false),
        zIndex = internals.z,
        width = dimensions.width,
        height = dimensions.height
      ))
    ))
  ))
}

trait RendererProps extends js.Object:
  val onlyRenderVisibleElements: Boolean

val NodeRenderer = React.memo[RendererProps] { props =>
  val optionsStore = useStores().optionsStore
  val rfId = useStore(optionsStore, _.rfId)
  val noPanClassName = useStore(optionsStore, _.noPanClassName)
  val nodesDraggable = useStore(optionsStore, _.nodesDraggable)
  val nodesConnectable = useStore(optionsStore, _.nodesConnectable)
  val nodesFocusable = useStore(optionsStore, _.nodesFocusable)
  val elementsSelectable = useStore(optionsStore, _.elementsSelectable)
  val nodeIds = useVisibleNodeIds(props.onlyRenderVisibleElements)
  jsx("div", literal(
    className = "react-flow__nodes",
    style = literal(position = "absolute", width = "100%", height = "100%", top = 0, left = 0),
    children = nodeIds.map(id => jsx(NodeWrapper, literal(
      id = id, noPanClassName = noPanClassName, rfId = rfId, nodesDraggable = nodesDraggable,
      nodesConnectable = nodesConnectable, nodesFocusable = nodesFocusable, elementsSelectable = elementsSelectable
    ), id))
  ))
}

// components/Edges, components/EdgeWrapper, container/EdgeRenderer

trait BezierEdgeProps extends js.Object:
  val sourceX: Double
  val sourceY: Double
  val targetX: Double
  val targetY: Double
  val sourcePosition: Position
  val targetPosition: Position
  val interactionWidth: js.UndefOr[Double]

val BezierEdge = React.memo[BezierEdgeProps] { props =>
  val path = Edges.getBezierPath(props.sourceX, props.sourceY, props.sourcePosition, props.targetX, props.targetY,
    props.targetPosition).path
  jsxs(Fragment, literal(children = js.Array(
    jsx("path", literal(d = path, fill = "none", className = "react-flow__edge-path")),
    jsx("path", literal(d = path, fill = "none", strokeOpacity = 0, strokeWidth = props.interactionWidth.getOrElse(20.0),
      className = "react-flow__edge-interaction"))
  )))
}

trait EdgeWrapperProps extends js.Object:
  val id: String
  val edgesFocusable: Boolean
  val elementsSelectable: Boolean
  val noPanClassName: String
  val rfId: String
  val connectionMode: ConnectionMode

final class EdgeGeometry(val position: EdgePosition, val zIndex: Double)

val EdgeWrapper = React.memo[EdgeWrapperProps] { props =>
  val id = props.id
  val connectionMode = props.connectionMode
  val edge = useEdge(id).get
  val isFocusable = edge.focusable.getOrElse(props.edgesFocusable)
  val isSelectable = edge.selectable.getOrElse(props.elementsSelectable)
  val edgeRef = React.useRef[DomNode](null)
  val stores = useStores()
  val sourceNode = useInternalNode(edge.source)
  val targetNode = useInternalNode(edge.target)
  val geometry = React.useMemo[EdgeGeometry](
    () =>
      if sourceNode.isEmpty || targetNode.isEmpty then null
      else
        val position = Edges.getEdgePosition(sourceNode.get, targetNode.get, js.undefined, js.undefined, connectionMode)
        val zIndex = Edges.getElevatedEdgeZIndex(sourceNode.get, targetNode.get, edge.selected.getOrElse(false),
          edge.zIndex.getOrElse(0.0), true, ZIndexMode.Basic)
        if position.isEmpty then null else EdgeGeometry(position.get, zIndex),
    js.Array[Any](sourceNode, targetNode, edge, id, connectionMode)
  )
  if geometry == null then null
  else
    val position = geometry.position
    val onClick: Click = () => if isSelectable then stores.addSelectedEdges(js.Array(id))
    jsx("svg", literal(style = literal(zIndex = geometry.zIndex), children = jsx("g", literal(
      className = Classes.join(js.Array(
        "react-flow__edge",
        "react-flow__edge-default",
        props.noPanClassName,
        when(edge.selected.getOrElse(false), "selected"),
        when(isSelectable, "selectable")
      )),
      onClick = onClick,
      tabIndex = if isFocusable then 0 else js.undefined,
      role = if isFocusable then "group" else "img",
      `aria-roledescription` = "edge",
      `data-id` = id,
      `data-testid` = s"rf__edge-$id",
      `aria-label` = s"Edge from ${edge.source} to ${edge.target}",
      `aria-describedby` = if isFocusable then s"react-flow__edge-desc-${props.rfId}" else js.undefined,
      ref = edgeRef,
      children = jsx(BezierEdge, literal(
        id = id,
        source = edge.source,
        target = edge.target,
        selected = edge.selected,
        selectable = isSelectable,
        sourceX = position.sourceX,
        sourceY = position.sourceY,
        targetX = position.targetX,
        targetY = position.targetY,
        sourcePosition = position.sourcePosition.asInstanceOf[js.Any],
        targetPosition = position.targetPosition.asInstanceOf[js.Any],
        interactionWidth = edge.interactionWidth
      ))
    ))))
}

val EdgeRenderer = React.memo[RendererProps] { props =>
  val optionsStore = useStores().optionsStore
  val rfId = useStore(optionsStore, _.rfId)
  val noPanClassName = useStore(optionsStore, _.noPanClassName)
  val edgesFocusable = useStore(optionsStore, _.edgesFocusable)
  val elementsSelectable = useStore(optionsStore, _.elementsSelectable)
  val connectionMode = useStore(optionsStore, _.connectionMode)
  val edgeIds = useVisibleEdgeIds(props.onlyRenderVisibleElements)
  jsx("div", literal(
    className = "react-flow__edges",
    children = edgeIds.map(id => jsx(EdgeWrapper, literal(
      id = id, edgesFocusable = edgesFocusable, elementsSelectable = elementsSelectable,
      noPanClassName = noPanClassName, rfId = rfId, connectionMode = connectionMode.asInstanceOf[js.Any]
    ), id))
  ))
}

// container/Viewport: writes the transform to the DOM, so panning alone does not render

trait ViewportProps extends js.Object:
  val children: js.Any

private def toTransformString(transform: Transform): String =
  s"translate(${transform.x}px,${transform.y}px) scale(${transform.zoom})"

val Viewport: Component[ViewportProps] = props =>
  val viewportStore = useStores().viewportStore
  val viewportRef = React.useRef[DomNode](null)
  val initialTransform = React.useState[Transform](() => viewportStore.getState.transform)._1
  React.useLayoutEffect(
    () =>
      var previous: Transform = null
      val apply: Listener = () =>
        val transform = viewportStore.getState.transform
        if previous == null || transform.x != previous.x || transform.y != previous.y || transform.zoom != previous.zoom
        then
          previous = transform
          if viewportRef.current != null then viewportRef.current.style.transform = toTransformString(transform)
      apply()
      viewportStore.subscribe(apply),
    js.Array[Any](viewportStore)
  )
  jsx("div", literal(
    ref = viewportRef,
    className = "react-flow__viewport",
    style = literal(transform = toTransformString(initialTransform)),
    children = props.children
  ))

// components/StoreUpdater, components/ReactFlowProvider, container/ReactFlow

trait FlowProps extends js.Object:
  val nodes: js.Array[Node]
  val edges: js.Array[Edge]
  val onNodesChange: OnNodesChange
  val onEdgesChange: OnEdgesChange

private final class Previous(
    val nodes: js.Array[Node], val edges: js.Array[Edge], val onNodesChange: OnNodesChange, val onEdgesChange: OnEdgesChange)

val StoreUpdater: Component[FlowProps] = props =>
  val nodes = props.nodes
  val edges = props.edges
  val onNodesChange = props.onNodesChange
  val onEdgesChange = props.onEdgesChange
  val stores = useStores()
  val previous = React.useRef(Previous(null, null, null, null))
  React.useEffect(
    () =>
      val optionsStore = stores.optionsStore
      if nodes ne previous.current.nodes then stores.setNodes(nodes)
      if edges ne previous.current.edges then stores.setEdges(edges)
      if onNodesChange ne previous.current.onNodesChange then
        optionsStore.setState(optionsStore.getState.copy(onNodesChange = onNodesChange))
      if onEdgesChange ne previous.current.onEdgesChange then
        optionsStore.setState(optionsStore.getState.copy(onEdgesChange = onEdgesChange))
      previous.current = Previous(nodes, edges, onNodesChange, onEdgesChange),
    js.Array[Any](nodes, edges, onNodesChange, onEdgesChange)
  )
  null

val GraphView = React.memo[RendererProps] { props =>
  val optionsStore = useStores().optionsStore
  val rfIdValue = useStore(optionsStore, _.rfId)
  val noPan = useStore(optionsStore, _.noPanClassName)
  val config = React.useMemo[HandleConfig](
    () => literal(rfId = rfIdValue, noPanClassName = noPan).asInstanceOf[HandleConfig],
    js.Array[Any](rfIdValue, noPan)
  )
  jsx(HandleConfigContext.Provider, literal(value = config, children = jsxs(Viewport, literal(children = js.Array(
    jsx(EdgeRenderer, literal(onlyRenderVisibleElements = props.onlyRenderVisibleElements)),
    jsx(NodeRenderer, literal(onlyRenderVisibleElements = props.onlyRenderVisibleElements))
  )))))
}

trait ReactFlowProps extends FlowProps:
  val stores: Stores
  val onlyRenderVisibleElements: Boolean

val ReactFlow: Component[ReactFlowProps] = props =>
  jsxs(StoreContext.Provider, literal(value = props.stores.asInstanceOf[js.Any], children = js.Array(
    jsx(StoreUpdater, literal(
      nodes = props.nodes, edges = props.edges, onNodesChange = props.onNodesChange, onEdgesChange = props.onEdgesChange)),
    jsx("div", literal(className = "react-flow", children =
      jsx(GraphView, literal(onlyRenderVisibleElements = props.onlyRenderVisibleElements))))
  )))

/** What the application shows to the driver, as an instance ref would. */
final class AppState(
    val nodes: js.Array[Node], val edges: js.Array[Edge], val setNodes: SetState[js.Array[Node]],
    val setEdges: SetState[js.Array[Edge]])

final class AppHandle(var current: AppState)

trait AppProps extends js.Object:
  val initialNodes: js.Array[Node]
  val initialEdges: js.Array[Edge]
  val handle: AppHandle
  val stores: Stores
  val onlyRenderVisibleElements: Boolean

/** The application: controlled nodes and edges. */
val App: Component[AppProps] = props =>
  val nodesState = React.useState(props.initialNodes)
  val edgesState = React.useState(props.initialEdges)
  val nodes = nodesState._1
  val setNodes = nodesState._2
  val edges = edgesState._1
  val setEdges = edgesState._2
  val onNodesChange =
    React.useCallback[OnNodesChange](changes => setNodes(current => changes.applyTo(current)), js.Array[Any]())
  val onEdgesChange =
    React.useCallback[OnEdgesChange](changes => setEdges(current => changes.applyTo(current)), js.Array[Any]())
  props.handle.current = AppState(nodes, edges, setNodes, setEdges)
  jsx(ReactFlow, literal(
    stores = props.stores.asInstanceOf[js.Any], nodes = nodes, edges = edges, onNodesChange = onNodesChange,
    onEdgesChange = onEdgesChange, onlyRenderVisibleElements = props.onlyRenderVisibleElements))
