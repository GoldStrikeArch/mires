// store/index.ts and store/pubsub.ts of @xyflow/react, and zustand's vanilla store.
package reactflow

import scala.scalajs.js

/** The state is replaced on every `setState`; listeners run in the order in which they were added. */
final class Store[S](private var state: S):
  private val listeners = ValueSet[Listener]()

  def getState: S = state

  def setState(next: S): Unit =
    state = next
    listeners.forEach(_())

  /** One function per store, so that React subscribes once. */
  val subscribe: Subscribe = listener =>
    listeners.add(listener)
    () => listeners.delete(listener)

/** Listeners per element id. */
final class PubSub:
  private val listeners = StringMap[ValueSet[Listener]]()

  def subscribe(id: String, listener: Listener): Unsubscribe =
    val existing = listeners.get(id)
    val set = if existing.isDefined then existing.get else ValueSet[Listener]()
    if existing.isEmpty then listeners.set(id, set)
    set.add(listener)
    () =>
      set.delete(listener)
      if set.size == 0 then listeners.delete(id)

  def publish(ids: ValueSet[String]): Unit = ids.forEach { id =>
    val set = listeners.get(id)
    if set.isDefined then set.get.forEach(_())
  }

final class ViewportState(val transform: Transform, val width: Double, val height: Double):
  def copy(transform: Transform): ViewportState = ViewportState(transform, width, height)

final class NodesState(
    val nodes: js.Array[Node], val nodeLookup: NodeLookup, val parentLookup: ParentLookup, val nodesInitialized: Boolean):
  def copy(nodes: js.Array[Node], nodesInitialized: Boolean): NodesState =
    NodesState(nodes, nodeLookup, parentLookup, nodesInitialized)

final class EdgesState(val edges: js.Array[Edge], val edgeLookup: EdgeLookup, val connectionLookup: ConnectionLookup):
  def copy(edges: js.Array[Edge]): EdgesState = EdgesState(edges, edgeLookup, connectionLookup)

/** One end of a connection that is being dragged. */
final class ConnectionHandle(val nodeId: String, val kind: HandleType)
final class ConnectionState(
    val fromHandle: js.UndefOr[ConnectionHandle], val toHandle: js.UndefOr[ConnectionHandle], val inProgress: Boolean)

type OnNodesChange = js.Function1[NodeChangeset, Unit]
type OnEdgesChange = js.Function1[EdgeChangeset, Unit]

final case class OptionsState(
    rfId: String,
    noPanClassName: String,
    nodesDraggable: Boolean,
    nodesConnectable: Boolean,
    elementsSelectable: Boolean,
    nodesFocusable: Boolean,
    edgesFocusable: Boolean,
    connectionMode: ConnectionMode,
    onNodesChange: js.UndefOr[OnNodesChange],
    onEdgesChange: js.UndefOr[OnEdgesChange],
)

final class DragItem(val position: XYPosition)

/** The five stores, the subscriptions per id and the actions. */
final class Stores(transform: Transform, width: Double, height: Double):
  val viewportStore = Store(ViewportState(transform, width, height))
  val nodesStore = Store(NodesState(js.Array(), StringMap(), StringMap(), false))
  val edgesStore = Store(EdgesState(js.Array(), StringMap(), StringMap()))
  val connectionStore = Store(ConnectionState(js.undefined, js.undefined, false))
  val optionsStore = Store(OptionsState(
    rfId = "1", noPanClassName = "nopan", nodesDraggable = true, nodesConnectable = true, elementsSelectable = true,
    nodesFocusable = true, edgesFocusable = true, connectionMode = ConnectionMode.Strict, onNodesChange = js.undefined,
    onEdgesChange = js.undefined
  ))
  val nodeListeners = PubSub()
  val edgeListeners = PubSub()
  val handleListeners = PubSub()

  private def emitNodeChanges(changes: js.Array[? <: Change[Node]]): Unit =
    if changes.length > 0 then
      val onNodesChange = optionsStore.getState.onNodesChange
      if onNodesChange.isDefined then onNodesChange.get(NodeChangeset(changes))

  private def emitEdgeChanges(changes: js.Array[? <: Change[Edge]]): Unit =
    if changes.length > 0 then
      val onEdgesChange = optionsStore.getState.onEdgesChange
      if onEdgesChange.isDefined then onEdgesChange.get(EdgeChangeset(changes))

  def setNodes(nodes: js.Array[Node]): Unit =
    val state = nodesStore.getState
    val adoption = Lookups.adoptUserNodes(nodes, state.nodeLookup, state.parentLookup, AdoptOptions(
      nodeOrigin = XYPosition(0, 0), nodeExtent = infiniteExtent, elevateNodesOnSelect = true, checkEquality = true,
      zIndexMode = ZIndexMode.Basic
    ))
    nodesStore.setState(nodesStore.getState.copy(nodes = nodes, nodesInitialized = adoption.nodesInitialized))
    nodeListeners.publish(adoption.updatedNodes)

  def setEdges(edges: js.Array[Edge]): Unit =
    val state = edgesStore.getState
    val updatedEdges = Lookups.updateConnectionLookup(state.connectionLookup, state.edgeLookup, edges)
    edgesStore.setState(edgesStore.getState.copy(edges = edges))
    edgeListeners.publish(updatedEdges)

  def updateNodePositions(dragItems: StringMap[DragItem], dragging: Boolean): Unit =
    val changes = js.Array[PositionChange]()
    dragItems.forEach((item, id) => changes.push(PositionChange(id, item.position, dragging)))
    emitNodeChanges(changes)

  def addSelectedNodes(ids: js.Array[String]): Unit =
    emitNodeChanges(getSelectionChanges(nodesStore.getState.nodeLookup, ValueSet(ids)))
    emitEdgeChanges(getSelectionChanges(edgesStore.getState.edgeLookup, ValueSet()))

  def addSelectedEdges(ids: js.Array[String]): Unit =
    emitEdgeChanges(getSelectionChanges(edgesStore.getState.edgeLookup, ValueSet(ids)))
    emitNodeChanges(getSelectionChanges(nodesStore.getState.nodeLookup, ValueSet()))
