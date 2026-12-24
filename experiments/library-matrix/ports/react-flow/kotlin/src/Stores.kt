// store/index.ts and store/pubsub.ts of @xyflow/react, and zustand's vanilla store.

/**
 * The listeners of a store, in the order in which they were added. As with a JavaScript Set, a walk visits a listener
 * that is added meanwhile and skips one that is removed. Hence the links: Kotlin's sets do not allow a change during
 * iteration.
 */
internal class Listeners {
    private class Entry(val listener: () -> Unit, var previous: Entry?) {
        var next: Entry? = null
        var removed = false
    }

    private val head = Entry({}, null)
    private var last = head
    var size = 0
        private set

    fun add(listener: () -> Unit): () -> Unit {
        val entry = Entry(listener, last)
        last.next = entry
        last = entry
        size++
        return { remove(entry) }
    }

    private fun remove(entry: Entry) {
        if (entry.removed) return
        entry.removed = true
        val previous = entry.previous!!
        val next = entry.next
        previous.next = next
        if (next != null) next.previous = previous else last = previous
        size--
    }

    fun notifyAll() {
        var entry = head.next
        while (entry != null) {
            entry.listener()
            // A removed entry leads back to the last one before it that is still there.
            var place: Entry = entry
            while (place.removed) place = place.previous!!
            entry = place.next
        }
    }
}

/** The state is replaced on every `setState`. */
internal class Store<S>(state: S) {
    var state = state
        private set
    private val listeners = Listeners()

    fun setState(next: S) {
        state = next
        listeners.notifyAll()
    }

    /** One function per store, so that React subscribes once. */
    val subscribe: (listener: () -> Unit) -> (() -> Unit) = { listener -> listeners.add(listener) }
}

/** Listeners per element id. */
internal class PubSub {
    private val listeners = stringMap<Listeners>()

    fun subscribe(id: String, listener: () -> Unit): () -> Unit {
        val set = listeners.getOrPut(id) { Listeners() }
        val remove = set.add(listener)
        return {
            remove()
            if (set.size == 0) listeners.remove(id)
        }
    }

    fun publish(ids: Set<String>) {
        for (id in ids) listeners[id]?.notifyAll()
    }
}

internal class ViewportState(val transform: Transform, val width: Double, val height: Double) {
    fun copy(transform: Transform) = ViewportState(transform, width, height)
}

internal class NodesState(
    val nodes: List<FlowNode>, val nodeLookup: NodeLookup, val parentLookup: ParentLookup, val nodesInitialized: Boolean,
) {
    fun copy(nodes: List<FlowNode>, nodesInitialized: Boolean) =
        NodesState(nodes, nodeLookup, parentLookup, nodesInitialized)
}

internal class EdgesState(val edges: List<FlowEdge>, val edgeLookup: EdgeLookup, val connectionLookup: ConnectionLookup) {
    fun copy(edges: List<FlowEdge>) = EdgesState(edges, edgeLookup, connectionLookup)
}

/** One end of a connection that is being dragged. */
internal class ConnectionHandle(val nodeId: String, val type: HandleType)
internal class ConnectionState(
    val fromHandle: ConnectionHandle?, val toHandle: ConnectionHandle?, val inProgress: Boolean,
)

internal typealias OnNodesChange = (NodeChangeset) -> Unit
internal typealias OnEdgesChange = (EdgeChangeset) -> Unit

internal data class OptionsState(
    val rfId: String = "1",
    val noPanClassName: String = "nopan",
    val nodesDraggable: Boolean = true,
    val nodesConnectable: Boolean = true,
    val elementsSelectable: Boolean = true,
    val nodesFocusable: Boolean = true,
    val edgesFocusable: Boolean = true,
    val connectionMode: ConnectionMode = ConnectionMode.Strict,
    val onNodesChange: OnNodesChange? = null,
    val onEdgesChange: OnEdgesChange? = null,
)

internal class DragItem(val position: XYPosition)

/** The five stores, the subscriptions per id and the actions. */
internal class Stores(transform: Transform, width: Double, height: Double) {
    val viewportStore = Store(ViewportState(transform, width, height))
    val nodesStore = Store(NodesState(emptyList(), stringMap(), stringMap(), false))
    val edgesStore = Store(EdgesState(emptyList(), stringMap(), stringMap()))
    val connectionStore = Store(ConnectionState(null, null, false))
    val optionsStore = Store(OptionsState())
    val nodeListeners = PubSub()
    val edgeListeners = PubSub()
    val handleListeners = PubSub()

    private fun emitNodeChanges(changes: List<Change<FlowNode>>) {
        if (changes.isNotEmpty()) optionsStore.state.onNodesChange?.invoke(NodeChangeset(changes))
    }

    private fun emitEdgeChanges(changes: List<Change<FlowEdge>>) {
        if (changes.isNotEmpty()) optionsStore.state.onEdgesChange?.invoke(EdgeChangeset(changes))
    }

    fun setNodes(nodes: List<FlowNode>) {
        val state = nodesStore.state
        val adoption = adoptUserNodes(
            nodes, state.nodeLookup, state.parentLookup,
            AdoptOptions(
                nodeOrigin = XYPosition(0.0, 0.0), nodeExtent = infiniteExtent, elevateNodesOnSelect = true,
                checkEquality = true, zIndexMode = ZIndexMode.Basic,
            ),
        )
        nodesStore.setState(nodesStore.state.copy(nodes, adoption.nodesInitialized))
        nodeListeners.publish(adoption.updatedNodes)
    }

    fun setEdges(edges: List<FlowEdge>) {
        val state = edgesStore.state
        val updatedEdges = updateConnectionLookup(state.connectionLookup, state.edgeLookup, edges)
        edgesStore.setState(edgesStore.state.copy(edges))
        edgeListeners.publish(updatedEdges)
    }

    fun updateNodePositions(dragItems: Map<String, DragItem>, dragging: Boolean) {
        val changes = ArrayList<PositionChange>()
        for ((id, item) in dragItems) changes.add(PositionChange(id, item.position, dragging))
        emitNodeChanges(changes)
    }

    fun addSelectedNodes(ids: List<String>) {
        emitNodeChanges(getSelectionChanges(nodesStore.state.nodeLookup, stringSet(ids)))
        emitEdgeChanges(getSelectionChanges(edgesStore.state.edgeLookup, stringSetOf()))
    }

    fun addSelectedEdges(ids: List<String>) {
        emitEdgeChanges(getSelectionChanges(edgesStore.state.edgeLookup, stringSet(ids)))
        emitNodeChanges(getSelectionChanges(nodesStore.state.nodeLookup, stringSetOf()))
    }

    private fun stringSet(ids: List<String>): Set<String> = stringSetOf().also { it.addAll(ids) }
}
