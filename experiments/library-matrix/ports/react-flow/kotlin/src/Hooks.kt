// The hooks of @xyflow/react. The subscribe closures of useInternalNode and useEdge and the selectors given to useStore
// are new on every render, as in the original.

internal fun useStores(): Stores = useContext(StoreContext)!!

/**
 * In the original the selector is a new function on every render, so its `useCallback` never keeps the snapshot function
 * and React stores a new one after each render. Kotlin compiles a lambda that captures nothing to one shared function.
 * So the selector is inlined into the snapshot function, which captures the store and is new each time.
 */
internal inline fun <S, T> useStore(store: Store<S>, crossinline selector: (S) -> T): T {
    val select = { selector(store.state) }
    val getSnapshot = useCallback(select, arrayOf<Any>(store, select))
    return useSyncExternalStore(store.subscribe, getSnapshot, getSnapshot)
}

private fun sameIds(a: List<String>?, b: List<String>): Boolean {
    if (a == null || a.size != b.size) return false
    for (i in a.indices) if (a[i] != b[i]) return false
    return true
}

private fun <S> useShallowIds(selector: (S) -> List<String>): (S) -> List<String> {
    val previous = useRef<List<String>?>(null)
    return { state ->
        val next = selector(state)
        val current = previous.current
        if (current != null && sameIds(current, next)) current else next.also { previous.current = it }
    }
}

internal fun useInternalNode(id: String): InternalNode? {
    val stores = useStores()
    val getSnapshot = { stores.nodesStore.state.nodeLookup[id] }
    return useSyncExternalStore({ listener -> stores.nodeListeners.subscribe(id, listener) }, getSnapshot, getSnapshot)
}

internal fun useEdge(id: String): FlowEdge? {
    val stores = useStores()
    val getSnapshot = { stores.edgesStore.state.edgeLookup[id] }
    return useSyncExternalStore({ listener -> stores.edgeListeners.subscribe(id, listener) }, getSnapshot, getSnapshot)
}

internal fun useVisibleNodeIds(onlyVisible: Boolean): List<String> {
    val stores = useStores()
    val viewport = useStore(stores.viewportStore) { if (onlyVisible) it else null }
    return useStore(
        stores.nodesStore,
        useShallowIds { s ->
            if (onlyVisible) {
                val rect = Rect(0.0, 0.0, viewport!!.width, viewport.height)
                getNodesInside(s.nodeLookup, rect, viewport.transform, true).map { it.id }
            } else {
                s.nodeLookup.keys.toList()
            }
        },
    )
}

internal fun useVisibleEdgeIds(onlyVisible: Boolean): List<String> {
    val stores = useStores()
    val viewport = useStore(stores.viewportStore) { if (onlyVisible) it else null }
    val nodes = useStore(stores.nodesStore) { if (onlyVisible) it else null }
    return useStore(
        stores.edgesStore,
        useShallowIds { s ->
            if (!onlyVisible) {
                s.edges.map { it.id }
            } else {
                val nodeLookup = nodes!!.nodeLookup
                val ids = ArrayList<String>()
                for (edge in s.edges) {
                    val sourceNode = nodeLookup[edge.source]
                    val targetNode = nodeLookup[edge.target]
                    if (sourceNode != null && targetNode != null &&
                        isEdgeVisible(sourceNode, targetNode, viewport!!.width, viewport.height, viewport.transform)
                    ) {
                        ids.add(edge.id)
                    }
                }
                ids
            }
        },
    )
}
