// utils/store.ts of @xyflow/system: node adoption (flat graphs) and the connection lookup.

private const val SELECTED_NODE_Z = 1000.0

internal class Adoption(
    val nodesInitialized: Boolean, val hasSelectedNodes: Boolean, val updatedNodes: LinkedHashSet<String>,
)

private fun mergeOptions(base: MergedOptions, incoming: AdoptOptions) = MergedOptions(
    incoming.nodeOrigin ?: base.nodeOrigin,
    incoming.nodeExtent ?: base.nodeExtent,
    incoming.elevateNodesOnSelect ?: base.elevateNodesOnSelect,
    incoming.checkEquality ?: base.checkEquality,
    incoming.zIndexMode ?: base.zIndexMode,
)

private fun getPositionAbsolute(node: FlowNode, nodeOrigin: XYPosition, nodeExtent: CoordinateExtent): XYPosition =
    clampPosition(getNodePositionWithOrigin(node, nodeOrigin), nodeExtent, getNodeDimensions(node))

private fun parseHandles(userNode: FlowNode, internalNode: InternalNode?): NodeHandleBounds? {
    val handles = userNode.handles
        ?: return if (userNode.measured == null) null else internalNode?.internals?.handleBounds
    val source = ArrayList<HandleBounds>()
    val target = ArrayList<HandleBounds>()
    for (handle in handles) {
        val bounds = HandleBounds(
            handle.id, handle.width ?: 1.0, handle.height ?: 1.0, userNode.id, handle.x, handle.y, handle.position,
            handle.type,
        )
        when (handle.type) {
            HandleType.Source -> source.add(bounds)
            HandleType.Target -> target.add(bounds)
        }
    }
    return NodeHandleBounds(source, target)
}

private fun calculateZ(node: FlowNode, selectedNodeZ: Double, zIndexMode: ZIndexMode): Double {
    val value = node.zIndex
    val zIndex = if (value != null && value.isFinite()) value else 0.0
    if (zIndexMode === ZIndexMode.Manual) return zIndex
    return zIndex + (if (node.selected == true) selectedNodeZ else 0.0)
}

internal fun adoptUserNodes(
    nodes: List<FlowNode>, nodeLookup: NodeLookup, parentLookup: ParentLookup, options: AdoptOptions,
): Adoption {
    val merged = mergeOptions(defaultOptions, options)
    val tmpLookup = stringMap(nodeLookup)
    require(nodes.none { it.parentId != null }) { "sub-flows are not part of this port" }
    val selectedNodeZ =
        if (merged.elevateNodesOnSelect && merged.zIndexMode !== ZIndexMode.Manual) SELECTED_NODE_Z else 0.0
    var nodesInitialized = nodes.size > 0
    var hasSelectedNodes = false
    val updatedNodes = linkedStringSetOf()

    fun updateNode(node: InternalNode) {
        if (node.id !in updatedNodes) updatedNodes.add(node.id)
        nodeLookup[node.id] = node
    }

    nodeLookup.clear()
    parentLookup.clear()
    for (userNode in nodes) {
        var internalNode = tmpLookup[userNode.id]
        if (merged.checkEquality && internalNode != null && userNode === internalNode.internals.userNode) {
            nodeLookup[userNode.id] = internalNode
        } else {
            internalNode = InternalNode(
                userNode,
                Measured(userNode.measured?.width, userNode.measured?.height),
                Internals(
                    positionAbsolute = getPositionAbsolute(userNode, merged.nodeOrigin, merged.nodeExtent),
                    handleBounds = parseHandles(userNode, internalNode),
                    z = calculateZ(userNode, selectedNodeZ, merged.zIndexMode),
                    userNode = userNode,
                    isParent = false,
                ),
            )
            updateNode(internalNode)
        }
        val measured = internalNode.measured
        if ((measured == null || measured.width == null || measured.height == null) && internalNode.hidden != true) {
            nodesInitialized = false
        }
        hasSelectedNodes = hasSelectedNodes || userNode.selected ?: false
    }
    for (id in tmpLookup.keys) {
        val node = nodeLookup[id]
        if (node == null) {
            updatedNodes.add(id)
        } else if (node.internals.isParent && !parentLookup.containsKey(id)) {
            val internals = node.internals
            updateNode(
                InternalNode(
                    node, node.measured,
                    Internals(internals.positionAbsolute, internals.handleBounds, internals.z, internals.userNode, false),
                ),
            )
        }
    }
    return Adoption(nodesInitialized, hasSelectedNodes, updatedNodes)
}

/** The connection map of `key`, cloned the first time an update touches it. */
private fun connectionMap(
    key: String, lookup: ConnectionLookup, updatedKeys: HashSet<String>,
): LinkedHashMap<String, Connection> {
    val existing = lookup[key]
    if (existing != null && key in updatedKeys) return existing
    val map = stringMap(existing)
    updatedKeys.add(key)
    lookup[key] = map
    return map
}

private fun addConnectionToLookup(
    type: HandleType, connection: Connection, connectionKey: String, lookup: ConnectionLookup, nodeId: String,
    handleId: String?, updatedKeys: HashSet<String>,
) {
    connectionMap(nodeId, lookup, updatedKeys)[connectionKey] = connection
    connectionMap("$nodeId-${type.value}", lookup, updatedKeys)[connectionKey] = connection
    if (handleId != null) {
        connectionMap("$nodeId-${type.value}-$handleId", lookup, updatedKeys)[connectionKey] = connection
    }
}

private fun removeConnectionFromLookup(
    type: HandleType, connectionKey: String, lookup: ConnectionLookup, nodeId: String, handleId: String?,
    updatedKeys: HashSet<String>,
) {
    val keys = arrayListOf(nodeId, "$nodeId-${type.value}")
    if (handleId != null) keys.add("$nodeId-${type.value}-$handleId")
    for (key in keys) {
        if (!lookup.containsKey(key)) continue
        val map = connectionMap(key, lookup, updatedKeys)
        map.remove(connectionKey)
        if (map.size == 0) lookup.remove(key)
    }
}

private fun syncEdgeConnections(lookup: ConnectionLookup, edge: FlowEdge, add: Boolean, updatedKeys: HashSet<String>) {
    val source = edge.source
    val target = edge.target
    val sourceHandle = edge.sourceHandle
    val targetHandle = edge.targetHandle
    val connection = Connection(edge.id, source, target, sourceHandle, targetHandle)
    val sourceKey = "$source-$sourceHandle--$target-$targetHandle"
    val targetKey = "$target-$targetHandle--$source-$sourceHandle"
    if (add) {
        addConnectionToLookup(HandleType.Source, connection, targetKey, lookup, source, sourceHandle, updatedKeys)
        addConnectionToLookup(HandleType.Target, connection, sourceKey, lookup, target, targetHandle, updatedKeys)
    } else {
        removeConnectionFromLookup(HandleType.Source, targetKey, lookup, source, sourceHandle, updatedKeys)
        removeConnectionFromLookup(HandleType.Target, sourceKey, lookup, target, targetHandle, updatedKeys)
    }
}

/** Returns the ids of the edges that changed. */
internal fun updateConnectionLookup(
    connectionLookup: ConnectionLookup, edgeLookup: EdgeLookup, edges: List<FlowEdge>,
): LinkedHashSet<String> {
    val tmpLookup = stringMap(edgeLookup)
    val updatedEdges = linkedStringSetOf()
    val updatedKeys = stringSetOf()
    val connectionsToAdd = ArrayList<FlowEdge>()
    edgeLookup.clear()
    for (edge in edges) {
        val existing = tmpLookup[edge.id]
        if (existing === edge) {
            edgeLookup[edge.id] = edge
            continue
        }
        if (existing == null || existing.source != edge.source || existing.target != edge.target ||
            existing.sourceHandle != edge.sourceHandle || existing.targetHandle != edge.targetHandle
        ) {
            if (existing != null) syncEdgeConnections(connectionLookup, existing, false, updatedKeys)
            connectionsToAdd.add(edge)
        }
        edgeLookup[edge.id] = edge
        updatedEdges.add(edge.id)
    }
    for (edge in tmpLookup.values) {
        if (!edgeLookup.containsKey(edge.id)) {
            syncEdgeConnections(connectionLookup, edge, false, updatedKeys)
            updatedEdges.add(edge.id)
        }
    }
    for (edge in connectionsToAdd) syncEdgeConnections(connectionLookup, edge, true, updatedKeys)
    return updatedEdges
}
