// utils/store.ts of @xyflow/system: node adoption (flat graphs) and the connection lookup.
package reactflow

import scala.scalajs.js

final class AdoptOptions(
    val nodeOrigin: js.UndefOr[XYPosition] = js.undefined,
    val nodeExtent: js.UndefOr[CoordinateExtent] = js.undefined,
    val elevateNodesOnSelect: js.UndefOr[Boolean] = js.undefined,
    val checkEquality: js.UndefOr[Boolean] = js.undefined,
    val zIndexMode: js.UndefOr[ZIndexMode] = js.undefined,
)

final class MergedOptions(
    val nodeOrigin: XYPosition, val nodeExtent: CoordinateExtent, val elevateNodesOnSelect: Boolean,
    val checkEquality: Boolean, val zIndexMode: ZIndexMode)

final class Adoption(val nodesInitialized: Boolean, val hasSelectedNodes: Boolean, val updatedNodes: ValueSet[String])

val infiniteExtent = CoordinateExtent(
  XYPosition(Double.NegativeInfinity, Double.NegativeInfinity),
  XYPosition(Double.PositiveInfinity, Double.PositiveInfinity)
)
private val defaultOptions = MergedOptions(XYPosition(0, 0), infiniteExtent, true, true, ZIndexMode.Basic)

object Lookups:
  private final val SelectedNodeZ = 1000.0

  private def mergeOptions(base: MergedOptions, incoming: AdoptOptions): MergedOptions = MergedOptions(
    incoming.nodeOrigin.getOrElse(base.nodeOrigin),
    incoming.nodeExtent.getOrElse(base.nodeExtent),
    incoming.elevateNodesOnSelect.getOrElse(base.elevateNodesOnSelect),
    incoming.checkEquality.getOrElse(base.checkEquality),
    incoming.zIndexMode.getOrElse(base.zIndexMode)
  )

  private def getPositionAbsolute(node: Node, nodeOrigin: XYPosition, nodeExtent: CoordinateExtent): XYPosition =
    Geometry.clampPosition(Geometry.getNodePositionWithOrigin(node, nodeOrigin), nodeExtent, Geometry.getNodeDimensions(node))

  private def parseHandles(userNode: Node, internalNode: js.UndefOr[InternalNode]): js.UndefOr[NodeHandleBounds] =
    if userNode.handles.isEmpty then
      if userNode.measured.isEmpty || internalNode.isEmpty then js.undefined else internalNode.get.internals.handleBounds
    else
      val source = js.Array[HandleBounds]()
      val target = js.Array[HandleBounds]()
      val handles = userNode.handles.get
      var i = 0
      while i < handles.length do
        val handle = handles(i)
        val bounds = HandleBounds(handle.id, handle.width.getOrElse(1.0), handle.height.getOrElse(1.0), userNode.id, handle.x,
          handle.y, handle.position, handle.kind)
        if handle.kind eq HandleType.Source then source.push(bounds) else target.push(bounds)
        i += 1
      NodeHandleBounds(source, target)

  private def calculateZ(node: Node, selectedNodeZ: Double, zIndexMode: ZIndexMode): Double =
    val value = node.zIndex.getOrElse(0.0)
    val zIndex = if value.isNaN || value.isInfinite then 0.0 else value
    if zIndexMode eq ZIndexMode.Manual then zIndex
    else zIndex + (if node.selected.getOrElse(false) then selectedNodeZ else 0)

  /** `updateNode` of adoptUserNodes. */
  private def updateNode(node: InternalNode, nodeLookup: NodeLookup, updatedNodes: ValueSet[String]): Unit =
    if !updatedNodes.has(node.id) then updatedNodes.add(node.id)
    nodeLookup.set(node.id, node)

  def adoptUserNodes(nodes: js.Array[Node], nodeLookup: NodeLookup, parentLookup: ParentLookup,
      options: AdoptOptions): Adoption =
    val merged = mergeOptions(defaultOptions, options)
    val tmpLookup = StringMap(nodeLookup)
    if nodes.exists(_.parentId.isDefined) then throw IllegalArgumentException("sub-flows are not part of this port")
    val selectedNodeZ =
      if merged.elevateNodesOnSelect && (merged.zIndexMode ne ZIndexMode.Manual) then SelectedNodeZ else 0.0
    var nodesInitialized = nodes.length > 0
    var hasSelectedNodes = false
    val updatedNodes = ValueSet[String]()
    nodeLookup.clear()
    parentLookup.clear()
    var i = 0
    while i < nodes.length do
      val userNode = nodes(i)
      val previous = tmpLookup.get(userNode.id)
      val internalNode =
        if merged.checkEquality && previous.isDefined && (userNode eq previous.get.internals.userNode) then
          nodeLookup.set(userNode.id, previous.get)
          previous.get
        else
          val measured = userNode.measured
          val adopted = InternalNode(
            userNode,
            if measured.isDefined then Measured(measured.get.width, measured.get.height)
            else Measured(js.undefined, js.undefined),
            Internals(
              positionAbsolute = getPositionAbsolute(userNode, merged.nodeOrigin, merged.nodeExtent),
              handleBounds = parseHandles(userNode, previous),
              z = calculateZ(userNode, selectedNodeZ, merged.zIndexMode),
              userNode = userNode,
              isParent = false
            )
          )
          updateNode(adopted, nodeLookup, updatedNodes)
          adopted
      val measured = internalNode.measured
      if (measured.isEmpty || measured.get.width.isEmpty || measured.get.height.isEmpty) &&
        !internalNode.hidden.getOrElse(false)
      then nodesInitialized = false
      hasSelectedNodes ||= userNode.selected.getOrElse(false)
      i += 1
    tmpLookup.forEach { (_, id) =>
      val node = nodeLookup.get(id)
      if node.isEmpty then updatedNodes.add(id)
      else if node.get.internals.isParent && !parentLookup.has(id) then
        val internals = node.get.internals
        val measured = node.get.measured.get
        updateNode(
          InternalNode(node.get, measured,
            Internals(internals.positionAbsolute, internals.handleBounds, internals.z, internals.userNode, false)),
          nodeLookup, updatedNodes)
    }
    Adoption(nodesInitialized, hasSelectedNodes, updatedNodes)

  /** The connection map of `key`, cloned the first time an update touches it. */
  private def connectionMap(key: String, lookup: ConnectionLookup, updatedKeys: ValueSet[String]): StringMap[Connection] =
    val existing = lookup.get(key)
    if existing.isDefined && updatedKeys.has(key) then existing.get
    else
      val map = StringMap(existing)
      updatedKeys.add(key)
      lookup.set(key, map)
      map

  private def addConnectionToLookup(kind: HandleType, connection: Connection, connectionKey: String,
      lookup: ConnectionLookup, nodeId: String, handleId: js.UndefOr[String], updatedKeys: ValueSet[String]): Unit =
    connectionMap(nodeId, lookup, updatedKeys).set(connectionKey, connection)
    connectionMap(s"$nodeId-${kind.name}", lookup, updatedKeys).set(connectionKey, connection)
    if handleId.isDefined then
      connectionMap(s"$nodeId-${kind.name}-${handleId.get}", lookup, updatedKeys).set(connectionKey, connection)

  private def removeConnectionFromLookup(kind: HandleType, connectionKey: String, lookup: ConnectionLookup,
      nodeId: String, handleId: js.UndefOr[String], updatedKeys: ValueSet[String]): Unit =
    val keys = js.Array(nodeId, s"$nodeId-${kind.name}")
    if handleId.isDefined then keys.push(s"$nodeId-${kind.name}-${handleId.get}")
    var i = 0
    while i < keys.length do
      val key = keys(i)
      if lookup.has(key) then
        val map = connectionMap(key, lookup, updatedKeys)
        map.delete(connectionKey)
        if map.size == 0 then lookup.delete(key)
      i += 1

  private def syncEdgeConnections(lookup: ConnectionLookup, edge: Edge, add: Boolean, updatedKeys: ValueSet[String]): Unit =
    val source = edge.source
    val target = edge.target
    val connection = Connection(edge.id, source, target, edge.sourceHandle, edge.targetHandle)
    val sourceHandle = edge.sourceHandle.getOrElse("null")
    val targetHandle = edge.targetHandle.getOrElse("null")
    val sourceKey = s"$source-$sourceHandle--$target-$targetHandle"
    val targetKey = s"$target-$targetHandle--$source-$sourceHandle"
    if add then
      addConnectionToLookup(HandleType.Source, connection, targetKey, lookup, source, edge.sourceHandle, updatedKeys)
      addConnectionToLookup(HandleType.Target, connection, sourceKey, lookup, target, edge.targetHandle, updatedKeys)
    else
      removeConnectionFromLookup(HandleType.Source, targetKey, lookup, source, edge.sourceHandle, updatedKeys)
      removeConnectionFromLookup(HandleType.Target, sourceKey, lookup, target, edge.targetHandle, updatedKeys)

  /** Returns the ids of the edges that changed. */
  def updateConnectionLookup(connectionLookup: ConnectionLookup, edgeLookup: EdgeLookup, edges: js.Array[Edge]): ValueSet[String] =
    val tmpLookup = StringMap(edgeLookup)
    val updatedEdges = ValueSet[String]()
    val updatedKeys = ValueSet[String]()
    val connectionsToAdd = js.Array[Edge]()
    edgeLookup.clear()
    var i = 0
    while i < edges.length do
      val edge = edges(i)
      val existing = tmpLookup.get(edge.id)
      if existing.isDefined && (existing.get eq edge) then edgeLookup.set(edge.id, edge)
      else
        if existing.isEmpty || existing.get.source != edge.source || existing.get.target != edge.target ||
          existing.get.sourceHandle != edge.sourceHandle || existing.get.targetHandle != edge.targetHandle
        then
          if existing.isDefined then syncEdgeConnections(connectionLookup, existing.get, false, updatedKeys)
          connectionsToAdd.push(edge)
        edgeLookup.set(edge.id, edge)
        updatedEdges.add(edge.id)
      i += 1
    tmpLookup.forEach { (edge, _) =>
      if !edgeLookup.has(edge.id) then
        syncEdgeConnections(connectionLookup, edge, false, updatedKeys)
        updatedEdges.add(edge.id)
    }
    i = 0
    while i < connectionsToAdd.length do
      syncEdgeConnections(connectionLookup, connectionsToAdd(i), true, updatedKeys)
      i += 1
    updatedEdges
