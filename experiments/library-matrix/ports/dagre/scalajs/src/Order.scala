// Orders the nodes of each rank to reduce edge crossings: sweeps over the layers by barycenter.
package dagre

import scala.scalajs.js

final class LayerEdge(val weight: Double)

final class SouthEntry(val pos: Int, val weight: Double)

/** A node and the weighted mean position of its neighbours; the mean is absent without neighbours. */
final class Barycenter(val v: String, var barycenter: js.UndefOr[Double], var weight: Double)

final class ConflictEntry(
    var vs: js.Array[String],
    var i: Int,
    var barycenter: js.UndefOr[Double],
    var weight: Double
):
  var indegree = 0
  val in = js.Array[ConflictEntry]()
  val out = js.Array[ConflictEntry]()
  var merged = false

/** Nodes that move as one, with their common barycenter. */
final class SortEntry(var vs: js.Array[String], val i: Int, val barycenter: js.UndefOr[Double], val weight: Double)

final class Sorted(val vs: js.Array[String], val barycenter: js.UndefOr[Double], val weight: Double)

/** Keeps the node left to the left of the node right. */
final class Constraint(val left: String, val right: String)

object Order:
  /** One rank with its neighbours in the adjacent rank, below a root whose name is the label. The
    * node labels are those of the layout graph; the root has none.
    */
  private type LayerGraph = Graph[String, NodeLabel, LayerEdge]

  /** Constraints between clusters; it stays empty in a flat graph. */
  private type ConstraintGraph = Graph[Unit, Unit, Unit]

  private type Layering = js.Array[js.Array[String]]

  def run(g: LayoutGraph, ids: Ids, constraints: js.Array[Constraint], oldNodes: NodeMap): Unit =
    val max = Util.maxRank(g)
    val downRanks = js.Array[Int]()
    for rank <- 1 to max do downRanks.push(rank)
    val downLayerGraphs = buildLayerGraphs(g, ids, downRanks, true)
    val upRanks = js.Array[Int]()
    for rank <- max to 0 by -1 do upRanks.push(rank)
    val upLayerGraphs = buildLayerGraphs(g, ids, upRanks, false)

    var layering = initOrder(g, oldNodes)
    assignOrder(g, layering)

    var bestCC = Double.PositiveInfinity
    var best = layering
    var i = 0
    var lastBest = 0
    while lastBest < 4 do
      sweepLayerGraphs(if i % 2 != 0 then downLayerGraphs else upLayerGraphs, i % 4 >= 2, constraints, oldNodes)
      layering = Util.buildLayerMatrix(g)
      val cc = crossCount(g, layering)
      if cc < bestCC then
        lastBest = 0
        best = layering.jsSlice()
        bestCC = cc
      else if cc == bestCC then best = layering.map(layer => layer.jsSlice())
      i += 1
      lastBest += 1
    assignOrder(g, best)

  private def assignOrder(g: LayoutGraph, layering: Layering): Unit =
    for layer <- layering do assignPositions(g, layer)

  private def assignPositions[G, E](g: Graph[G, NodeLabel, E], vs: js.Array[String]): Unit =
    var i = 0
    while i < vs.length do
      g.node(vs(i)).order = i
      i += 1

  // --- layer graphs

  private def buildLayerGraphs(
      g: LayoutGraph,
      ids: Ids,
      ranks: js.Array[Int],
      inEdges: Boolean
  ): js.Array[LayerGraph] =
    val nodesByRank = new js.Map[Int, js.Array[String]]()
    for v <- g.nodes() do
      val node = g.node(v)
      val rank = node.rank
      if rank.isDefined then nodesByRank.getOrElseUpdate(rank.get, js.Array()).push(v)
      if node.minRank.isDefined then Util.clustersUnsupported()
    ranks.map(rank => buildLayerGraph(g, ids, rank, inEdges, nodesByRank.getOrElse(rank, js.Array())))

  private def buildLayerGraph(
      g: LayoutGraph,
      ids: Ids,
      rank: Int,
      inEdges: Boolean,
      nodesWithRank: js.Array[String]
  ): LayerGraph =
    val root = createRootNode(g, ids)
    val result = new LayerGraph(root, compound = true, defaultNodeLabel = v => g.nodeOption(v))
    for v <- nodesWithRank do
      val node = g.node(v)
      val parent = g.parent(v)
      if node.rank.isDefined && node.rank.get == rank then
        result.ensureNode(v)
        result.setParent(v, if parent != null then parent else root)
        // This assumes we have only short edges!
        for e <- if inEdges then g.inEdges(v) else g.outEdges(v) do
          val u = if e.v == v then e.w else e.v
          val edge = result.edge(u, v)
          val weight = if edge.isDefined then edge.get.weight else 0.0
          result.setEdge(u, v, LayerEdge(g.edge(e).weight + weight))
        if node.minRank.isDefined then Util.clustersUnsupported()
    result

  private def createRootNode(g: LayoutGraph, ids: Ids): String =
    var v = ids.unique("_root")
    while g.hasNode(v) do v = ids.unique("_root")
    v

  // --- initial order

  /** Assigns an initial order by a depth-first walk from the nodes with the smallest rank. */
  private def initOrder(g: LayoutGraph, oldNodes: NodeMap): Layering =
    val visited = StringSet()
    val simpleNodes = g.nodes().filter(v => g.children(v).length == 0)
    val max = Util.maxOf(simpleNodes.map(v => g.node(v).rank.get))
    val layers = js.Array[js.Array[String]]()
    for _ <- 0 to max do layers.push(js.Array())

    def dfs(v: String): Unit =
      if !visited.has(v) then
        visited.add(v)
        layers(g.node(v).rank.get).push(v)
        val successors = g.successors(v).jsSlice()
        successors.sort((a, b) => Util.compareByOldOrder(oldNodes, g.node(a), g.node(b)))
        for w <- successors do dfs(w)

    simpleNodes.sort((a, b) => g.node(a).rank.get - g.node(b).rank.get)
    for v <- simpleNodes do dfs(v)
    layers

  // --- crossings

  /** The weighted number of edge crossings between adjacent layers. */
  private def crossCount(g: LayoutGraph, layering: Layering): Double =
    var cc = 0.0
    var i = 1
    while i < layering.length do
      cc += twoLayerCrossCount(g, layering(i - 1), layering(i))
      i += 1
    cc

  private def twoLayerCrossCount(g: LayoutGraph, northLayer: js.Array[String], southLayer: js.Array[String]): Double =
    // Sort all of the edges between the north and south layers by their position in the north layer
    // and then the south. Map these edges to the position of their head in the south layer.
    val southPos = StringMap[Int]()
    var i = 0
    while i < southLayer.length do
      southPos.set(southLayer(i), i)
      i += 1
    val southEntries = js.Array[SouthEntry]()
    for v <- northLayer do
      val entries = g.outEdges(v).map(e => SouthEntry(southPos.get(e.w).get, g.edge(e).weight))
      entries.sort((a, b) => a.pos - b.pos)
      for entry <- entries do southEntries.push(entry)

    // Build the accumulator tree
    var firstIndex = 1
    while firstIndex < southLayer.length do firstIndex <<= 1
    val treeSize = 2 * firstIndex - 1
    firstIndex -= 1
    val tree = new Array[Double](treeSize)

    // Calculate the weighted crossings
    var cc = 0.0
    for entry <- southEntries do
      var index = entry.pos + firstIndex
      tree(index) += entry.weight
      var weightSum = 0.0
      while index > 0 do
        if (index & 1) != 0 then weightSum += tree(index + 1)
        index = (index - 1) >> 1
        tree(index) += entry.weight
      cc += entry.weight * weightSum
    cc

  // --- sweeps

  private def sweepLayerGraphs(
      layerGraphs: js.Array[LayerGraph],
      biasRight: Boolean,
      constraints: js.Array[Constraint],
      oldNodes: NodeMap
  ): Unit =
    val cg = new ConstraintGraph(())
    for lg <- layerGraphs do
      for constraint <- constraints do cg.setEdge(constraint.left, constraint.right, ())
      val sorted = sortSubgraph(lg, lg.label, cg, oldNodes, biasRight)
      assignPositions(lg, sorted.vs)
      addSubgraphConstraints(lg, cg, sorted.vs)

  private def addSubgraphConstraints(g: LayerGraph, cg: ConstraintGraph, vs: js.Array[String]): Unit =
    val prev = StringMap[String]()
    var rootPrev: String = null
    for v <- vs do
      var child = g.parent(v)
      while child != null do
        val parent = g.parent(child)
        var prevChild: String = null
        if parent != null then
          prevChild = prev.get(parent).getOrElse(null)
          prev.set(parent, child)
        else
          prevChild = rootPrev
          rootPrev = child
        if prevChild != null && prevChild != child then
          cg.setEdge(prevChild, child, ())
          child = null
        else child = parent

  private def barycenter(g: LayerGraph, movable: js.Array[String]): js.Array[Barycenter] =
    movable.map { v =>
      val inV = g.inEdges(v)
      if inV.length == 0 then Barycenter(v, js.undefined, 0)
      else
        var sum = 0.0
        var weight = 0.0
        for e <- inV do
          val edgeWeight = g.edge(e).weight
          sum += edgeWeight * g.node(e.v).order
          weight += edgeWeight
        Barycenter(v, sum / weight, weight)
    }

  private def sortSubgraph(
      g: LayerGraph,
      v: String,
      cg: ConstraintGraph,
      oldNodes: NodeMap,
      biasRight: Boolean
  ): Sorted =
    val movable = g.children(v)
    val node = g.nodeOption(v)
    if node.isDefined && node.get.minRank.isDefined then Util.clustersUnsupported()
    val subgraphs = StringMap[Sorted]()
    val barycenters = barycenter(g, movable)
    for entry <- barycenters do
      if g.children(entry.v).length > 0 then
        val result = sortSubgraph(g, entry.v, cg, oldNodes, biasRight)
        subgraphs.set(entry.v, result)
        mergeBarycenters(entry, result)
    val entries = resolveConflicts(barycenters, cg)
    expandSubgraphs(entries, subgraphs)

    // Dummy nodes of parallel edges with the same barycenter stay next to each other.
    val reversedPairs = StringMap[SortEntry]()
    var i = 0
    while i < entries.length do
      var j = i + 1
      while j < entries.length do
        if sameBarycenter(entries(i), entries(j)) then
          val nameI = entries(i).vs(0)
          val nameJ = entries(j).vs(0)
          val nodeI = g.node(nameI)
          val nodeJ = g.node(nameJ)
          if nodeI.dummy == Dummy.Edge && nodeJ.dummy == Dummy.Edge &&
            nodeI.edgeObj.v == nodeJ.edgeObj.v && nodeI.edgeObj.w == nodeJ.edgeObj.w
          then
            if nodeI.edgeLabel.reversed then
              reversedPairs.set(nameJ, entries(i))
              entries.splice(i, 1)
              i -= 1
              j = entries.length
            else if !reversedPairs.has(nameI) then
              reversedPairs.set(nameI, entries(j))
              entries.splice(j, 1)
              j -= 1
        j += 1
      i += 1
    sort(entries, reversedPairs, oldNodes, g, biasRight)

  private def mergeBarycenters(target: Barycenter, other: Sorted): Unit =
    if other.barycenter.isDefined then
      if target.barycenter.isDefined then
        target.barycenter = (target.barycenter.get * target.weight + other.barycenter.get * other.weight) /
          (target.weight + other.weight)
        target.weight += other.weight
      else
        target.barycenter = other.barycenter
        target.weight = other.weight

  /** Replaces each cluster in the entries by its sorted nodes. */
  private def expandSubgraphs(entries: js.Array[SortEntry], subgraphs: StringMap[Sorted]): Unit =
    for entry <- entries do
      val vs = js.Array[String]()
      for v <- entry.vs do
        val subgraph = subgraphs.get(v)
        if subgraph.isDefined then for w <- subgraph.get.vs do vs.push(w)
        else vs.push(v)
      entry.vs = vs

  private def sameBarycenter(a: SortEntry, b: SortEntry): Boolean =
    a.barycenter.isDefined && b.barycenter.isDefined && a.barycenter.get != 0 && a.barycenter.get == b.barycenter.get

  /** Merges entries whose barycenters contradict the constraints. */
  private def resolveConflicts(entries: js.Array[Barycenter], cg: ConstraintGraph): js.Array[SortEntry] =
    val mappedEntries = StringMap[ConflictEntry]()
    var i = 0
    while i < entries.length do
      val entry = entries(i)
      mappedEntries.set(entry.v, ConflictEntry(js.Array(entry.v), i, entry.barycenter, entry.weight))
      i += 1
    for e <- cg.edges() do
      val entryV = mappedEntries.get(e.v)
      val entryW = mappedEntries.get(e.w)
      if entryV.isDefined && entryW.isDefined then
        entryW.get.indegree += 1
        entryV.get.out.push(entryW.get)
    val sourceSet = Collections.values(mappedEntries).filter(entry => entry.indegree == 0)
    doResolveConflicts(sourceSet)

  private def doResolveConflicts(sourceSet: js.Array[ConflictEntry]): js.Array[SortEntry] =
    val entries = js.Array[ConflictEntry]()
    while sourceSet.length > 0 do
      val entry = sourceSet.pop()
      entries.push(entry)
      for u <- entry.in.reverseInPlace() do
        if !u.merged &&
          (u.barycenter.isEmpty || entry.barycenter.isEmpty || u.barycenter.get >= entry.barycenter.get)
        then mergeEntries(entry, u)
      for w <- entry.out do
        w.in.push(entry)
        w.indegree -= 1
        if w.indegree == 0 then sourceSet.push(w)
    entries.filter(entry => !entry.merged).map(entry => SortEntry(entry.vs, entry.i, entry.barycenter, entry.weight))

  private def mergeEntries(target: ConflictEntry, source: ConflictEntry): Unit =
    var sum = 0.0
    var weight = 0.0
    if target.weight != 0 then
      sum += target.barycenter.get * target.weight
      weight += target.weight
    if source.weight != 0 then
      sum += source.barycenter.get * source.weight
      weight += source.weight
    target.vs = source.vs.concat(target.vs)
    target.barycenter = sum / weight
    target.weight = weight
    target.i = math.min(source.i, target.i)
    source.merged = true

  private def sort(
      entries: js.Array[SortEntry],
      reversedPairs: StringMap[SortEntry],
      oldNodes: NodeMap,
      g: LayerGraph,
      biasRight: Boolean
  ): Sorted =
    val sortable = js.Array[SortEntry]()
    val unsortable = js.Array[SortEntry]()
    for entry <- entries do if entry.barycenter.isDefined then sortable.push(entry) else unsortable.push(entry)
    unsortable.sort((a, b) => b.i - a.i)
    sortable.sort((a, b) => compareEntries(a, b, g, oldNodes, biasRight))
    reversedPairs.forEach { (value, key) =>
      var index = 0
      while index < sortable.length && sortable(index).vs(0) != key do index += 1
      // An unknown key puts the entry first.
      sortable.splice(if index < sortable.length then index + 1 else 0, 0, value)
    }

    val vs = js.Array[js.Array[String]]()
    var sum = 0.0
    var weight = 0.0
    var vsIndex = consumeUnsortable(vs, unsortable, 0)
    for entry <- sortable do
      vsIndex += entry.vs.length
      vs.push(entry.vs)
      sum += entry.barycenter.get * entry.weight
      weight += entry.weight
      vsIndex = consumeUnsortable(vs, unsortable, vsIndex)
    val flat = js.Array[String]()
    for part <- vs do for v <- part do flat.push(v)
    if weight != 0 then Sorted(flat, sum / weight, weight) else Sorted(flat, js.undefined, 0)

  private def compareEntries(
      a: SortEntry,
      b: SortEntry,
      g: LayerGraph,
      oldNodes: NodeMap,
      biasRight: Boolean
  ): Int =
    val barycenterA = a.barycenter.get
    val barycenterB = b.barycenter.get
    if barycenterA < barycenterB then -1
    else if barycenterA > barycenterB then 1
    else
      val byOldOrder = Util.compareByOldOrder(oldNodes, g.node(a.vs(0)), g.node(b.vs(0)))
      if byOldOrder != 0 then byOldOrder
      else if !biasRight then a.i - b.i
      else b.i - a.i

  private def consumeUnsortable(
      vs: js.Array[js.Array[String]],
      unsortable: js.Array[SortEntry],
      start: Int
  ): Int =
    var index = start
    while unsortable.length > 0 && unsortable(unsortable.length - 1).i <= index do
      vs.push(unsortable.pop().vs)
      index += 1
    index
