// The pipeline of dagre's layout() for flat graphs.
package dagre

import scala.scalajs.js

/** The core path is null without one. */
final class LayoutOptions(val corePath: js.Array[String] = null, val constraints: js.Array[Constraint] = js.Array())

object Layout:
  /** Lays out g: sets the coordinates of its nodes and edges and its size. Returns what a later
    * dynamic layout would start from.
    */
  def layout(g: LayoutGraph, ids: Ids, options: LayoutOptions): PreviousLayout =
    checkFlat(g)
    // The children of the clusters that are laid out on their own; their edges are set aside.
    val isolated = StringSet()
    for e <- g.edges() do if isolated.has(e.v) || isolated.has(e.w) then Util.clustersUnsupported()
    val layoutGraph = buildLayoutGraph(g)
    val result = runLayout(layoutGraph, ids, options)
    updateInputGraph(g, layoutGraph)
    result

  private def checkFlat(g: LayoutGraph): Unit =
    for v <- g.nodes() do if g.children(v).length > 0 then Util.clustersUnsupported()

  private def runLayout(g: LayoutGraph, ids: Ids, options: LayoutOptions): PreviousLayout =
    makeSpaceForEdgeLabels(g)
    removeSelfEdges(g)
    Acyclic.run(g, ids)
    NestingGraph.run(g, ids)
    Rank.networkSimplex(Util.asNonCompoundGraph(g))
    injectEdgeLabelProxies(g, ids)
    Util.removeEmptyRanks(g)
    NestingGraph.cleanup(g)
    Util.normalizeRanks(g)
    assignRankMinMax(g)
    removeEdgeLabelProxies(g)
    Normalize.run(g, ids)
    ParentDummyChains.run(g)
    addBorderSegments(g)
    Order.run(g, ids, options.constraints, null)
    insertSelfEdges(g, ids)
    adjustCoordinateSystem(g)
    Position.run(g, options.corePath)
    positionSelfEdges(g)
    val rawNodes = Snapshot.copyNodes(g)
    removeBorderNodes(g)
    Normalize.undo(g)
    fixupEdgeLabelCoords(g)
    undoCoordinateSystem(g)
    translateGraph(g)
    assignNodeIntersects(g)
    reversePointsForReversedEdges(g)
    Acyclic.undo(g)
    PreviousLayout(g, rawNodes)

  /** A copy of the input graph with only the attributes that the layout uses. */
  private def buildLayoutGraph(input: LayoutGraph): LayoutGraph =
    val label = input.label
    val g = new LayoutGraph(
      GraphLabel(
        label.rankdir,
        label.nodesep,
        label.edgesep,
        label.ranksep,
        label.marginx,
        label.marginy,
        label.rankalign,
        label.align
      ),
      multigraph = true,
      compound = true
    )
    for v <- input.nodes() do
      val node = input.node(v)
      g.setNode(v, NodeLabel(node.width, node.height, node.rank))
      val parent = input.parent(v)
      if parent != null then g.setParent(v, parent)
    for e <- input.edges() do
      val edge = input.edge(e)
      val copy = EdgeLabel(edge.minlen, edge.weight, edge.width, edge.height, edge.labeloffset, edge.labelpos)
      g.setEdge(e.v, e.w, copy, e.name)
    g

  /** Copies the final layout information from the layout graph back to the input graph. */
  private def updateInputGraph(input: LayoutGraph, g: LayoutGraph): Unit =
    for v <- input.nodes() do
      val inputLabel = input.node(v)
      val layoutLabel = g.node(v)
      inputLabel.x = layoutLabel.x
      inputLabel.y = layoutLabel.y
      inputLabel.order = layoutLabel.order
      inputLabel.rank = layoutLabel.rank
      if g.children(v).length > 0 then Util.clustersUnsupported()
    for e <- input.edges() do
      val inputLabel = input.edge(e)
      val layoutLabel = g.edge(e)
      inputLabel.points = layoutLabel.points
      if layoutLabel.x.isDefined then
        inputLabel.x = layoutLabel.x
        inputLabel.y = layoutLabel.y
    input.label.width = g.label.width
    input.label.height = g.label.height

  // --- before ranking

  /** Halves the rank separation and doubles minlen, which leaves a rank for each edge label, and adds
    * the label's offset to its size.
    */
  private def makeSpaceForEdgeLabels(g: LayoutGraph): Unit =
    val graph = g.label
    graph.ranksep /= 2
    for e <- g.edges() do
      val edge = g.edge(e)
      edge.minlen *= 2
      if edge.labelpos != LabelPos.C then
        if graph.rankdir == RankDir.TB || graph.rankdir == RankDir.BT then edge.width += edge.labeloffset
        else edge.height += edge.labeloffset

  private def removeSelfEdges(g: LayoutGraph): Unit =
    for e <- g.edges() do
      if e.v == e.w then
        val node = g.node(e.v)
        if node.selfEdges == null then node.selfEdges = js.Array()
        node.selfEdges.push(SelfEdge(e, g.edge(e)))
        g.removeEdge(e)

  // --- edge label ranks

  /** Adds a node in the middle of each edge that has a label, so that removeEmptyRanks keeps its
    * rank.
    */
  private def injectEdgeLabelProxies(g: LayoutGraph, ids: Ids): Unit =
    for e <- g.edges() do
      val edge = g.edge(e)
      if edge.width != 0 && edge.height != 0 then
        val vRank = g.node(e.v).rank.get
        val wRank = g.node(e.w).rank.get
        // The difference is even: every minlen was doubled.
        val label = NodeLabel(rank = (wRank - vRank) / 2 + vRank, edgeObj = e)
        Util.addDummyNode(g, ids, Dummy.EdgeProxy, label, "_ep")

  /** Gives each cluster the ranks of its borders. */
  private def assignRankMinMax(g: LayoutGraph): Unit =
    for v <- g.nodes() do if g.node(v).borderTop != null then Util.clustersUnsupported()
    g.label.maxRank = 0

  private def removeEdgeLabelProxies(g: LayoutGraph): Unit =
    for v <- g.nodes() do
      val node = g.node(v)
      if node.dummy == Dummy.EdgeProxy then
        g.edge(node.edgeObj).labelRank = node.rank
        g.removeNode(v)

  /** Adds the border nodes of each cluster at each of its ranks. */
  private def addBorderSegments(g: LayoutGraph): Unit =
    def dfs(v: String): Unit =
      val children = g.children(v)
      val node = g.node(v)
      for child <- children do dfs(child)
      if node.minRank.isDefined then Util.clustersUnsupported()
    for v <- g.children(Graph.Root) do dfs(v)

  // --- self edges

  private def hasSelfEdgePoints(label: EdgeLabel): Boolean = label.points != null && label.points.length == 7

  private def selfEdgePoints(x: Double, y: Double, dx: Double, dy: Double): js.Array[Point] =
    js.Array(
      Point(x + dx, y - dy),
      Point(x + dx, y - dy),
      Point(x, y),
      Point(x - dx, y + dy),
      Point(x - dx, y + dy),
      Point(x, y),
      Point(x, y)
    )

  private def insertSelfEdges(g: LayoutGraph, ids: Ids): Unit =
    for layer <- Util.buildLayerMatrix(g) do
      var orderShift = 0
      for i <- 0 until layer.length do
        val node = g.node(layer(i))
        if node.rank.isEmpty then node.rank = 0
        node.order = i + orderShift
        if node.selfEdges != null then
          for selfEdge <- node.selfEdges do
            val label = selfEdge.label
            orderShift += 1
            val dummy = NodeLabel(label.width, label.height, node.rank, i + orderShift, selfEdge.e, label)
            Util.addDummyNode(g, ids, Dummy.SelfEdge, dummy, "_se")
            if !hasSelfEdgePoints(label) then label.points = selfEdgePoints(0, 0, 0, 10)
          node.selfEdges = null

  private def isFinite(value: Double): Boolean = !value.isNaN && !value.isInfinite

  private def finiteOr(value: js.UndefOr[Double], other: Double): Double =
    if value.isDefined && isFinite(value.get) then value.get else other

  private def positionSelfEdges(g: LayoutGraph): Unit =
    for v <- g.nodes() do
      val node = g.node(v)
      if node.dummy == Dummy.SelfEdge then
        val e = node.edgeObj
        val label = node.edgeLabel
        val selfNode = g.node(e.v)
        val x = finiteOr(node.x, finiteOr(selfNode.x, 0))
        val y = finiteOr(node.y, finiteOr(selfNode.y, 0))
        val dx = finiteOr(selfNode.width, 0) / 2
        val dy = finiteOr(selfNode.height, 0) / 2
        label.points = selfEdgePoints(x, y, dx, dy)
        label.x = x
        label.y = y
        g.setEdge(e.v, e.w, label, e.name)
        g.removeNode(v)
      else if node.selfEdges != null then
        for selfEdge <- node.selfEdges do
          val label = selfEdge.label
          if !hasSelfEdgePoints(label) then
            val dx = finiteOr(node.width, 0) / 2
            val dy = finiteOr(node.height, 0) / 2
            label.points = selfEdgePoints(finiteOr(node.x, 0), finiteOr(node.y, 0), dx, dy)

  private def removeBorderNodes(g: LayoutGraph): Unit =
    checkFlat(g)
    for v <- g.nodes() do if g.node(v).dummy == Dummy.Border then g.removeNode(v)

  // --- coordinate system

  private def adjustCoordinateSystem(g: LayoutGraph): Unit =
    val rankdir = g.label.rankdir
    if rankdir == RankDir.LR || rankdir == RankDir.RL then swapWidthHeight(g)

  private def undoCoordinateSystem(g: LayoutGraph): Unit =
    val rankdir = g.label.rankdir
    if rankdir == RankDir.BT || rankdir == RankDir.RL then reverseY(g)
    if rankdir == RankDir.LR || rankdir == RankDir.RL then
      swapXY(g)
      swapWidthHeight(g)

  private def swapWidthHeight(g: LayoutGraph): Unit =
    for v <- g.nodes() do
      val node = g.node(v)
      val width = node.width
      node.width = node.height
      node.height = width
    for e <- g.edges() do
      val edge = g.edge(e)
      val width = edge.width
      edge.width = edge.height
      edge.height = width

  private def reverseY(g: LayoutGraph): Unit =
    for v <- g.nodes() do
      val node = g.node(v)
      node.y = -node.y.get
    for e <- g.edges() do
      val edge = g.edge(e)
      if edge.points != null then for p <- edge.points do p.y = -p.y
      if edge.y.isDefined then edge.y = -edge.y.get

  private def swapXY(g: LayoutGraph): Unit =
    for v <- g.nodes() do
      val node = g.node(v)
      val x = node.x
      node.x = node.y
      node.y = x
    for e <- g.edges() do
      val edge = g.edge(e)
      if edge.points != null then
        for p <- edge.points do
          val x = p.x
          p.x = p.y
          p.y = x
      if edge.x.isDefined then
        val x = edge.x
        edge.x = edge.y
        edge.y = x

  // --- final coordinates

  /** Moves the center of each edge label away from the line by its offset. */
  private def fixupEdgeLabelCoords(g: LayoutGraph): Unit =
    for e <- g.edges() do
      val edge = g.edge(e)
      if edge.x.isDefined then
        if edge.labelpos == LabelPos.L || edge.labelpos == LabelPos.R then edge.width -= edge.labeloffset
        if edge.labelpos == LabelPos.L then edge.x = edge.x.get - (edge.width / 2 + edge.labeloffset)
        else if edge.labelpos == LabelPos.R then edge.x = edge.x.get + (edge.width / 2 + edge.labeloffset)

  private def translateGraph(g: LayoutGraph): Unit =
    var minX = Double.PositiveInfinity
    var maxX = 0.0
    var minY = Double.PositiveInfinity
    var maxY = 0.0
    val label = g.label
    val marginX = label.marginx
    val marginY = label.marginy

    @inline def getExtremes(x: Double, y: Double, w: Double, h: Double): Unit =
      minX = math.min(minX, x - w / 2)
      maxX = math.max(maxX, x + w / 2)
      minY = math.min(minY, y - h / 2)
      maxY = math.max(maxY, y + h / 2)

    for v <- g.nodes() do
      val node = g.node(v)
      getExtremes(node.x.get, node.y.get, node.width, node.height)
    for e <- g.edges() do
      val edge = g.edge(e)
      if edge.x.isDefined then getExtremes(edge.x.get, edge.y.get, edge.width, edge.height)

    minX -= marginX
    minY -= marginY

    for v <- g.nodes() do
      val node = g.node(v)
      node.x = node.x.get - minX
      node.y = node.y.get - minY
    for e <- g.edges() do
      val edge = g.edge(e)
      for p <- edge.points do
        p.x -= minX
        p.y -= minY
      if edge.x.isDefined then edge.x = edge.x.get - minX
      if edge.y.isDefined then edge.y = edge.y.get - minY

    label.width = maxX - minX + marginX
    label.height = maxY - minY + marginY

  /** Adds the points where each edge meets the borders of its nodes. */
  private def assignNodeIntersects(g: LayoutGraph): Unit =
    // Self edges have their points already.
    for e <- g.edges() do
      if e.v != e.w then
        val edge = g.edge(e)
        val nodeV = g.node(e.v)
        val nodeW = g.node(e.w)
        val points = edge.points
        if points == null then
          edge.points = js.Array(
            Util.intersectRect(nodeV, nodeW.x.get, nodeW.y.get),
            Util.intersectRect(nodeW, nodeV.x.get, nodeV.y.get)
          )
        else
          val p1 = points(0)
          val p2 = points(points.length - 1)
          points.unshift(Util.intersectRect(nodeV, p1.x, p1.y))
          points.push(Util.intersectRect(nodeW, p2.x, p2.y))

  private def reversePointsForReversedEdges(g: LayoutGraph): Unit =
    for e <- g.edges() do
      val edge = g.edge(e)
      if edge.reversed then edge.points.reverseInPlace()
