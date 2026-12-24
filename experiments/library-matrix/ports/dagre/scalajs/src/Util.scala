package dagre

import scala.scalajs.js

/** The generator of `uniqueId`: one counter for all layouts of a run. */
final class Ids:
  private var counter = 0

  def unique(prefix: String): String =
    counter += 1
    prefix + counter

object Util:
  def clustersUnsupported(): Nothing = throw UnsupportedOperationException("clusters")

  def addDummyNode(g: LayoutGraph, ids: Ids, dummy: String, attrs: NodeLabel, name: String): String =
    var v = name
    while g.hasNode(v) do v = ids.unique(name)
    attrs.dummy = dummy
    g.setNode(v, attrs)
    v

  /** The graph without its hierarchy, over the same labels. */
  def asNonCompoundGraph(g: LayoutGraph): LayoutGraph =
    val simplified = new LayoutGraph(g.label, multigraph = g.multigraph)
    for v <- g.nodes() do if g.children(v).length == 0 then simplified.setNode(v, g.node(v))
    for e <- g.edges() do simplified.setEdge(e.v, e.w, g.edge(e), e.name)
    simplified

  /** The point where the line from (px, py) to the center of rect crosses its border. */
  def intersectRect(rect: NodeLabel, px: Double, py: Double): Point =
    val x = rect.x.get
    val y = rect.y.get
    val dx = px - x
    val dy = py - y
    var w = rect.width / 2
    var h = rect.height / 2
    if dx == 0 && dy == 0 then
      throw IllegalStateException("Not possible to find intersection inside of the rectangle")
    if dx == 0 || math.abs(dy) * w > math.abs(dx) * h then
      if dy < 0 then h = -h
      Point(x + h * dx / dy, y + h)
    else
      if dx < 0 then w = -w
      Point(x + w, y + w * dy / dx)

  /** The node ids by rank and order. */
  def buildLayerMatrix(g: LayoutGraph): js.Array[js.Array[String]] =
    val layering = js.Array[js.Array[String]]()
    for _ <- 0 to maxRank(g) do layering.push(js.Array())
    for v <- g.nodes() do
      val node = g.node(v)
      if node.rank.isDefined then layering(node.rank.get)(node.order) = v
    layering

  def maxRank(g: LayoutGraph): Int = maxOf(g.nodes().map(v => g.node(v).rank.getOrElse(0)))

  def normalizeRanks(g: LayoutGraph): Unit =
    val min = minOf(g.nodes().map(v => g.node(v).rank.getOrElse(Int.MaxValue)))
    for v <- g.nodes() do
      val node = g.node(v)
      if node.rank.isDefined then node.rank = node.rank.get - min

  def removeEmptyRanks(g: LayoutGraph): Unit =
    // Ranks may not start at 0, so we need to offset them.
    val offset = minOf(g.nodes().map(v => g.node(v).rank).filter(_.isDefined).map(_.get))
    val layers = js.Array[js.UndefOr[js.Array[String]]]()
    for v <- g.nodes() do
      val rank = g.node(v).rank.get - offset
      while layers.length <= rank do layers.push(js.undefined)
      if layers(rank).isEmpty then layers(rank) = js.Array[String]()
      layers(rank).get.push(v)

    var delta = 0
    val nodeRankFactor = g.label.nodeRankFactor
    for i <- 0 until layers.length do
      val vs = layers(i)
      if vs.isEmpty then
        if i % nodeRankFactor != 0 then delta -= 1
      else if delta != 0 then
        for v <- vs.get do
          val node = g.node(v)
          node.rank = node.rank.get + delta

  def minOf(values: js.Array[Int]): Int =
    var min = values(0)
    var i = 1
    while i < values.length do
      if values(i) < min then min = values(i)
      i += 1
    min

  def maxOf(values: js.Array[Int]): Int =
    var max = values(0)
    var i = 1
    while i < values.length do
      if values(i) > max then max = values(i)
      i += 1
    max

  /** The comparison that orders dummy nodes as the previous layout did. A layout without a previous
    * one passes no old nodes; dynamic layout is not part of the port.
    */
  def compareByOldOrder(oldNodes: NodeMap, a: NodeLabel, b: NodeLabel): Int =
    if oldNodes == null then 0 else throw UnsupportedOperationException("dynamic layout")
