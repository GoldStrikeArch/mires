// Entry of the Scala.js port: the seeded program of libraries/dagre/reference.mjs. The input is
// read in place through an @js.native facade; the rows are JS arrays.
package dagre

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Int = js.native
  val graphs: Int = js.native
  val nodes: Int = js.native
  val window: Int = js.native
  val dense: Int = js.native
  val labels: Int = js.native
  val rankdir: String = js.native
  val nodesep: Double = js.native
  val ranksep: Double = js.native
  val detail: Boolean = js.native

/** mulberry32: a seeded generator of [0, 1). */
final class Mulberry32(private var state: Int):
  def next(): Double =
    state += 0x6d2b79f5
    val s = state
    var t = (s ^ (s >>> 15)) * (1 | s)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val r = t ^ (t >>> 14)
    // the unsigned reading of r
    (if r < 0 then r + 4294967296.0 else r.toDouble) / 4294967296.0

  def int(n: Int): Int = math.floor(next() * n).toInt

object Main:
  /** `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. */
  private def mix(hash: Int, value: Double): Int =
    val exact = hash * 31 + value
    // The remainder has the sign of the sum, so it takes one step at most to the int range.
    val sum = (if exact < 0 then math.ceil(exact) else math.floor(exact)) % 4294967296.0
    if sum >= 2147483648.0 then (sum - 4294967296.0).toInt
    else if sum < -2147483648.0 then (sum + 4294967296.0).toInt
    else sum.toInt

  private def build(input: Input, seed: Int): LayoutGraph =
    val shape = Mulberry32(seed)
    val size = Mulberry32(seed + input.salt)
    val label = GraphLabel(
      rankdir = input.rankdir,
      nodesep = input.nodesep,
      ranksep = input.ranksep,
      marginx = 8,
      marginy = 8
    )
    val graph = new LayoutGraph(label, multigraph = true)
    for i <- 0 until input.nodes do
      val width = 40 + math.floor(size.next() * 160)
      val height = 24 + math.floor(size.next() * 40)
      graph.setNode("n" + i, NodeLabel(width, height))

    def edgeLabel(): EdgeLabel =
      if shape.int(100) < input.labels then
        val width = 20 + math.floor(size.next() * 60)
        val minlen = 1 + shape.int(2)
        val weight = 1.0 + shape.int(3)
        val pos = shape.int(3)
        val labelpos = if pos == 0 then LabelPos.L else if pos == 1 then LabelPos.C else LabelPos.R
        EdgeLabel(minlen, weight, width, 14, labelpos = labelpos)
      else EdgeLabel(weight = 1.0 + shape.int(2))

    for i <- 1 until input.nodes do
      val parents = if shape.int(100) < input.dense then 2 else 1
      for k <- 0 until parents do
        val parent = math.max(0, i - 1 - shape.int(input.window))
        graph.setEdge("n" + parent, "n" + i, edgeLabel(), "e" + k)
      val odd = shape.int(100)
      if odd < 3 then
        val target = shape.int(i)
        graph.setEdge("n" + i, "n" + target, edgeLabel(), "back")
      else if odd < 5 then graph.setEdge("n" + i, "n" + i, edgeLabel(), "self")
    graph

  @JSExportTopLevel("run")
  def run(input: Input): js.Array[js.Array[Any]] =
    val ids = Ids()
    val out = js.Array[js.Array[Any]]()
    for g <- 0 until input.graphs do
      val graph = build(input, input.seed + g)
      graph.label.previous = Layout.layout(graph, ids, LayoutOptions())
      var hash = 0
      var points = 0
      var sumX = 0.0
      var sumY = 0.0
      val nodes = js.Array[js.Array[Any]]()
      for v <- graph.nodes() do
        val node = graph.node(v)
        val x = node.x.get
        val y = node.y.get
        val rank = node.rank.get
        hash = mix(mix(mix(mix(hash, x * 64), y * 64), rank), node.order)
        if input.detail then nodes.push(js.Array[Any](v, x, y, rank, node.order))
      val edges = js.Array[js.Array[Any]]()
      for e <- graph.edges() do
        val edge = graph.edge(e)
        points += edge.points.length
        for p <- edge.points do
          sumX += p.x
          sumY += p.y
          hash = mix(mix(hash, p.x * 64), p.y * 64)
        if input.detail then
          val labelPosition = if edge.x.isDefined then js.Array(edge.x.get, edge.y.get) else js.Array[Double]()
          val pairs = edge.points.map(p => js.Array(p.x, p.y))
          edges.push(js.Array[Any](e.v, e.w, e.name, labelPosition, pairs))
      val label = graph.label
      val result =
        js.Array[Any](graph.nodeCount, graph.edgeCount, points, label.width, label.height, sumX, sumY, hash)
      if input.detail then
        result.push(nodes)
        result.push(edges)
      out.push(result)
    out
