// The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.
package force

import scala.collection.mutable
import scala.scalajs.js

/** d3's force function and its `initialize` method. */
trait Force:
  def initialize(nodes: js.Array[Node], random: Random): Unit
  def apply(alpha: Double): Unit

final class ManyBody(strength: Double, theta: Double, distanceMax: Double = Double.PositiveInfinity) extends Force:
  private var nodes: js.Array[Node] = js.Array()
  private var random: Random = () => 0.0
  private var strengths = new Array[Double](0)
  private val distanceMin2 = 1.0
  private val distanceMax2 = distanceMax * distanceMax
  private val theta2 = theta * theta

  def initialize(nodes: js.Array[Node], random: Random): Unit =
    this.nodes = nodes
    this.random = random
    strengths = new Array[Double](nodes.length)
    var i = 0
    while i < nodes.length do
      strengths(nodes(i).index) = strength
      i += 1

  def apply(alpha: Double): Unit =
    val tree = quadtree(nodes, _.x, _.y)
    tree.visitAfter((quad, _, _, _, _) => accumulate(quad))
    var i = 0
    while i < nodes.length do
      val node = nodes(i)
      tree.visit((quad, x1, _, x2, _) => attract(quad, x1, x2, node, alpha))
      i += 1

  private def accumulate(quad: Quad): Unit =
    var strength = 0.0
    val children = quad.children
    if children != null then
      // For internal nodes, accumulate forces from child quadrants.
      var weight = 0.0
      var x = 0.0
      var y = 0.0
      var i = 0
      while i < 4 do
        val q = children(i)
        if q != null then
          val c = Math.abs(q.value)
          if c != 0 then
            strength += q.value
            weight += c
            x += c * q.x
            y += c * q.y
        i += 1
      quad.x = x / weight
      quad.y = y / weight
    else
      // For leaf nodes, accumulate forces from coincident quadrants.
      quad.x = quad.data.x
      quad.y = quad.data.y
      var q = quad
      while q != null do
        strength += strengths(q.data.index)
        q = q.next
    quad.value = strength

  /** The visitor of `force`: d3's inner `apply`. */
  private def attract(quad: Quad, x1: Double, x2: Double, node: Node, alpha: Double): Boolean =
    val value = quad.value
    if value == 0 then true
    else
      var x = quad.x - node.x
      var y = quad.y - node.y
      val w = x2 - x1
      var l = x * x + y * y

      // Apply the Barnes-Hut approximation if possible.
      // Limit forces for very close nodes; randomize direction if coincident.
      if w * w / theta2 < l then
        if l < distanceMax2 then
          if x == 0 then
            x = jiggle(random)
            l += x * x
          if y == 0 then
            y = jiggle(random)
            l += y * y
          if l < distanceMin2 then l = Math.sqrt(distanceMin2 * l)
          node.vx += x * value * alpha / l
          node.vy += y * value * alpha / l
        true
      // Otherwise, process points directly.
      else if quad.children != null || l >= distanceMax2 then false
      else
        // Limit forces for very close nodes; randomize direction if coincident.
        if (quad.data ne node) || quad.next != null then
          if x == 0 then
            x = jiggle(random)
            l += x * x
          if y == 0 then
            y = jiggle(random)
            l += y * y
          if l < distanceMin2 then l = Math.sqrt(distanceMin2 * l)
        var q = quad
        while q != null do
          val data = q.data
          if data ne node then
            val w = strengths(data.index) * alpha / l
            node.vx += x * w
            node.vy += y * w
          q = q.next
        false

/** A link by node ids, as the caller gives it. */
final class LinkIds(val source: Int, val target: Int)

/** A link whose ends are resolved: d3 replaces the ids in the link by the nodes. */
final class ResolvedLink(val index: Int, val source: Node, val target: Node)

final class Link(ids: js.Array[LinkIds], distance: Double, iterations: Int) extends Force:
  private var random: Random = () => 0.0
  private var links = new Array[ResolvedLink](0)
  private var strengths = new Array[Double](0)
  private var distances = new Array[Double](0)
  private var bias = new Array[Double](0)

  def initialize(nodes: js.Array[Node], random: Random): Unit =
    this.random = random
    val m = ids.length
    val nodeById = mutable.HashMap.empty[Int, Node]
    nodes.foreach(node => nodeById(node.index) = node)
    def find(id: Int): Node = nodeById.getOrElse(id, throw java.util.NoSuchElementException(s"node not found: $id"))
    val count = new Array[Int](nodes.length)
    links = Array.tabulate(m) { i =>
      val link = ResolvedLink(i, find(ids(i).source), find(ids(i).target))
      count(link.source.index) += 1
      count(link.target.index) += 1
      link
    }
    bias = links.map { link =>
      val source = count(link.source.index)
      source.toDouble / (source + count(link.target.index))
    }
    strengths = links.map(link => 1.0 / Math.min(count(link.source.index), count(link.target.index)))
    distances = links.map(_ => distance)

  def apply(alpha: Double): Unit =
    val links = this.links
    val strengths = this.strengths
    val distances = this.distances
    val bias = this.bias
    var k = 0
    while k < iterations do
      var i = 0
      while i < links.length do
        val link = links(i)
        val source = link.source
        val target = link.target
        var x = target.x + target.vx - source.x - source.vx
        if x == 0 || x.isNaN then x = jiggle(random)
        var y = target.y + target.vy - source.y - source.vy
        if y == 0 || y.isNaN then y = jiggle(random)
        var l = Math.sqrt(x * x + y * y)
        l = (l - distances(i)) / l * alpha * strengths(i)
        x *= l
        y *= l
        var b = bias(i)
        target.vx -= x * b
        target.vy -= y * b
        b = 1 - b
        source.vx += x * b
        source.vy += y * b
        i += 1
      k += 1

final class Collide(radius: Double, iterations: Int) extends Force:
  private var nodes: js.Array[Node] = js.Array()
  private var random: Random = () => 0.0
  private var radii = new Array[Double](0)
  private val strength = 1.0

  def initialize(nodes: js.Array[Node], random: Random): Unit =
    this.nodes = nodes
    this.random = random
    radii = new Array[Double](nodes.length)
    var i = 0
    while i < nodes.length do
      radii(nodes(i).index) = radius
      i += 1

  private def prepare(quad: Quad): Unit =
    val children = quad.children
    if children == null then quad.r = radii(quad.data.index)
    else
      quad.r = 0
      var i = 0
      while i < 4 do
        val q = children(i)
        if q != null && q.r > quad.r then quad.r = q.r
        i += 1

  def apply(alpha: Double): Unit =
    var k = 0
    while k < iterations do
      val tree = quadtree(nodes, d => d.x + d.vx, d => d.y + d.vy)
      tree.visitAfter((quad, _, _, _, _) => prepare(quad))
      var i = 0
      while i < nodes.length do
        val node = nodes(i)
        val ri = radii(node.index)
        val ri2 = ri * ri
        val xi = node.x + node.vx
        val yi = node.y + node.vy
        tree.visit { (quad, x0, y0, x1, y1) =>
          val data = quad.data
          val rj = quad.r
          val r = ri + rj
          if data != null then
            if data.index > node.index then separate(node, data, xi, yi, ri2, rj, r)
            false
          else x0 > xi + r || x1 < xi - r || y0 > yi + r || y1 < yi - r
        }
        i += 1
      k += 1

  /** Pushes two overlapping nodes apart: d3's inner `apply` for a leaf. */
  private def separate(node: Node, data: Node, xi: Double, yi: Double, ri2: Double, rj: Double, r: Double): Unit =
    var x = xi - data.x - data.vx
    var y = yi - data.y - data.vy
    var l = x * x + y * y
    if l < r * r then
      if x == 0 then
        x = jiggle(random)
        l += x * x
      if y == 0 then
        y = jiggle(random)
        l += y * y
      l = Math.sqrt(l)
      l = (r - l) / l * strength
      x *= l
      y *= l
      val rj2 = rj * rj
      var share = rj2 / (ri2 + rj2)
      node.vx += x * share
      node.vy += y * share
      share = 1 - share
      data.vx -= x * share
      data.vy -= y * share

final class PositionX(x: Double, strength: Double) extends Force:
  private var nodes: js.Array[Node] = js.Array()
  private var strengths = new Array[Double](0)
  private var xz = new Array[Double](0)

  def initialize(nodes: js.Array[Node], random: Random): Unit =
    this.nodes = nodes
    xz = Array.fill(nodes.length)(x)
    strengths = xz.map(x => if x.isNaN then 0.0 else strength)

  def apply(alpha: Double): Unit =
    var i = 0
    while i < nodes.length do
      val node = nodes(i)
      node.vx += (xz(i) - node.x) * strengths(i) * alpha
      i += 1

final class PositionY(y: Double, strength: Double) extends Force:
  private var nodes: js.Array[Node] = js.Array()
  private var strengths = new Array[Double](0)
  private var yz = new Array[Double](0)

  def initialize(nodes: js.Array[Node], random: Random): Unit =
    this.nodes = nodes
    yz = Array.fill(nodes.length)(y)
    strengths = yz.map(y => if y.isNaN then 0.0 else strength)

  def apply(alpha: Double): Unit =
    var i = 0
    while i < nodes.length do
      val node = nodes(i)
      node.vy += (yz(i) - node.y) * strengths(i) * alpha
      i += 1

final class Center(x: Double, y: Double) extends Force:
  private var nodes: js.Array[Node] = js.Array()
  private val strength = 1.0

  def initialize(nodes: js.Array[Node], random: Random): Unit = this.nodes = nodes

  def apply(alpha: Double): Unit =
    val n = nodes.length
    var sx = 0.0
    var sy = 0.0
    var i = 0
    while i < n do
      val node = nodes(i)
      sx += node.x
      sy += node.y
      i += 1
    sx = (sx / n - x) * strength
    sy = (sy / n - y) * strength
    i = 0
    while i < n do
      val node = nodes(i)
      node.x -= sx
      node.y -= sy
      i += 1
