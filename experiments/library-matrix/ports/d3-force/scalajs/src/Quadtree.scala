// The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (`addAll`, `add`),
// cover.js, quad.js, visit.js and visitAfter.js.
package force

import scala.scalajs.js

/** A simulation node. The simulation sets `index`, `vx` and `vy` when it takes the node. */
final class Node(var x: Double, var y: Double):
  var index = 0
  var vx = Double.NaN
  var vy = Double.NaN

/**
 * A node of the tree: internal if it has `children`, a leaf otherwise (null, as absent fields are in
 * d3). The forces annotate both: many-body writes `x`, `y` and `value`, collide writes `r`.
 */
final class Quad(val children: js.Array[Quad], val data: Node):
  var next: Quad = null
  var x = 0.0
  var y = 0.0
  var value = 0.0
  var r = 0.0

/** quad.js: a tree node and its bounds, on the stack of a traversal. */
final class Frame(val node: Quad, val x0: Double, val y0: Double, val x1: Double, val y1: Double)

final class Quadtree(getX: Node => Double, getY: Node => Double):
  private var x0 = Double.NaN
  private var y0 = Double.NaN
  private var x1 = Double.NaN
  private var y1 = Double.NaN
  private var root: Quad = null

  /** `bottom << 1 | right` */
  private def quadrant(right: Boolean, bottom: Boolean): Int =
    (if bottom then 2 else 0) + (if right then 1 else 0)

  def cover(x: Double, y: Double): Unit =
    if !(x.isNaN || y.isNaN) then
      var x0 = this.x0
      var y0 = this.y0
      var x1 = this.x1
      var y1 = this.y1
      if x0.isNaN then
        // Integer extents, so that doubling them later is exact.
        x0 = Math.floor(x)
        x1 = x0 + 1
        y0 = Math.floor(y)
        y1 = y0 + 1
      else
        var z = x1 - x0
        if z == 0 then z = 1
        var node = root
        while x0 > x || x >= x1 || y0 > y || y >= y1 do
          val i = quadrant(x < x0, y < y0)
          val children = js.Array[Quad](null, null, null, null)
          children(i) = node
          node = Quad(children, null)
          z *= 2
          i match
            case 0 =>
              x1 = x0 + z
              y1 = y0 + z
            case 1 =>
              x0 = x1 - z
              y1 = y0 + z
            case 2 =>
              x1 = x0 + z
              y0 = y1 - z
            case _ =>
              x0 = x1 - z
              y0 = y1 - z
        if root != null && root.children != null then root = node
      this.x0 = x0
      this.y0 = y0
      this.x1 = x1
      this.y1 = y1

  /** `parent ? parent[i] = quad : tree._root = quad` */
  private def place(parent: js.Array[Quad], i: Int, quad: Quad): Unit =
    if parent != null then parent(i) = quad else root = quad

  def add(x: Double, y: Double, d: Node): Unit =
    if !(x.isNaN || y.isNaN) then
      var x0 = this.x0
      var y0 = this.y0
      var x1 = this.x1
      var y1 = this.y1
      val leaf = Quad(null, d)
      var node = root

      // Find the existing leaf for the new point, or its empty place.
      var parent: js.Array[Quad] = null
      var i = 0
      while node != null && node.children != null do
        val xm = (x0 + x1) / 2
        val right = x >= xm
        if right then x0 = xm else x1 = xm
        val ym = (y0 + y1) / 2
        val bottom = y >= ym
        if bottom then y0 = ym else y1 = ym
        parent = node.children
        i = quadrant(right, bottom)
        node = parent(i)

      if node == null then place(parent, i, leaf)
      else
        // Is the new point exactly coincident with the existing point?
        val xp = getX(node.data)
        val yp = getY(node.data)
        if x == xp && y == yp then
          leaf.next = node
          place(parent, i, leaf)
        else
          // Otherwise, split the leaf node until the old and new point are separated.
          var splitting = true
          while splitting do
            val children = js.Array[Quad](null, null, null, null)
            place(parent, i, Quad(children, null))
            parent = children
            val xm = (x0 + x1) / 2
            val right = x >= xm
            if right then x0 = xm else x1 = xm
            val ym = (y0 + y1) / 2
            val bottom = y >= ym
            if bottom then y0 = ym else y1 = ym
            i = quadrant(right, bottom)
            val j = quadrant(xp >= xm, yp >= ym)
            if i != j then
              children(j) = node
              children(i) = leaf
              splitting = false

  def addAll(data: js.Array[Node]): Unit =
    val n = data.length
    val xz = new Array[Double](n)
    val yz = new Array[Double](n)
    var x0 = Double.PositiveInfinity
    var y0 = Double.PositiveInfinity
    var x1 = Double.NegativeInfinity
    var y1 = Double.NegativeInfinity

    // Compute the points and their extent.
    var i = 0
    while i < n do
      val d = data(i)
      val x = getX(d)
      val y = getY(d)
      if x.isNaN || y.isNaN then xz(i) = Double.NaN
      else
        xz(i) = x
        yz(i) = y
        if x < x0 then x0 = x
        if x > x1 then x1 = x
        if y < y0 then y0 = y
        if y > y1 then y1 = y
      i += 1

    // Expand the tree to cover the new points, then add them.
    if !(x0 > x1 || y0 > y1) then
      cover(x0, y0)
      cover(x1, y1)
      i = 0
      while i < n do
        add(xz(i), yz(i), data(i))
        i += 1

  /** Pre-order on an explicit stack; `callback` returns true to skip the children. */
  @inline def visit(callback: (Quad, Double, Double, Double, Double) => Boolean): Unit =
    val quads = js.Array[Frame]()
    if root != null then quads.push(Frame(root, x0, y0, x1, y1))
    while quads.length > 0 do
      val q = quads.pop()
      val node = q.node
      val x0 = q.x0
      val y0 = q.y0
      val x1 = q.x1
      val y1 = q.y1
      if !callback(node, x0, y0, x1, y1) && node.children != null then
        val children = node.children
        val xm = (x0 + x1) / 2
        val ym = (y0 + y1) / 2
        if children(3) != null then quads.push(Frame(children(3), xm, ym, x1, y1))
        if children(2) != null then quads.push(Frame(children(2), x0, ym, xm, y1))
        if children(1) != null then quads.push(Frame(children(1), xm, y0, x1, ym))
        if children(0) != null then quads.push(Frame(children(0), x0, y0, xm, ym))

  /** Post-order: the reverse of the order in which a stack walk meets the nodes. */
  @inline def visitAfter(callback: (Quad, Double, Double, Double, Double) => Unit): Unit =
    val quads = js.Array[Frame]()
    val next = js.Array[Frame]()
    if root != null then quads.push(Frame(root, x0, y0, x1, y1))
    while quads.length > 0 do
      val q = quads.pop()
      val children = q.node.children
      if children != null then
        val x0 = q.x0
        val y0 = q.y0
        val x1 = q.x1
        val y1 = q.y1
        val xm = (x0 + x1) / 2
        val ym = (y0 + y1) / 2
        if children(0) != null then quads.push(Frame(children(0), x0, y0, xm, ym))
        if children(1) != null then quads.push(Frame(children(1), xm, y0, x1, ym))
        if children(2) != null then quads.push(Frame(children(2), x0, ym, xm, y1))
        if children(3) != null then quads.push(Frame(children(3), xm, ym, x1, y1))
      next.push(q)
    while next.length > 0 do
      val q = next.pop()
      callback(q.node, q.x0, q.y0, q.x1, q.y1)

/** `quadtree(nodes, x, y)` */
def quadtree(nodes: js.Array[Node], x: Node => Double, y: Node => Double): Quadtree =
  val tree = Quadtree(x, y)
  tree.addAll(nodes)
  tree
