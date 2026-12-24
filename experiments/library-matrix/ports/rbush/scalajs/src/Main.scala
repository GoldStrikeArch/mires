// Entry of the Scala.js port: the seeded program of libraries/rbush/reference.mjs. The input is
// read in place through an @js.native facade; the rows are JS arrays of numbers and booleans.
package rbush

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Double = js.native
  val maxEntries: Int = js.native
  val world: Double = js.native
  val size: Double = js.native
  val loads: js.Array[Int] = js.native
  val rounds: Int = js.native
  val inserts: Int = js.native
  val removes: Int = js.native
  val searches: Int = js.native
  val collides: Int = js.native
  val query: Double = js.native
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

object Main:
  private def mixIds(initial: Int, items: js.Array[Item]): Int =
    var hash = initial
    var i = 0
    while i < items.length do
      hash = hash * 31 + items(i).id
      i += 1
    hash

  @JSExportTopLevel("run")
  def run(input: Input): js.Array[js.Array[Any]] =
    val random = Mulberry32(input.seed)
    val world = input.world
    val salt = input.salt
    var id = 0
    def box(size: Double): Item =
      val minX = random.next() * world + salt
      val minY = random.next() * world + salt
      val maxX = minX + random.next() * size
      val maxY = minY + random.next() * size
      val item = Item(minX, minY, maxX, maxY, id)
      id += 1
      item

    val tree = RBush(input.maxEntries)
    val live = js.Array[Item]()
    val out = js.Array[js.Array[Any]]()

    for size <- input.loads do
      val items = js.Array[Item]()
      for _ <- 0 until size do items.push(box(input.size))
      for i <- 0 until size do live.push(items(i))
      tree.load(items)

    var hits = 0
    var hash = 0
    var collisions = 0
    for _ <- 0 until input.rounds do
      for _ <- 0 until input.inserts do
        val item = box(input.size)
        live.push(item)
        tree.insert(item)
      var removed = 0
      while removed < input.removes && live.length > 0 do
        val index = math.floor(random.next() * live.length).toInt
        val item = live(index)
        live(index) = live(live.length - 1)
        live.pop()
        tree.remove(item)
        removed += 1
      for _ <- 0 until input.searches do
        val found = tree.search(box(input.query))
        hits += found.length
        hash = mixIds(hash, found)
      for _ <- 0 until input.collides do if tree.collides(box(input.query)) then collisions += 1
      if input.detail then out.push(js.Array[Any](hits, hash, collisions))

    val all = tree.all()
    val order = mixIds(0, all)
    val root = tree.root
    out.push(
      js.Array[Any](
        hits, hash, collisions, all.length, order, root.height, root.minX, root.minY, root.maxX, root.maxY
      )
    )
    if input.detail then
      def visit(node: Node): Unit =
        out.push(
          js.Array[Any](
            node.height, node.leaf, node.children.length, node.minX, node.minY, node.maxX, node.maxY
          )
        )
        if !node.leaf then for child <- node.children do visit(child.asInstanceOf[Node])
      visit(root)
    out
