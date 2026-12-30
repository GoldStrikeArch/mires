// core/compaction/cellIndex: the items of each column (or row), sorted by position.
package gridlayout

import scala.scalajs.js

/** Items by position in the lanes they cross. Items are numbered by their place in `items`. */
final class LaneIndex(items: Layout, axis: Axis, capacity: Int):
  private val lanes = JsMap[Int, js.Array[Int]]()

  /** The longest item added: how far before a query an overlap can start. */
  private var longest = 0.0
  private var stamp = 0
  private val stamps = new Array[Int](capacity)

  private inline def forEachUnit(item: LayoutItem)(inline visit: Int => Unit): Unit =
    var unit = axis.cross(item).toInt
    val end = unit + axis.crossSize(item).toInt
    while unit < end do
      visit(unit)
      unit += 1

  private inline def forEachLane(item: LayoutItem)(inline visit: js.Array[Int] => Unit): Unit =
    forEachUnit(item) { unit =>
      val lane = lanes.get(unit)
      if lane.isDefined then visit(lane.get)
    }

  /** The first slot of the lane whose item starts at or after `from`. */
  private def lowerBound(lane: js.Array[Int], from: Double): Int =
    partitionPoint(lane.length)(mid => axis.pos(items(lane(mid))) < from)

  def add(index: Int): Unit =
    val item = items(index)
    longest = math.max(longest, axis.size(item))
    forEachUnit(item) { unit =>
      if !lanes.has(unit) then lanes.set(unit, js.Array[Int]())
      val lane = lanes.get(unit).get
      lane.insert(lowerBound(lane, axis.pos(item) + 1), index)
    }

  def remove(index: Int): Unit =
    val item = items(index)
    forEachLane(item) { lane =>
      var k = lowerBound(lane, axis.pos(item))
      while k < lane.length && lane(k) != index do k += 1
      if k < lane.length then lane.remove(k)
    }

  private inline def forEachOverlap(query: LayoutItem)(inline visit: Int => Unit): Unit =
    val from = axis.pos(query)
    val to = axis.end(query)
    forEachLane(query) { lane =>
      var k = lowerBound(lane, from - longest + 1)
      while k < lane.length && axis.pos(items(lane(k))) < to do
        if axis.end(items(lane(k))) > from then visit(lane(k))
        k += 1
    }

  /** The colliding item with the lowest index. */
  def firstCollision(query: LayoutItem): js.UndefOr[LayoutItem] =
    var first = -1
    forEachOverlap(query)(index => if first < 0 || index < first then first = index)
    if first < 0 then js.undefined else items(first)

  /** The indices after `after` of the items that collide with `query`, in order. */
  def collisionsAfter(query: LayoutItem, after: Int): js.Array[Int] =
    stamp += 1
    val found = js.Array[Int]()
    forEachOverlap(query) { index =>
      if index > after && stamps(index) != stamp then
        stamps(index) = stamp
        found.push(index)
    }
    found.sort((a, b) => a - b)

  /** Where `query`, which collides with nothing, stops on its way to 0: the first position that
    * collides, so that the caller resolves it and pushes later items.
    */
  def stopPosition(query: LayoutItem): Double =
    var best = 0.0
    forEachLane(query) { lane =>
      var k = lowerBound(lane, axis.pos(query)) - 1
      while k >= 0 && axis.pos(items(lane(k))) + longest > best do
        best = math.max(best, axis.end(items(lane(k))))
        k -= 1
    }
    if best > 0 then best - 1 else 0

object LaneIndex:
  private val MaxColumns = 48
  private val MinIndexedItems = 32
  private val MaxLanesPerItem = 32
  private val MaxSafeInteger = 9007199254740991.0

  private def isSafeInteger(value: Double): Boolean = isInteger(value) && math.abs(value) <= MaxSafeInteger

  /** Whether an index covers this layout: whole, unique and not too wide. */
  def covers(layout: Layout, cols: Double): Boolean =
    layout.length >= MinIndexedItems && isInteger(cols) && cols >= 1 && cols <= MaxColumns && {
      val ids = JsSet[String]()
      var maxBottom = 0.0
      var totalH = 0.0
      layout.forall { item =>
        val isNew = !ids.has(item.i)
        ids.add(item.i)
        val isWhole = isInteger(item.x) && isInteger(item.y) && isInteger(item.w) && isInteger(item.h)
        val fits = item.x >= 0 && item.y >= 0 && item.w >= 1 && item.h >= 1 && item.w <= cols && item.x + item.w <= MaxColumns
        maxBottom = math.max(maxBottom, item.y + item.h)
        totalH += item.h
        isNew && isWhole && fits && isSafeInteger(item.y + item.h) && isSafeInteger(maxBottom + 2 * totalH)
      }
    }

  def isWorthwhile(layout: Layout, axis: Axis): Boolean =
    var lanes = 0.0
    var movable = 0
    for item <- layout do
      if !item.isStatic then movable += 1
      lanes += axis.crossSize(item)
    lanes <= MaxLanesPerItem * movable
