// core/compaction/classic and core/compactors.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

/** One pass over a layout, sorted along the axis; the items are placed one after another.
  * `compareWith` has the ones placed so far, and at first the static ones in the layout's order.
  */
private final class CompactionPass(compareWith: Layout, sorted: Layout, axis: Axis, cols: Double):
  private val hasStatics = compareWith.nonEmpty
  private val firstIndices = JsMap[String, Int]()
  private val isIndexed = LaneIndex.covers(sorted, cols) && LaneIndex.isWorthwhile(sorted, axis)
  private val placed: js.UndefOr[LaneIndex] =
    if isIndexed then LaneIndex(compareWith, axis, sorted.length) else js.undefined
  private val pending: js.UndefOr[LaneIndex] =
    if isIndexed && hasStatics then LaneIndex(sorted, axis, sorted.length) else js.undefined

  for index <- sorted.indices if !firstIndices.has(sorted(index).i) do firstIndices.set(sorted(index).i, index)
  for placed <- placed; index <- compareWith.indices do placed.add(index)
  for pending <- pending; index <- sorted.indices if !sorted(index).isStatic do pending.add(index)

  private def indexOf(item: LayoutItem): Int = firstIndices.get(item.i).getOrElse(-1)

  def place(item: LayoutItem, maxY: Double): Unit =
    compactItem(item, maxY)
    compareWith.push(item)
    placed.foreach(_.add(compareWith.length - 1))

  private def compactItem(item: LayoutItem, maxY: Double): Unit =
    item.x = math.max(item.x, 0)
    item.y = math.max(item.y, 0)
    if axis eq Axis.Vertical then item.y = math.min(maxY, item.y)
    moveTowardOrigin(item, axis)
    var blocker = blockerOf(item)
    while blocker.isDefined do
      resolveCollision(item, axis.end(blocker.get), indexOf(item))
      if axis eq Axis.Horizontal then wrapOverflow(item)
      blocker = blockerOf(item)
    axis.setPos(item, math.max(axis.pos(item), 0))

  private def blockerOf(item: LayoutItem): js.UndefOr[LayoutItem] =
    if placed.isDefined then placed.get.firstCollision(item) else compareWith.find(collides(_, item)).orUndefined

  /** Puts `item` at `moveTo` after pushing the later items it would hit out of the way. Those are
    * items of the input layout, which are compacted after this one.
    */
  private def resolveCollision(item: LayoutItem, moveTo: Double, itemIndex: Int): Unit =
    val isTracked = pending.isDefined && itemIndex >= 0 && (sorted(itemIndex) eq item)
    if isTracked then pending.get.remove(itemIndex)
    axis.setPos(item, axis.pos(item) + 1)
    def visit(other: LayoutItem): Unit =
      if !other.isStatic && collides(item, other) then resolveCollision(other, moveTo + axis.size(item), indexOf(other))
    if pending.isDefined then for index <- pending.get.collisionsAfter(item, itemIndex) do visit(sorted(index))
    else
      var k = itemIndex + 1
      while k < sorted.length && (sorted(k).isStatic || hasStatics || !(sorted(k).y > item.y + item.h)) do
        visit(sorted(k))
        k += 1
    axis.setPos(item, moveTo)
    if isTracked then pending.get.add(itemIndex)

  /** Moves the item one unit at a time towards 0 until it collides. */
  private def moveTowardOrigin(item: LayoutItem, along: Axis): Unit =
    val start = along.pos(item)
    if start > 0 && blockerOf(item).isEmpty then
      along.setPos(
        item,
        if placed.isDefined then placed.get.stopPosition(item)
        else
          var steps = math.ceil(start)
          for other <- compareWith do steps = reachSteps(item, other, along, start, steps)
          start - steps
      )

  private def reachSteps(item: LayoutItem, other: LayoutItem, along: Axis, start: Double, steps: Double): Double =
    val passesBy = other.i == item.i ||
      along.cross(item) + along.crossSize(item) <= along.cross(other) ||
      along.cross(item) >= along.cross(other) + along.crossSize(other)
    if passesBy then steps
    else
      val distance = math.max(1, math.floor(start - along.end(other)) + 1)
      val position = start - distance
      val misses = distance >= steps ||
        position + along.size(item) <= along.pos(other) || position >= along.end(other)
      if misses then steps else distance

  /** Wraps an item that no longer fits its row to a later one. */
  private def wrapOverflow(item: LayoutItem): Unit =
    if item.x + item.w > cols then
      item.x = cols - item.w
      val previous = item.y
      item.y += 1
      var blocker = blockerOf(item)
      if blocker.isDefined then
        val rawStop = pushRow(item)
        val stop = if rawStop + 1 > rawStop then rawStop else Infinity
        var isStuck = false
        while !isStuck && item.y < stop && blocker.exists(hit => hit.x + hit.w + item.w > cols) do
          val next = math.min(stop, rowPast(item.y, blocker.get))
          if next > item.y then
            item.y = next
            blocker = blockerOf(item)
          else isStuck = true
      if item.y == previous then
        for hit <- blocker do
          val past = rowPast(item.y, hit)
          if past > item.y then item.y = past
      moveTowardOrigin(item, Axis.Horizontal)

  /** The last row the item can go to before it pushes a later one. */
  private def pushRow(item: LayoutItem): Double =
    val left = item.x + 1
    val right = left + item.w
    var stop = Infinity
    var barrier = Double.NegativeInfinity
    for i <- indexOf(item) + 1 until sorted.length do
      val other = sorted(i)
      if !other.isStatic then
        val from = math.max(other.y, barrier) - item.h
        if !hasStatics then barrier = math.max(barrier, other.y)
        val isInWay = !(other.i == item.i || other.x >= right || other.x + other.w <= left)
        if isInWay && other.y + other.h > math.max(from, item.y) then stop = math.min(stop, from)
    if stop == Infinity then stop
    else if !(stop > item.y) then item.y
    else advanceRows(item.y, math.max(0, math.floor(stop - item.y) - 1))

  private def rowPast(y: Double, blocker: LayoutItem): Double =
    val end = blocker.y + blocker.h
    var steps = math.max(1, math.ceil(end - y))
    while steps > 1 && steps - 1 < steps && advanceRows(y, steps - 1) >= end do steps -= 1
    val next = advanceRows(y, steps)
    if next > y then next else end

object Compactors:
  private def compactAlong(axis: Axis)(input: Layout, cols: Double): Layout =
    val layout = normalize(input)
    val fixed = statics(layout)
    var maxY = if axis eq Axis.Vertical then bottom(fixed) else 0.0
    val sorted = layout.jsSlice().sort((a, b) => axis.compare(a, b))
    val originalIndices = JsMap[LayoutItem, Int]()
    for index <- layout.indices if !originalIndices.has(layout(index)) do originalIndices.set(layout(index), index)
    val pass = CompactionPass(fixed, sorted, axis, cols)
    val out = layout.jsSlice()
    for original <- sorted do
      val item = original.copy()
      if !item.isStatic then
        pass.place(item, maxY)
        maxY = math.max(maxY, item.y + item.h)
      for index <- originalIndices.get(original) do out(index) = item
      item.moved = false
    out

  private val compactVertical: (Layout, Double) => Layout = compactAlong(Axis.Vertical)
  private val compactHorizontal: (Layout, Double) => Layout = compactAlong(Axis.Horizontal)
  private val keepPlaces: (Layout, Double) => Layout = (layout, _) => cloneLayout(normalize(layout))

  def of(kind: CompactType, allowOverlap: Boolean = false, preventCollision: Boolean = false): Compactor =
    val compact = kind match
      case CompactType.Vertical if !allowOverlap   => compactVertical
      case CompactType.Horizontal if !allowOverlap => compactHorizontal
      case _                                       => keepPlaces
    Compactor(kind, allowOverlap, preventCollision, compact)

  val Default: Compactor = of(CompactType.Vertical)
