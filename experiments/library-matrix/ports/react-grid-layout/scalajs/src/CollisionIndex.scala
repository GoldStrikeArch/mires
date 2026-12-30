// core/interaction/DragCollisionIndex.
package gridlayout

import scala.scalajs.js

/** An item's place in the index; `order` is the one in the layout. */
final class IndexEntry(var item: LayoutItem, val order: Int):
  var index: Int = order
  var maxEnd: Double = 0

/** The items sorted along the compaction axis, with the largest end up to each of them, so that a
  * search can start behind the items that end too early.
  */
final class CollisionIndex(layout: Layout, kind: CompactType):
  private val axis = if kind == CompactType.Horizontal then Axis.Horizontal else Axis.Vertical
  private val isSorted = kind != CompactType.Free
  private val entries = js.Array[IndexEntry]()
  private val byItem = JsMap[LayoutItem, js.Array[IndexEntry]]()
  private var isSearchable = isSorted

  for order <- layout.indices do
    val item = layout(order)
    val entry = IndexEntry(item, order)
    entries.push(entry)
    val occurrences = byItem.get(item)
    if occurrences.isDefined then occurrences.get.push(entry) else byItem.set(item, js.Array(entry))
    checkCoordinates(item)
  if isSorted then sortAlongAxis()
  refresh(0, entries.length)

  private def sortAlongAxis(): Unit = entries.sort((a, b) => axis.compare(a.item, b.item))

  /** A coordinate that is not finite breaks the order binary search needs. */
  private def checkCoordinates(item: LayoutItem): Unit =
    if !item.x.isFinite || !item.y.isFinite then isSearchable = false

  /** Recomputes from `start`; past `shifted`, stops once the maxima agree. */
  private def refresh(start: Int, shifted: Int): Unit =
    var maxEnd = if start > 0 then entries(start - 1).maxEnd else Double.NegativeInfinity
    var i = start
    var agrees = false
    while !agrees && i < entries.length do
      val entry = entries(i)
      val end = axis.end(entry.item)
      if !(end <= maxEnd) then maxEnd = if end.isNaN then Infinity else end
      agrees = i > shifted && entry.maxEnd == maxEnd
      if !agrees then
        entry.maxEnd = maxEnd
        entry.index = i
        i += 1

  def replace(item: LayoutItem, copy: LayoutItem, slots: Layout): Unit =
    for occurrences <- byItem.get(item) do
      for entry <- occurrences do
        entry.item = copy
        slots(entry.order) = copy
      byItem.delete(item)
      byItem.set(copy, occurrences)

  def update(item: LayoutItem): Unit =
    checkCoordinates(item)
    if isSorted then
      for occurrences <- byItem.get(item) do
        if isSearchable then reinsert(item, occurrences)
        else
          entries.sort((a, b) => a.order - b.order)
          sortAlongAxis()
          refresh(0, entries.length)

  private def reinsert(item: LayoutItem, occurrences: js.Array[IndexEntry]): Unit =
    var start = entries.length
    var end = 0
    for i <- occurrences.length - 1 to 0 by -1 do
      val index = occurrences(i).index
      start = math.min(start, index)
      end = math.max(end, index)
      entries.remove(index)
    for entry <- occurrences do
      val slot = partitionPoint(entries.length) { mid =>
        val other = entries(mid)
        val sign = axis.compare(other.item, item)
        (if sign != 0 then sign else other.order - entry.order) < 0
      }
      entries.insert(slot, entry)
      start = math.min(start, slot)
      end = math.max(end, slot)
    refresh(start, end + occurrences.length)

  private inline def scan(item: LayoutItem)(inline visit: IndexEntry => Unit): Unit =
    val start = axis.pos(item)
    val end = axis.end(item)
    val canSkip = isSearchable && start.isFinite && !end.isNaN
    var i = if canSkip then partitionPoint(entries.length)(entries(_).maxEnd <= start) else 0
    while i < entries.length && !(isSearchable && axis.pos(entries(i).item) >= end) do
      val entry = entries(i)
      if collides(entry.item, item) then visit(entry)
      i += 1

  /** A snapshot in sorted order; later moves only repair the index. */
  def collisions(item: LayoutItem): Layout =
    val found = js.Array[LayoutItem]()
    scan(item)(entry => found.push(entry.item))
    found

  /** The first collision in the order of the layout. */
  def first(item: LayoutItem): js.UndefOr[LayoutItem] =
    var first: js.UndefOr[IndexEntry] = js.undefined
    scan(item)(entry => if first.forall(entry.order < _.order) then first = entry)
    first.map(_.item)
