// core/interaction: moving an item and pushing the ones it hits.
package gridlayout

import scala.scalajs.js

private enum Outcome:
  case Moved, Overlapped, Rejected

/** How a user's moves treat other items. */
final class MoveRules(val kind: CompactType, val preventCollision: Boolean, val allowOverlap: Boolean)

/** Moves items of a working layout. Writes go to private copies, made on the first write. */
private final class DragResolver(kind: CompactType, slots: Layout):
  private val isHorizontal = kind == CompactType.Horizontal
  private val isVertical = kind == CompactType.Vertical
  private val copies = JsMap[LayoutItem, LayoutItem]()
  private var builtIndex: js.UndefOr[CollisionIndex] = js.undefined

  /** The item each copy was made from. */
  val originals = JsMap[LayoutItem, LayoutItem]()

  private def latest(item: LayoutItem): LayoutItem = copies.get(item).getOrElse(item)

  private def writable(item: LayoutItem): LayoutItem =
    if originals.has(item) then item
    else copies.get(item).getOrElse {
      val copy = item.copy()
      copies.set(item, copy)
      originals.set(copy, item)
      if builtIndex.isDefined then builtIndex.get.replace(item, copy, slots)
      else for n <- slots.indices if slots(n) eq item do slots(n) = copy
      copy
    }

  private def index(): CollisionIndex = builtIndex.getOrElse {
    val index = CollisionIndex(slots, kind)
    builtIndex = index
    index
  }

  def move(
      target: LayoutItem, x: js.UndefOr[Double], y: js.UndefOr[Double], isUserAction: Boolean, preventCollision: Boolean,
      allowOverlap: Boolean = false
  ): Outcome =
    val current = latest(target)
    if current.isFixed || (y.contains(current.y) && x.contains(current.x)) then Outcome.Moved
    else
      val item = writable(current)
      val oldX = item.x
      val oldY = item.y
      x.foreach(item.x = _)
      y.foreach(item.y = _)
      item.moved = true
      val isBuilt = builtIndex.isDefined
      if isBuilt then index().update(item)

      val collisions = index().collisions(item)
      val movesBack = kind match
        case CompactType.Vertical   => y.exists(oldY >= _)
        case CompactType.Horizontal => x.exists(oldX >= _)
        case CompactType.Free       => false
      if movesBack then collisions.reverseInPlace()
      if collisions.nonEmpty && allowOverlap then Outcome.Overlapped
      else if collisions.nonEmpty && preventCollision then
        item.x = oldX
        item.y = oldY
        item.moved = false
        index().update(item)
        Outcome.Rejected
      else
        for hit <- collisions do
          val collision = latest(hit)
          if !collision.moved then
            if collision.isStatic then pushAway(collision, item, isUserAction) else pushAway(item, collision, isUserAction)
        Outcome.Moved

  private def pushAway(collidesWith: LayoutItem, item: LayoutItem, isUserAction: Boolean): Unit =
    val preventCollision = collidesWith.isStatic
    def push(item: LayoutItem, x: Double, y: Double): Unit =
      move(item, if isHorizontal then x else js.undefined, if isVertical then y else js.undefined, false, preventCollision)
    def pushOne(): Unit = if isHorizontal || isVertical then push(item, item.x + 1, item.y + 1)
    if !isUserAction then pushOne()
    else
      // Is there room on the other side?
      val probe = LayoutItem(
        "-1",
        if isHorizontal then math.max(collidesWith.x - item.w, 0) else item.x,
        if isVertical then math.max(collidesWith.y - item.h, 0) else item.y,
        item.w,
        item.h
      )
      val hit = index().first(probe)
      if hit.isEmpty then push(item, probe.x, probe.y)
      else
        val first = hit.get
        if kind == CompactType.Free && first.y + first.h > collidesWith.y then
          val above = writable(collidesWith)
          val below = writable(item)
          above.y = below.y
          below.y = below.y + above.h
        else if isHorizontal && collidesWith.x + collidesWith.w > first.x then push(collidesWith, item.x, item.y)
        else pushOne()

private def isShallowEqual(a: LayoutItem, b: LayoutItem): Boolean =
  a.i == b.i && js.Object.is(a.x, b.x) && js.Object.is(a.y, b.y) && js.Object.is(a.w, b.w) && js.Object.is(a.h, b.h) &&
    (a.limits eq b.limits) && a.moved == b.moved && a.isStatic == b.isStatic && a.isDraggable == b.isDraggable &&
    a.isResizable == b.isResizable && js.Object.is(a.resizeHandles, b.resizeHandles) &&
    js.Object.is(a.constraints, b.constraints) && a.isBounded == b.isBounded

/** Moves an item as the user does. Shares unchanged items with `layout`, which stays as it is, and
  * returns `layout` itself when nothing changed.
  */
def moveWithoutMutation(layout: Layout, item: LayoutItem, x: Double, y: Double, rules: MoveRules): Layout =
  val entry = if layout.indexOf(item) >= 0 then item else layout.byId(item.i).getOrElse(item)
  if entry.isFixed || (entry.y == y && entry.x == x) then layout.jsSlice()
  else
    val working = layout.jsSlice()
    val resolver = DragResolver(rules.kind, working)
    val outcome = resolver.move(entry, x, y, true, rules.preventCollision, rules.allowOverlap)
    val result = outcome match
      case Outcome.Rejected   => working
      case Outcome.Overlapped => cloneLayout(working)
      case Outcome.Moved      => working.jsSlice()
    var isUnchanged = outcome == Outcome.Rejected
    for n <- result.indices; original <- resolver.originals.get(result(n)) do
      if isShallowEqual(result(n), original) then result(n) = original else isUnchanged = false
    if isUnchanged then layout else result

final class ResolvedDrag(val newLayout: Layout, val compacted: Layout, val moved: LayoutItem)

/** A horizontal drag resolves every step against the layout it started from, without the item. */
final class HorizontalDragBase private (
    oldLayout: Layout, oldItem: LayoutItem, slot: Int, cols: Double, compactor: Compactor):
  private val restCompacted =
    compactor.compact(cloneLayout(oldLayout.jsSlice(0, slot).concat(oldLayout.jsSlice(slot + 1))), cols)
  private val owned = WeakSet[Layout]()
  owned.add(oldLayout)

  def covers(layout: Layout, item: LayoutItem, compactor: Compactor, cols: Double): Boolean =
    oldItem.i == item.i && this.cols == cols && owned.has(layout) && this.compactor.isSame(compactor)

  def resolve(x: Double, y: Double, compactor: Compactor, cols: Double): ResolvedDrag =
    if x == oldItem.x && y == oldItem.y then ResolvedDrag(oldLayout, oldLayout, oldLayout(slot))
    else
      val placed = oldItem.copy(x = math.max(cols, x) + 100, y = y)
      val working = restCompacted.jsSlice()
      working.insert(slot, placed)
      val rules = MoveRules(compactor.kind, preventCollision = false, allowOverlap = false)
      val newLayout = moveWithoutMutation(working, placed, x, y, rules)
      val compacted = compactor.compact(cloneLayout(newLayout), cols)
      owned.add(compacted)
      ResolvedDrag(newLayout, compacted, newLayout(slot))

object HorizontalDragBase:
  def of(layout: Layout, item: LayoutItem, compactor: Compactor, cols: Double): js.UndefOr[HorizontalDragBase] =
    val isPlain = compactor.kind == CompactType.Horizontal && !compactor.allowOverlap && !compactor.preventCollision
    val slot = if isPlain && !item.isFixed then layout.indexOf(item) else -1
    if slot < 0 then js.undefined else HorizontalDragBase(layout, item.copy(), slot, cols, compactor)
