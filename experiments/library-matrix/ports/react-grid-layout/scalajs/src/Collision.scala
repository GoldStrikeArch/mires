// core/collision, core/geometry and core/layout.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

val Infinity = Double.PositiveInfinity

def isInteger(value: Double): Boolean = value.isFinite && math.floor(value) == value

/** The sign of `a - b`; numbers that cannot be compared count as equal. */
def order(a: Double, b: Double): Int = if a < b then -1 else if a > b then 1 else 0

def collides(a: LayoutItem, b: LayoutItem): Boolean =
  a.i != b.i && !(a.x + a.w <= b.x) && !(a.x >= b.x + b.w) && !(a.y + a.h <= b.y) && !(a.y >= b.y + b.h)

/** The direction in which a layout is compacted, and the one across it. */
sealed abstract class Axis:
  def pos(item: LayoutItem): Double
  def setPos(item: LayoutItem, value: Double): Unit
  def size(item: LayoutItem): Double
  def cross(item: LayoutItem): Double
  def crossSize(item: LayoutItem): Double
  final def end(item: LayoutItem): Double = pos(item) + size(item)

  /** Sorts items along the axis. */
  final def compare(a: LayoutItem, b: LayoutItem): Int =
    if pos(a) != pos(b) then order(pos(a), pos(b)) else order(cross(a), cross(b))

object Axis:
  object Vertical extends Axis:
    def pos(item: LayoutItem): Double = item.y
    def setPos(item: LayoutItem, value: Double): Unit = item.y = value
    def size(item: LayoutItem): Double = item.h
    def cross(item: LayoutItem): Double = item.x
    def crossSize(item: LayoutItem): Double = item.w

  object Horizontal extends Axis:
    def pos(item: LayoutItem): Double = item.x
    def setPos(item: LayoutItem, value: Double): Unit = item.x = value
    def size(item: LayoutItem): Double = item.w
    def cross(item: LayoutItem): Double = item.y
    def crossSize(item: LayoutItem): Double = item.h

def bottom(layout: Layout): Double =
  var max = 0.0
  for item <- layout if item.y + item.h > max do max = item.y + item.h
  max

def statics(layout: Layout): Layout = layout.filter(_.isStatic)
def cloneLayout(layout: Layout): Layout = layout.map(_.copy())
extension (layout: Layout) def byId(id: String): js.UndefOr[LayoutItem] = layout.find(_.i == id).orUndefined

def allCollisions(layout: Layout, item: LayoutItem): Layout = layout.filter(collides(_, item))

/** The layout with a changed copy of an item, and that copy. */
def withLayoutItem(layout: Layout, id: String)(change: LayoutItem => LayoutItem): js.UndefOr[(Layout, LayoutItem)] =
  layout.byId(id).map { found =>
    val item = change(found)
    (layout.map(other => if other.i == item.i then item else other), item)
  }

/** Replaces geometry that is not a number, and `y: Infinity` by the rows below the layout. Returns
  * the layout itself when there is nothing to replace.
  */
def normalize(layout: Layout, appendAtBottom: Boolean = true): Layout =
  def finite(value: Double, fallback: Double) = if value.isFinite then value else fallback
  var output = layout
  def replace(index: Int, item: LayoutItem): Unit =
    if output eq layout then output = layout.jsSlice()
    output(index) = item
  var bottom = 0.0
  var append = false
  for index <- layout.indices do
    val item = layout(index)
    val x = finite(item.x, 0)
    val y = if item.y.isFinite || item.y == Infinity then item.y else 0.0
    val w = finite(item.w, 1)
    val h = finite(item.h, 1)
    if y == Infinity then append = true else bottom = math.max(bottom, y + h)
    if !(x == item.x && y == item.y && w == item.w && h == item.h) then replace(index, item.copy(x, y, w, h))
  if append && appendAtBottom then
    for index <- layout.indices do
      val item = output(index)
      if item.y == Infinity then
        replace(index, item.copy(y = bottom))
        bottom += item.h
  output

private def normalizeInPlace(layout: Layout, appendAtBottom: Boolean): Unit =
  val normalized = normalize(layout, appendAtBottom)
  if normalized ne layout then
    for index <- layout.indices do
      val item = layout(index)
      val from = normalized(index)
      if from ne item then
        item.x = from.x
        item.y = from.y
        item.w = from.w
        item.h = from.h

private def log2(value: Double): Double = js.Dynamic.global.Math.log2(value).asInstanceOf[Double]

/** `y + steps`, rounded as if the rows had been added one at a time. */
def advanceRows(y: Double, steps: Double): Double =
  @annotation.tailrec
  def advance(y: Double, steps: Double): Double =
    if steps <= 0 then y
    else if isInteger(y) then y + steps
    else
      val boundary = if y < 1 then 1.0 else math.pow(2, math.floor(log2(y)) + 1)
      val withinRange = math.max(0.0, math.min(steps, math.ceil(boundary - y) - 1))
      if steps - withinRange > 0 then advance(y + withinRange + 1, steps - withinRange - 1) else y + withinRange
  if isInteger(y) || !steps.isFinite then y + steps
  else if y < 0 then
    val first = math.min(steps, math.ceil(-y))
    advance(y + first, steps - first)
  else advance(y, steps)

/** The first index below `end` for which `isBefore` is false. */
inline def partitionPoint(end: Int)(inline isBefore: Int => Boolean): Int =
  var low = 0
  var high = end
  while low < high do
    val mid = (low + high) >>> 1
    if isBefore(mid) then low = mid + 1 else high = mid
  low

private final class Blocker(val item: LayoutItem, val order: Int)

/** Moves a static item down until it is free of the items before it. */
private def correctStatic(item: LayoutItem, colliders: Layout): Unit =
  val blockers = js.Array[Blocker]()
  for order <- colliders.indices do
    val other = colliders(order)
    if other.i != item.i && !(other.x + other.w <= item.x || other.x >= item.x + item.w) then
      blockers.push(Blocker(other, order))
  blockers.sort((a, b) => order(a.item.y, b.item.y))
  val active = js.Array[Blocker]()
  var next = 0
  var isSettled = false
  while !isSettled do
    while next < blockers.length && !(item.y + item.h <= blockers(next).item.y) do
      val blocker = blockers(next)
      active.insert(partitionPoint(active.length)(active(_).order < blocker.order), blocker)
      next += 1
    while active.nonEmpty && item.y >= active(0).item.y + active(0).item.h do active.shift()
    if active.isEmpty then isSettled = true
    else
      val first = active(0).item
      item.y = advanceRows(item.y, math.max(1, math.ceil(first.y + first.h - item.y)))

def correctBounds(layout: Layout, cols: Double): Layout =
  normalizeInPlace(layout, appendAtBottom = false)
  val collidesWith = statics(layout)
  for item <- layout do
    if item.x + item.w > cols then item.x = cols - item.w
    if item.x < 0 then
      item.x = 0
      item.w = cols
    if item.y == Infinity then item.y = bottom(collidesWith.filter(_.y.isFinite))
    if item.isStatic then correctStatic(item, collidesWith) else collidesWith.push(item)
  layout
