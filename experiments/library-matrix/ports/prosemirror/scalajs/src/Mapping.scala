package prosemirror

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** Maps positions through changes. With `assoc` below zero, a position stays before inserted content. */
trait Mappable:
  def map(pos: Int, assoc: Int = 1): Int
  def mapResult(pos: Int, assoc: Int = 1): MapResult

/** Where a position inside a replaced range was: enough to find it again in the inverse of the map. */
final case class Recovery(range: Int, offset: Int)

/** What was deleted around a position. `side` is the side that the position was associated with. */
final case class Deletion(before: Boolean, after: Boolean, across: Boolean, side: Boolean):
  def |(other: Deletion): Deletion =
    Deletion(before || other.before, after || other.after, across || other.across, side || other.side)

object Deletion:
  val none: Deletion = Deletion(before = false, after = false, across = false, side = false)

final case class MapResult(pos: Int, deletion: Deletion, recover: Option[Recovery]):
  def deleted: Boolean = deletion.side
  def deletedBefore: Boolean = deletion.before || deletion.across
  def deletedAfter: Boolean = deletion.after || deletion.across
  def deletedAcross: Boolean = deletion.across

/** A replaced range, by its start and its sizes before and after. */
final case class ReplacedRange(start: Int, oldSize: Int, newSize: Int)

/** The ranges that a step replaced. An inverted map shares them, and swaps their sizes. */
final class StepMap(val ranges: ArraySeq[ReplacedRange], val inverted: Boolean = false) extends Mappable:
  private[prosemirror] def oldSize(range: ReplacedRange) = if inverted then range.newSize else range.oldSize
  private[prosemirror] def newSize(range: ReplacedRange) = if inverted then range.oldSize else range.newSize

  def recover(recovery: Recovery): Int =
    val before = if inverted then 0 else recovery.range
    val start = ranges(recovery.range).start + recovery.offset
    ranges.iterator.take(before).foldLeft(start)((pos, range) => pos + range.newSize - range.oldSize)

  def map(pos: Int, assoc: Int): Int = mapResult(pos, assoc).pos

  def mapResult(pos: Int, assoc: Int): MapResult =
    var diff = 0
    var i = 0
    while i < ranges.length do
      val range = ranges(i)
      val start = if inverted then range.start - diff else range.start
      if start > pos then return MapResult(pos + diff, Deletion.none, None)
      val oldSize = this.oldSize(range)
      val newSize = this.newSize(range)
      val end = start + oldSize
      if pos <= end then return mapInRange(pos, assoc, i, start, end, newSize, diff)
      diff += newSize - oldSize
      i += 1
    MapResult(pos + diff, Deletion.none, None)

  private def mapInRange(pos: Int, assoc: Int, range: Int, start: Int, end: Int, newSize: Int, diff: Int) =
    val side =
      if start == end then assoc
      else if pos == start then -1
      else if pos == end then 1
      else assoc
    val keptEdge = if assoc < 0 then start else end
    val deletion =
      if start == end then Deletion.none
      else Deletion(before = pos == end, after = pos == start, across = pos > start && pos < end, side = pos != keptEdge)
    MapResult(
      start + diff + (if side < 0 then 0 else newSize),
      deletion,
      Option.when(pos != keptEdge)(Recovery(range, pos - start))
    )

  /** Visits the ranges with their positions on both sides. */
  def foreach(visit: (oldStart: Int, oldEnd: Int, newStart: Int, newEnd: Int) => Unit): Unit =
    var diff = 0
    for range <- ranges do
      val oldStart = if inverted then range.start - diff else range.start
      val newStart = if inverted then range.start else range.start + diff
      visit(oldStart, oldStart + oldSize(range), newStart, newStart + newSize(range))
      diff += newSize(range) - oldSize(range)

  def invert: StepMap = StepMap(ranges, !inverted)

  /** One map with the effect of this one followed by `other`. */
  def compose(other: StepMap): StepMap =
    if ranges.isEmpty then other
    else if other.ranges.isEmpty then this
    else
      val first = RangeCursor(this)
      val second = RangeCursor(other)
      val result = ArraySeq.newBuilder[ReplacedRange]
      while !first.done || !second.done do result += composeRange(first, second)
      StepMap(result.result())

  /** Takes in the next range of either map, and all that touch it in the middle document. */
  private def composeRange(first: RangeCursor, second: RangeCursor): ReplacedRange =
    val startsFirst = first.fromB < second.fromA
    val start = if startsFirst then first.fromA else second.fromA - first.offset
    var deleted = 0
    var inserted = 0
    var middleEnd = 0
    if startsFirst then
      deleted = first.deleted
      inserted = first.inserted
      middleEnd = first.fromB + inserted
      first.advance()
    else
      deleted = second.deleted
      inserted = second.inserted
      middleEnd = second.fromA + deleted
      second.advance()
    var touching = true
    while touching do
      if first.fromB < second.fromA && first.fromB < middleEnd then
        val overlap = (first.fromB + first.inserted).min(middleEnd) - first.fromB
        deleted += first.deleted - overlap
        inserted += first.inserted - overlap
        middleEnd = middleEnd.max(first.fromB + first.inserted)
        first.advance()
      else if second.fromA < middleEnd then
        val overlap = (second.fromA + second.deleted).min(middleEnd) - second.fromA
        deleted += second.deleted - overlap
        inserted += second.inserted - overlap
        middleEnd = middleEnd.max(second.fromA + second.deleted)
        second.advance()
      else touching = false
    ReplacedRange(start, deleted, inserted)

object StepMap:
  val empty: StepMap = new StepMap(ArraySeq.empty)

  def of(ranges: (Int, Int, Int)*): StepMap = new StepMap(ranges.map(ReplacedRange(_, _, _)).to(ArraySeq))

/** Walks the ranges of a map with their positions in the documents before (A) and after it (B). */
private final class RangeCursor(map: StepMap):
  import RangeCursor.End

  var fromA = -1
  var fromB = -1
  var deleted = 0
  var inserted = 0
  var offset = 0
  private var i = 0
  advance()

  def done: Boolean = fromA == End

  def advance(): Unit =
    offset += inserted - deleted
    if i == map.ranges.length then
      fromA = End
      fromB = End
      inserted = 0
      deleted = 0
    else
      val range = map.ranges(i)
      i += 1
      deleted = map.oldSize(range)
      inserted = map.newSize(range)
      fromA = if map.inverted then range.start - offset else range.start
      fromB = if map.inverted then range.start else range.start + offset

private object RangeCursor:
  val End = 1000000000

/** A pipeline of step maps. A mirror records that one map undoes another: a position deleted by the first is
  * then recovered at the second.
  */
final class Mapping private (
    private var stepMaps: mutable.ArrayBuffer[StepMap],
    private var mirrors: Option[mutable.ArrayBuffer[(Int, Int)]],
    private val from: Int,
    private var to: Int,
    // False while the buffers are shared with the mapping that this is a slice of.
    private var ownData: Boolean
) extends Mappable:
  def this() = this(mutable.ArrayBuffer.empty, None, 0, 0, true)

  def maps: collection.IndexedSeq[StepMap] = stepMaps

  def slice(from: Int): Mapping = new Mapping(stepMaps, mirrors, from, stepMaps.length, false)

  def appendMap(map: StepMap, mirror: Option[Int] = None): Unit =
    if !ownData then
      stepMaps = stepMaps.clone()
      mirrors = mirrors.map(_.clone())
      ownData = true
    stepMaps += map
    to = stepMaps.length
    for mirror <- mirror do setMirror(to - 1, mirror)

  private def mirror(n: Int): Option[Int] = mirrors.flatMap(_.collectFirst {
    case (`n`, other) => other
    case (other, `n`) => other
  })

  def setMirror(n: Int, m: Int): Unit =
    if mirrors.isEmpty then mirrors = Some(mutable.ArrayBuffer.empty)
    mirrors.foreach(_ += n -> m)

  private def appendMappingInverted(mapping: Mapping): Unit =
    val totalSize = stepMaps.length + (mapping.to - mapping.from)
    for i <- (mapping.from until mapping.to).reverse do
      val mirror = mapping.mirror(i).filter(mirror => mirror > i && mirror < mapping.to)
      appendMap(mapping.maps(i).invert, mirror.map(mirror => totalSize - (mirror - mapping.from) - 1))

  def invert: Mapping =
    val inverse = Mapping()
    inverse.appendMappingInverted(this)
    inverse

  def map(pos: Int, assoc: Int): Int =
    if mirrors.isDefined then mapResult(pos, assoc).pos
    else (from until to).foldLeft(pos)((pos, i) => stepMaps(i).map(pos, assoc))

  def mapResult(pos: Int, assoc: Int): MapResult =
    var current = pos
    var deletion = Deletion.none
    var i = from
    while i < to do
      val result = stepMaps(i).mapResult(current, assoc)
      val recovered =
        for
          recovery <- result.recover
          mirror <- mirror(i)
          if mirror > i && mirror < to
        yield (mirror, stepMaps(mirror).recover(recovery))
      recovered match
        case Some((mirror, pos)) =>
          current = pos
          i = mirror + 1
        case None =>
          deletion |= result.deletion
          current = result.pos
          i += 1
    MapResult(current, deletion, None)
