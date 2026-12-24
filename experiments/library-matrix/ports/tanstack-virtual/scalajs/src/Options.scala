package virtual

import scala.scalajs.js

final class VirtualItem(
    val index: Int, val key: Int, val start: Double, val size: Double, val end: Double, val lane: Int
)

final class VisibleRange(val startIndex: Int, val endIndex: Int)

final class Extent(val startIndex: Int, val endIndex: Int, val overscan: Int, val count: Int, val lanes: Int)

final class Rect(val width: Double, val height: Double)

enum LaneAssignmentMode:
  case Estimate, Measured

type OnChange = (Virtualizer, Boolean) => Unit

/** What the caller passes on every render. */
final case class Config(
    count: Int,
    getScrollElement: () => Node | Null,
    estimateSize: Int => Double,
    overscan: js.UndefOr[Int] = js.undefined,
    initialOffset: js.UndefOr[Double] = js.undefined,
    onChange: js.UndefOr[OnChange] = js.undefined
)

/** The defaults of virtual-core with the caller's options. */
final class Options(config: Config):
  val count: Int = config.count
  val getScrollElement: () => Node | Null = config.getScrollElement
  val estimateSize: Int => Double = config.estimateSize
  val initialOffset: Double = config.initialOffset.getOrElse(0.0)
  val overscan: Int = config.overscan.getOrElse(1)
  val onChange: OnChange = config.onChange.getOrElse(Options.ignoreChange)
  val paddingStart = 0.0
  val paddingEnd = 0.0
  val scrollPaddingStart = 0.0
  val scrollPaddingEnd = 0.0
  val getItemKey: Int => Int = Options.defaultKeyExtractor
  val rangeExtractor: Extent => js.Array[Int] = Options.defaultRangeExtractor
  val initialRect = Rect(0, 0)
  val scrollMargin = 0.0
  val gap = 0.0
  val lanes = 1
  val isScrollingResetDelay = 150
  val enabled = true
  val laneAssignmentMode = LaneAssignmentMode.Estimate

object Options:
  // Values, not methods: the memo chain compares them by identity.
  private val ignoreChange: OnChange = (_, _) => ()
  private val defaultKeyExtractor: Int => Int = index => index
  private val defaultRangeExtractor: Extent => js.Array[Int] = range =>
    val overscan = range.overscan * math.max(range.lanes, 1)
    val start = math.max(range.startIndex - overscan, 0)
    val end = math.min(range.endIndex + overscan, range.count - 1)
    val indexes = js.Array[Int]()
    var index = start
    while index <= end do
      indexes.push(index)
      index += 1
    indexes
