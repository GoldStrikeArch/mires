// The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start.
package virtual

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

enum Direction:
  case Idle, Forward, Backward

enum Align(val label: String):
  case Start extends Align("start")
  case Center extends Align("center")
  case End extends Align("end")
  case Auto extends Align("auto")

private enum ScrollEventKind:
  case Spurious, ReadBack, External

private final class Resize(val index: Int, val delta: Double, val lane: Int)

private final class PendingWrite(var target: Double)

private final class MeasurementOptions(
    val count: Int, val paddingStart: Double, val scrollMargin: Double, val getItemKey: Int => Int,
    val enabled: Boolean, val lanes: Int, val laneAssignmentMode: LaneAssignmentMode, val gap: Double
)

private final class MeasurementDeps(val options: MeasurementOptions, val version: Int)

private final class RangeDeps(
    val measurements: Measurements, val outerSize: Double, val scrollOffset: Double, val lanes: Int,
    val listEnd: Double, val trailing: Double
)

/** Without a range both indices are -1. */
private final class NotifyDeps(val isScrolling: Boolean, val startIndex: Int, val endIndex: Int)

private final class IndexDeps(
    val rangeExtractor: Extent => js.Array[Int], val overscan: Int, val count: Int, val startIndex: Int,
    val endIndex: Int, val lanes: Int
)

private final class ItemDeps(val indexes: js.Array[Int], val measurements: Measurements, val hold: Double)

final class Virtualizer(config: Config):
  var options = Options(config)
  private var ownInitialOffset = config.initialOffset.isDefined
  private var detachedFrom: Node | Null = null
  private var lastSeenOffset: js.UndefOr[Double] = js.undefined
  var scrollElement: Node | Null = null
  var targetWindow: Window | Null = null
  private var unsubs = ArrayBuffer.empty[() => Unit]
  var isScrolling = false
  var scrollDirection = Direction.Idle
  private var scrollRect: Rect | Null = null
  var scrollOffset: js.UndefOr[Double] = js.undefined
  private var measurementsCache = Measurements.empty
  private val itemSizeCache = mutable.HashMap.empty[Int, Double]
  private var itemSizeCacheVersion = 0
  private var builtMeasurementOptions: MeasurementOptions | Null = null
  private var builtItemSizeCacheVersion = -1
  private var pendingResizes = ArrayBuffer.empty[Resize]
  private var pendingMin: js.UndefOr[Int] = js.undefined
  private var holdOffset = 0.0
  private var reportedOverscroll = false
  private var trailing = 0.0
  private var drawnListEnd = Double.PositiveInfinity
  private var pendingWrite: PendingWrite | Null = null
  var isTouching = false
  var range: VisibleRange | Null = null
  var shouldAdjustScrollPositionOnItemSizeChange: js.UndefOr[(VirtualItem, Double, Virtualizer) => Boolean] =
    js.undefined

  private val notifyMemo = Memo[NotifyDeps, Unit](
    (a, b) => a.isScrolling == b.isScrolling && a.startIndex == b.startIndex && a.endIndex == b.endIndex,
    (),
    NotifyDeps(false, -1, -1)
  )
  private val measurementOptionsMemo = Memo[MeasurementOptions, MeasurementOptions | Null](
    (a, b) =>
      a.count == b.count && a.paddingStart == b.paddingStart && a.scrollMargin == b.scrollMargin &&
        (a.getItemKey eq b.getItemKey) && a.enabled == b.enabled && a.lanes == b.lanes &&
        (a.laneAssignmentMode eq b.laneAssignmentMode) && a.gap == b.gap,
    null
  )
  private val measurementsMemo = Memo[MeasurementDeps, Measurements](
    (a, b) => (a.options eq b.options) && a.version == b.version,
    measurementsCache
  )
  private val rangeMemo = Memo[RangeDeps, VisibleRange | Null](
    (a, b) =>
      (a.measurements eq b.measurements) && a.outerSize == b.outerSize && a.scrollOffset == b.scrollOffset &&
        a.lanes == b.lanes && a.listEnd == b.listEnd && a.trailing == b.trailing,
    null
  )
  private val indexesMemo = Memo[IndexDeps, js.Array[Int]](
    (a, b) =>
      (a.rangeExtractor eq b.rangeExtractor) && a.overscan == b.overscan && a.count == b.count &&
        a.startIndex == b.startIndex && a.endIndex == b.endIndex && a.lanes == b.lanes,
    js.Array()
  )
  private val itemsMemo = Memo[ItemDeps, js.Array[VirtualItem]](
    (a, b) => (a.indexes eq b.indexes) && (a.measurements eq b.measurements) && a.hold == b.hold,
    js.Array()
  )

  def setOptions(config: Config): Unit =
    ownInitialOffset = config.initialOffset.isDefined
    options = Options(config)

  private def notify(sync: Boolean): Unit = options.onChange(this, sync)

  private def notifyDeps(range: VisibleRange | Null): NotifyDeps =
    if range == null then NotifyDeps(isScrolling, -1, -1)
    else NotifyDeps(isScrolling, range.startIndex, range.endIndex)

  private def maybeNotify(): Unit =
    calculateRange()
    val deps = notifyDeps(range)
    if notifyMemo.changed(deps) then notify(deps.isScrolling)

  private def isIndexInRange(index: Int): Boolean = index >= 0 && index < options.count

  private def getSize(): Double =
    if !options.enabled then
      scrollRect = null
      0
    else
      val rect = if scrollRect == null then options.initialRect else scrollRect
      scrollRect = rect
      rect.height

  private def getScrollOffset(): Double =
    if !options.enabled then
      scrollOffset = js.undefined
      0
    else
      val offset = scrollOffset.getOrElse(options.initialOffset)
      scrollOffset = offset
      offset

  private def getMeasurementOptions(): MeasurementOptions =
    val options = this.options
    val deps = MeasurementOptions(options.count, options.paddingStart, options.scrollMargin, options.getItemKey,
      options.enabled, options.lanes, options.laneAssignmentMode, options.gap)
    if measurementOptionsMemo.changed(deps) then
      pendingMin = js.undefined
      measurementOptionsMemo.result = MeasurementOptions(deps.count, deps.paddingStart, deps.scrollMargin,
        deps.getItemKey, deps.enabled, deps.lanes, deps.laneAssignmentMode, deps.gap)
    measurementOptionsMemo.result.asInstanceOf[MeasurementOptions]

  private def onlyPendingResizesSinceBuild(): Boolean =
    itemSizeCacheVersion == builtItemSizeCacheVersion + pendingResizes.length

  private def isBuiltWithCurrentOptions(): Boolean = getMeasurementOptions() eq builtMeasurementOptions

  private def canShiftFromPendingResizes(): Boolean =
    options.lanes == 1 && isBuiltWithCurrentOptions() && onlyPendingResizesSinceBuild()

  private def getMeasurements(): Measurements =
    val deps = MeasurementDeps(getMeasurementOptions(), itemSizeCacheVersion)
    if measurementsMemo.changed(deps) then
      val options = deps.options
      val resizes = pendingResizes
      val shift = resizes.nonEmpty && canShiftFromPendingResizes() &&
        resizes.forall(resize => measurementsCache.keyAt(resize.index) == options.getItemKey(resize.index))
      builtMeasurementOptions = options
      builtItemSizeCacheVersion = deps.version
      pendingResizes = ArrayBuffer.empty
      if options.enabled then
        val min = pendingMin.getOrElse(0)
        pendingMin = js.undefined
        measurementsCache =
          if shift then shiftMeasurements(resizes, options.count) else rebuildMeasurements(options, min)
      else
        measurementsCache = Measurements.empty
        itemSizeCache.clear()
      measurementsMemo.result = measurementsCache
    measurementsMemo.result

  private def sizeOf(index: Int, key: Int): Double = itemSizeCache.getOrElse(key, options.estimateSize(index))

  /** Only sizes changed: every later row moves by the resizes before it. */
  private def shiftMeasurements(resizes: ArrayBuffer[Resize], count: Int): Measurements =
    val measurements = measurementsCache
    val flat = measurements.flat
    val built = measurements.built
    val indices = resizes.iterator.map(_.index).distinct.toArray.sorted
    val deltas = indices.map { index =>
      val size = sizeOf(index, measurements.keyAt(index))
      val delta = size - flat(index * 2 + 1)
      flat(index * 2 + 1) = size
      delta
    }
    var shift = 0.0
    var k = 0
    while k < indices.length do
      shift += deltas(k)
      if shift != 0 then
        val end = if k + 1 < indices.length then indices(k + 1) + 1 else count
        var i = indices(k) + 1
        while i < end do
          flat(i * 2) += shift
          i += 1
      k += 1
    val first = indices(0)
    var kept = 0
    var b = 0
    while b < built.length do
      val index = built(b)
      if index < first then
        built(kept) = index
        kept += 1
      else measurements.items(index) = measurements.keyAt(index)
      b += 1
    built.takeInPlace(kept)
    Measurements(flat, measurements.items, built)

  private def rebuildMeasurements(measured: MeasurementOptions, min: Int): Measurements =
    val count = measured.count
    val gap = measured.gap
    val getItemKey = measured.getItemKey
    val previous = measurementsCache
    var flat = previous.flat
    if flat.length < count * 2 then
      flat = new Array[Double](count * 2)
      if min > 0 then System.arraycopy(previous.flat, 0, flat, 0, min * 2)
    val items = if min == 0 then new Array[Int | VirtualItem](count) else previous.items.clone()
    var runningStart =
      if min == 0 then measured.paddingStart + measured.scrollMargin
      else flat((min - 1) * 2) + flat((min - 1) * 2 + 1) + gap
    var i = min
    while i < count do
      val key = getItemKey(i)
      items(i) = key
      val size = sizeOf(i, key)
      flat(i * 2) = runningStart
      flat(i * 2 + 1) = size
      runningStart += size + gap
      i += 1
    val built = if min == 0 then ArrayBuffer.empty[Int] else previous.built.filter(_ < min)
    Measurements(flat, items, built)

  private def calculateRange(): VisibleRange | Null =
    val measurements = getMeasurements()
    val outerSize = getSize()
    val offset = getScrollOffset()
    val lanes = options.lanes
    val listEnd = getLayoutTotalSize() + options.scrollMargin
    val trailing = this.trailing
    if rangeMemo.changed(RangeDeps(measurements, outerSize, offset, lanes, listEnd, trailing)) then
      range =
        if measurements.length == 0 || outerSize == 0 then null
        else
          val maxScrollOffset = math.max(listEnd + trailing - outerSize, 0)
          Virtualizer.findRange(measurements, outerSize, math.min(offset, maxScrollOffset), lanes)
      rangeMemo.result = range
    rangeMemo.result

  private def getVirtualIndexes(): js.Array[Int] =
    val rendered = notifyDeps(calculateRange())
    notifyMemo.deps = rendered
    val options = this.options
    val startIndex = rendered.startIndex
    val endIndex = rendered.endIndex
    if indexesMemo.changed(
        IndexDeps(options.rangeExtractor, options.overscan, options.count, startIndex, endIndex, options.lanes))
    then
      indexesMemo.result =
        if startIndex < 0 then js.Array()
        else options.rangeExtractor(Extent(startIndex, endIndex, options.overscan, options.count, options.lanes))
    indexesMemo.result

  def getVirtualItems(): js.Array[VirtualItem] =
    val indexes = getVirtualIndexes()
    val measurements = getMeasurements()
    val hold = holdOffset
    if itemsMemo.changed(ItemDeps(indexes, measurements, hold)) then
      itemsMemo.result = indexes.map { index =>
        val item = measurements.itemAt(index)
        if hold == 0 then item
        else VirtualItem(item.index, item.key, item.start - hold, item.size, item.end - hold, item.lane)
      }
    itemsMemo.result

  private def getLayoutTotalSize(): Double =
    val measurements = getMeasurements()
    val options = this.options
    val last = measurements.length - 1
    val end =
      if last < 0 then options.scrollMargin + options.paddingStart
      else measurements.flat(last * 2) + measurements.flat(last * 2 + 1)
    math.max(end - options.scrollMargin + options.paddingEnd, 0)

  def getTotalSize(): Double =
    val total = math.max(getLayoutTotalSize() - holdOffset, 0)
    drawnListEnd = total + options.scrollMargin
    total

  private def elementMaxScrollOffset(): js.UndefOr[Double] =
    val element = scrollElement
    if element == null then js.undefined else element.scrollHeight - element.clientHeight

  private def getMaxScrollOffset(): Double = elementMaxScrollOffset().getOrElse(0.0) + holdOffset

  /** Space the element scrolls past the drawn list, such as its padding. */
  private def readTrailing(elementMax: js.UndefOr[Double]): Unit =
    elementMax.foreach(max => trailing = math.max(max + getSize() - drawnListEnd, 0))

  private def scrollToOffset(offset: Double): Unit =
    pendingWrite = PendingWrite(offset)
    val element = scrollElement
    if element != null then
      element.scrollTo(literal(top = offset - holdOffset, behavior = js.undefined))
      lastSeenOffset = element.scrollTop

  private def isUnscrollable(): Boolean =
    if getLayoutTotalSize() + options.scrollMargin - getSize() > 0 then false
    else if drawnListEnd != math.max(getLayoutTotalSize() - holdOffset, 0) + options.scrollMargin then false
    else elementMaxScrollOffset().exists(_ <= 0.5)

  /** A list that no longer fills its element is back at the top, without a scroll event. */
  private def resetUnscrollableOffset(): Unit =
    if scrollElement != null && options.enabled && !reportedOverscroll then
      scrollOffset.foreach { target =>
        if target > 0 && holdOffset == 0 && isUnscrollable() then
          scrollOffset = 0.0
          val write = pendingWrite
          if write != null && math.abs(write.target - target) < 1.01 then write.target = 0
          notify(false)
      }

  private def classifyScrollEvent(offset: Double, isScrolling: Boolean): ScrollEventKind =
    val write = pendingWrite
    if write == null then
      if isScrolling && scrollOffset.exists(_ == offset) then ScrollEventKind.Spurious
      else ScrollEventKind.External
    else if math.abs(offset - write.target) < 1.5 then ScrollEventKind.ReadBack
    else ScrollEventKind.External

  private def onElementOffset(elementOffset: Double, isScrolling: Boolean): Unit =
    val elementMax = if isScrolling then elementMaxScrollOffset() else js.undefined
    readTrailing(elementMax)
    reportedOverscroll = elementOffset < 0 || elementMax.exists(elementOffset > _ + 1)
    lastSeenOffset = elementOffset
    val offset = elementOffset + holdOffset
    classifyScrollEvent(offset, isScrolling) match
      case ScrollEventKind.Spurious => ()
      case ScrollEventKind.ReadBack => adoptOffset(pendingWrite.asInstanceOf[PendingWrite].target, isScrolling)
      case ScrollEventKind.External => adoptOffset(offset, isScrolling)

  private def adoptOffset(offset: Double, isScrolling: Boolean): Unit =
    pendingWrite = null
    val prevOffset = getScrollOffset()
    if !isScrolling then scrollDirection = Direction.Idle
    else if prevOffset != offset then
      scrollDirection = if prevOffset < offset then Direction.Forward else Direction.Backward
    scrollOffset = offset
    this.isScrolling = isScrolling
    maybeNotify()

  private def observeTouch(element: Node): () => Unit =
    val options = literal(capture = true, passive = true)
    val onTouchStart: js.Function0[Unit] = () => isTouching = true
    val onTouchEnd: js.Function0[Unit] = () => isTouching = false
    element.addEventListener("touchstart", onTouchStart, options)
    element.addEventListener("touchend", onTouchEnd, options)
    element.addEventListener("touchcancel", onTouchEnd, options)
    () =>
      element.removeEventListener("touchstart", onTouchStart, options)
      element.removeEventListener("touchend", onTouchEnd, options)
      element.removeEventListener("touchcancel", onTouchEnd, options)
      isTouching = false

  private def cleanup(): Unit =
    unsubs.foreach(unsubscribe => unsubscribe())
    unsubs = ArrayBuffer.empty
    isScrolling = false
    scrollDirection = Direction.Idle
    holdOffset = 0
    reportedOverscroll = false
    trailing = 0
    pendingWrite = null
    if scrollElement != null then detachedFrom = scrollElement
    scrollElement = null
    targetWindow = null

  private def attach(element: Node): Unit =
    val window = element.ownerDocument.defaultView
    scrollElement = element
    targetWindow = window
    if !ownInitialOffset then scrollOffset = element.scrollTop
    else if (element eq detachedFrom) && scrollOffset.isDefined then
      val offset = element.scrollTop
      if lastSeenOffset.exists(seen => math.abs(offset - seen) > 1) then scrollOffset = offset
    detachedFrom = null
    unsubs += Virtualizer.observeElementRect(element, rect =>
      scrollRect = rect
      maybeNotify()
    )
    unsubs += Virtualizer.observeElementOffset(element, window, options.isScrollingResetDelay, onElementOffset)
    unsubs += observeTouch(element)
    scrollToOffset(getScrollOffset())
    readTrailing(elementMaxScrollOffset())
    maybeNotify()

  def didMount(): js.Function0[Unit] = () => cleanup()

  def willUpdate(): Unit =
    val element = if options.enabled then options.getScrollElement() else null
    if scrollElement ne element then
      cleanup()
      if element == null then maybeNotify() else attach(element)
    if element != null then resetUnscrollableOffset()

  /** The item as the caller of the predicate may see it: pending resizes make the cached one stale. */
  private def callbackItem(index: Int, key: Int, start: Double, size: Double): VirtualItem =
    val cached = measurementsCache.itemAt(index)
    if cached.start == start && cached.size == size then cached
    else VirtualItem(index, key, start, size, start + size, cached.lane)

  def resizeItem(index: Int, size: Double): Unit =
    if isIndexInRange(index) then
      if !isBuiltWithCurrentOptions() || !onlyPendingResizesSinceBuild() then getMeasurements()
      val flat = measurementsCache.flat
      val key = options.getItemKey(index)
      val itemStart = flat(index * 2)
      val itemSize = itemSizeCache.getOrElse(key, flat(index * 2 + 1))
      val delta = size - itemSize
      if delta != 0 then
        val offset = getScrollOffset()
        val shouldAdjustByDefault =
          if itemSizeCache.contains(key) then
            itemStart + itemSize <= offset && scrollDirection != Direction.Backward
          else itemStart < offset
        val shouldAdjust = shouldAdjustScrollPositionOnItemSizeChange.fold(shouldAdjustByDefault)(predicate =>
          predicate(callbackItem(index, key, itemStart, itemSize), delta, this))
        if pendingMin.forall(index < _) then pendingMin = index
        itemSizeCache(key) = size
        itemSizeCacheVersion += 1
        pendingResizes += Resize(index, delta, 0)
        if shouldAdjust then
          throw UnsupportedOperationException("moving the scroll position with a resized row is outside this port")
        notify(false)
      else if !itemSizeCache.contains(key) then itemSizeCache(key) = size

  private def getOffsetForAlignment(toOffset: Double, align: Align, itemSize: Double): Double =
    if scrollElement == null then 0
    else
      val size = getSize()
      val offset = getScrollOffset()
      val edge =
        if align != Align.Auto then align else if toOffset >= offset + size then Align.End else Align.Start
      val target = edge match
        case Align.Center => toOffset + (itemSize - size) / 2
        case Align.End    => toOffset - size
        case _            => toOffset
      math.max(math.min(getMaxScrollOffset(), target), 0)

  private def clampIndex(index: Int): Int = math.max(0, math.min(index, options.count - 1))

  /** The edge of the viewport an item is past; none for an item in view or one that fills it. */
  private def getAutoEdge(index: Int): Option[Align] =
    val measurements = getMeasurements()
    if measurements.length == 0 then None
    else
      val item = measurements.itemAt(clampIndex(index))
      val size = getSize()
      val offset = getScrollOffset()
      val viewStart = offset + options.scrollPaddingStart
      val viewEnd = offset + size - options.scrollPaddingEnd
      val isLarger = size > 0 && item.size > viewEnd - viewStart
      if isLarger && item.start <= viewStart && item.end >= viewEnd then None
      else if item.end >= viewEnd then Some(Align.End)
      else if item.start <= viewStart then Some(Align.Start)
      else None

  def getOffsetForIndex(requested: Int, align: Align): Option[(Double, Align)] =
    val autoEdge = if align == Align.Auto then getAutoEdge(requested) else None
    val index = clampIndex(requested)
    val size = getSize()
    val offset = getScrollOffset()
    val measurements = getMeasurements()
    if measurements.length == 0 then None
    else
      val item = measurements.itemAt(index)
      if align != Align.Auto then Some(offsetForEdge(index, item, align, size))
      else
        autoEdge match
          case None => Some((offset, align))
          case Some(edge) =>
            val fits = size <= 0 || item.size <= size - options.scrollPaddingStart - options.scrollPaddingEnd
            Some(offsetForEdge(index, item, if edge == Align.End && fits then Align.End else Align.Start, size))

  private def offsetForEdge(index: Int, item: VirtualItem, edge: Align, size: Double): (Double, Align) =
    val options = this.options
    if edge == Align.End && index == options.count - 1 then
      val maxOffset = getMaxScrollOffset()
      val ownEnd = item.end + options.scrollPaddingEnd - size
      val end = math.min(maxOffset - options.paddingEnd + options.scrollPaddingEnd, maxOffset)
      val toOffset = if end + options.scrollPaddingStart >= item.end then ownEnd else end
      (math.max(math.min(toOffset, maxOffset), 0), edge)
    else
      val toOffset =
        if edge == Align.End then item.end + options.scrollPaddingEnd else item.start - options.scrollPaddingStart
      (getOffsetForAlignment(toOffset, edge, item.size), edge)

  def measure(): Unit =
    pendingMin = js.undefined
    itemSizeCache.clear()
    itemSizeCacheVersion += 1
    notify(false)

object Virtualizer:
  /** The last row that starts at or before `value`. */
  private def findNearestBinarySearch(flat: Array[Double], last: Int, value: Double): Int =
    var low = 0
    var high = last
    var found = -1
    while found < 0 && low <= high do
      val middle = (low + high) >>> 1
      val current = flat(middle * 2)
      if current < value then low = middle + 1
      else if current > value then high = middle - 1
      else found = middle
    if found >= 0 then found else if low > 0 then low - 1 else 0

  private def findRange(measurements: Measurements, outerSize: Double, scrollOffset: Double, lanes: Int): VisibleRange =
    val lastIndex = measurements.length - 1
    if measurements.length <= lanes then VisibleRange(0, lastIndex)
    else
      val flat = measurements.flat
      val startIndex = findNearestBinarySearch(flat, lastIndex, scrollOffset)
      var endIndex = startIndex
      val limit = scrollOffset + outerSize
      while endIndex < lastIndex && flat(endIndex * 2) + flat(endIndex * 2 + 1) < limit do endIndex += 1
      VisibleRange(startIndex, endIndex)

  private def observeElementRect(element: Node, onRect: Rect => Unit): () => Unit =
    val read: js.Function0[Unit] = () =>
      onRect(Rect(js.Math.round(element.clientWidth), js.Math.round(element.clientHeight)))
    read()
    val observer = ResizeObserver(read)
    observer.observe(element, literal(box = "content-box"))
    () => observer.unobserve(element)

  private def observeElementOffset(
      element: Node, window: Window, resetDelay: Int, onOffset: (Double, Boolean) => Unit
  ): () => Unit =
    var timer: js.UndefOr[Int] = js.undefined
    val reset: js.Function0[Unit] = () => onOffset(element.scrollTop, false)
    val handler: js.Function0[Unit] = () =>
      val offset = element.scrollTop
      window.clearTimeout(timer)
      timer = window.setTimeout(reset, resetDelay)
      onOffset(offset, true)
    element.addEventListener("scroll", handler, literal(passive = true))
    () =>
      element.removeEventListener("scroll", handler)
      window.clearTimeout(timer)
