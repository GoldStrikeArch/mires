// The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start.
// The records below share field names; annotations tell them apart.
@@warning("-30")

type virtualItem = {index: int, key: int, start: float, size: float, end: float, lane: int}
type range = {startIndex: int, endIndex: int}
type extent = {startIndex: int, endIndex: int, overscan: int, count: int, lanes: int}
type rect = {width: float, height: float}
type direction = Idle | Forward | Backward
type laneAssignmentMode = Estimate | Measured
type align = | @as("start") Start | @as("center") Center | @as("end") End | @as("auto") Auto
type scrollEventKind = Spurious | ReadBack | External

// A row is its key until its item is read.
@unboxed type slot = Key(int) | Item(virtualItem)
// `flat` holds start and size of every row, `built` the indices of the rows with an item.
type measurements = {flat: Float64Array.t, items: array<slot>, built: array<int>}
type measurementOptions = {
  count: int,
  paddingStart: float,
  scrollMargin: float,
  getItemKey: int => int,
  enabled: bool,
  lanes: int,
  laneAssignmentMode: laneAssignmentMode,
  gap: float,
}
type resize = {index: int, delta: float, lane: int}
type pendingWrite = {mutable target: float}

type measurementDeps = {options: measurementOptions, version: int}
type rangeDeps = {
  measurements: measurements,
  outerSize: float,
  scrollOffset: float,
  lanes: int,
  listEnd: float,
  trailing: float,
}
type notifyDeps = {isScrolling: bool, startIndex: option<int>, endIndex: option<int>}
type indexDeps = {
  rangeExtractor: extent => array<int>,
  overscan: int,
  count: int,
  startIndex: option<int>,
  endIndex: option<int>,
  lanes: int,
}
type itemDeps = {indexes: array<int>, measurements: measurements, hold: float}

type rec t = {
  mutable options: options,
  mutable ownInitialOffset: bool,
  mutable detachedFrom: option<Dom.element>,
  mutable lastSeenOffset: option<float>,
  mutable scrollElement: option<Dom.element>,
  mutable targetWindow: option<Page.window>,
  mutable unsubs: array<unit => unit>,
  mutable isScrolling: bool,
  mutable scrollDirection: direction,
  mutable scrollRect: option<rect>,
  mutable scrollOffset: option<float>,
  mutable measurementsCache: measurements,
  itemSizeCache: Map.t<int, float>,
  mutable itemSizeCacheVersion: int,
  mutable builtMeasurementOptions: option<measurementOptions>,
  mutable builtItemSizeCacheVersion: int,
  mutable pendingResizes: array<resize>,
  mutable pendingMin: option<int>,
  mutable holdOffset: float,
  mutable reportedOverscroll: bool,
  mutable trailing: float,
  mutable drawnListEnd: float,
  mutable pendingWrite: option<pendingWrite>,
  mutable touching: bool,
  mutable range: option<range>,
  mutable shouldAdjustScrollPositionOnItemSizeChange: option<(virtualItem, float, t) => bool>,
  maybeNotifyMemo: Memo.t<notifyDeps, unit>,
  measurementOptionsMemo: Memo.t<measurementOptions, option<measurementOptions>>,
  measurementsMemo: Memo.t<measurementDeps, measurements>,
  rangeMemo: Memo.t<rangeDeps, option<range>>,
  indexesMemo: Memo.t<indexDeps, array<int>>,
  itemsMemo: Memo.t<itemDeps, array<virtualItem>>,
}
// What the caller passes on every render.
and config = {
  count: int,
  getScrollElement: unit => option<Dom.element>,
  estimateSize: int => float,
  overscan: option<int>,
  initialOffset: option<float>,
  onChange: option<(t, bool) => unit>,
}
and options = {
  count: int,
  getScrollElement: unit => option<Dom.element>,
  estimateSize: int => float,
  initialOffset: float,
  overscan: int,
  paddingStart: float,
  paddingEnd: float,
  scrollPaddingStart: float,
  scrollPaddingEnd: float,
  getItemKey: int => int,
  rangeExtractor: extent => array<int>,
  onChange: (t, bool) => unit,
  initialRect: rect,
  scrollMargin: float,
  gap: float,
  lanes: int,
  isScrollingResetDelay: int,
  enabled: bool,
  laneAssignmentMode: laneAssignmentMode,
}

@get_index external flatGet: (Float64Array.t, int) => float = ""
@set_index external flatSet: (Float64Array.t, int, float) => unit = ""

@new external emptySlots: int => array<slot> = "Array"
@send external flatCopy: (Float64Array.t, Float64Array.t) => unit = "set"
@set external setLength: (array<'a>, int) => unit = "length"

let defaultKeyExtractor = (index: int) => index

let defaultRangeExtractor = (range: extent) => {
  let overscan = range.overscan * Math.Int.max(range.lanes, 1)
  let start = Math.Int.max(range.startIndex - overscan, 0)
  let end = Math.Int.min(range.endIndex + overscan, range.count - 1)
  let indexes = []
  for index in start to end {
    indexes->Array.push(index)
  }
  indexes
}

let mergeOptions = (config: config): options => {
  count: config.count,
  getScrollElement: config.getScrollElement,
  estimateSize: config.estimateSize,
  initialOffset: config.initialOffset->Option.getOr(0.),
  overscan: config.overscan->Option.getOr(1),
  paddingStart: 0.,
  paddingEnd: 0.,
  scrollPaddingStart: 0.,
  scrollPaddingEnd: 0.,
  getItemKey: defaultKeyExtractor,
  rangeExtractor: defaultRangeExtractor,
  onChange: switch config.onChange {
  | Some(onChange) => onChange
  | None => (_, _) => ()
  },
  initialRect: {width: 0., height: 0.},
  scrollMargin: 0.,
  gap: 0.,
  lanes: 1,
  isScrollingResetDelay: 150,
  enabled: true,
  laneAssignmentMode: Estimate,
}

let setOptions = (v: t, config: config) => {
  v.ownInitialOffset = config.initialOffset !== None
  v.options = mergeOptions(config)
}

let sameNotify = (a: notifyDeps, b: notifyDeps) =>
  a.isScrolling === b.isScrolling &&
  a.startIndex === b.startIndex &&
  a.endIndex === b.endIndex

let sameOptions = (a: measurementOptions, b: measurementOptions) =>
  a.count === b.count &&
  a.paddingStart === b.paddingStart &&
  a.scrollMargin === b.scrollMargin &&
  a.getItemKey === b.getItemKey &&
  a.enabled === b.enabled &&
  a.lanes === b.lanes &&
  a.laneAssignmentMode === b.laneAssignmentMode &&
  a.gap === b.gap

let sameMeasurements = (a: measurementDeps, b: measurementDeps) =>
  a.options === b.options &&
  a.version === b.version

let sameRange = (a: rangeDeps, b: rangeDeps) =>
  a.measurements === b.measurements &&
  a.outerSize === b.outerSize &&
  a.scrollOffset === b.scrollOffset &&
  a.lanes === b.lanes &&
  a.listEnd === b.listEnd &&
  a.trailing === b.trailing

let sameIndexes = (a: indexDeps, b: indexDeps) =>
  a.rangeExtractor === b.rangeExtractor &&
  a.overscan === b.overscan &&
  a.count === b.count &&
  a.startIndex === b.startIndex &&
  a.endIndex === b.endIndex &&
  a.lanes === b.lanes

let sameItems = (a: itemDeps, b: itemDeps) =>
  a.indexes === b.indexes &&
  a.measurements === b.measurements &&
  a.hold === b.hold

let make = (config: config): t => {
  let empty = {flat: Float64Array.fromLength(0), items: [], built: []}
  {
    options: mergeOptions(config),
    ownInitialOffset: config.initialOffset !== None,
    detachedFrom: None,
    lastSeenOffset: None,
    scrollElement: None,
    targetWindow: None,
    unsubs: [],
    isScrolling: false,
    scrollDirection: Idle,
    scrollRect: None,
    scrollOffset: None,
    measurementsCache: empty,
    itemSizeCache: Map.make(),
    itemSizeCacheVersion: 0,
    builtMeasurementOptions: None,
    builtItemSizeCacheVersion: -1,
    pendingResizes: [],
    pendingMin: None,
    holdOffset: 0.,
    reportedOverscroll: false,
    trailing: 0.,
    drawnListEnd: infinity,
    pendingWrite: None,
    touching: false,
    range: None,
    shouldAdjustScrollPositionOnItemSizeChange: None,
    maybeNotifyMemo: Memo.make(
      ~same=sameNotify,
      ~deps=Null.make({isScrolling: false, startIndex: None, endIndex: None}),
      (),
    ),
    measurementOptionsMemo: Memo.make(~same=sameOptions, None),
    measurementsMemo: Memo.make(~same=sameMeasurements, empty),
    rangeMemo: Memo.make(~same=sameRange, None),
    indexesMemo: Memo.make(~same=sameIndexes, []),
    itemsMemo: Memo.make(~same=sameItems, []),
  }
}

let notify = (v: t, sync) => v.options.onChange(v, sync)

let isIndexInRange = (v: t, index) => index >= 0 && index < v.options.count

// Reads the item of a row and builds it on the first read.
let itemAt = (measurements, index) =>
  switch measurements.items->Array.getUnsafe(index) {
  | Item(item) => item
  | Key(key) =>
    let start = measurements.flat->flatGet(index * 2)
    let size = measurements.flat->flatGet(index * 2 + 1)
    let item = {index, key, start, size, end: start +. size, lane: 0}
    measurements.items->Array.setUnsafe(index, Item(item))
    measurements.built->Array.push(index)
    item
  }

let keyAt = (measurements, index) =>
  switch measurements.items->Array.getUnsafe(index) {
  | Item(item) => item.key
  | Key(key) => key
  }

let getSize = (v: t) =>
  if !v.options.enabled {
    v.scrollRect = None
    0.
  } else {
    let rect = v.scrollRect->Option.getOr(v.options.initialRect)
    v.scrollRect = Some(rect)
    rect.height
  }

let getScrollOffset = (v: t) =>
  if !v.options.enabled {
    v.scrollOffset = None
    0.
  } else {
    let offset = v.scrollOffset->Option.getOr(v.options.initialOffset)
    v.scrollOffset = Some(offset)
    offset
  }

let getMeasurementOptions = (v: t) => {
  let {
    count,
    paddingStart,
    scrollMargin,
    getItemKey,
    enabled,
    lanes,
    laneAssignmentMode,
    gap,
  } = v.options
  let deps = {
    count,
    paddingStart,
    scrollMargin,
    getItemKey,
    enabled,
    lanes,
    laneAssignmentMode,
    gap,
  }
  let memo = v.measurementOptionsMemo
  if memo->Memo.changed(deps) {
    v.pendingMin = None
    memo.result = Some({...deps, count})
  }
  memo.result->Option.getUnsafe
}

let onlyPendingResizesSinceBuild = (v: t) =>
  v.itemSizeCacheVersion === v.builtItemSizeCacheVersion + Array.length(v.pendingResizes)

let isBuiltWithCurrentOptions = (v: t) =>
  switch v.builtMeasurementOptions {
  | Some(built) => getMeasurementOptions(v) === built
  | None => false
  }

let canShiftFromPendingResizes = (v: t) =>
  v.options.lanes === 1 && isBuiltWithCurrentOptions(v) && onlyPendingResizesSinceBuild(v)

let sizeOf = (v: t, index, key) =>
  switch v.itemSizeCache->Map.get(key) {
  | Some(measured) => measured
  | None => v.options.estimateSize(index)
  }

// Only sizes changed: every later row moves by the resizes before it.
let shiftMeasurements = (v: t, resizes, count) => {
  let {flat, items, built} = v.measurementsCache
  let indices =
    resizes->Array.map(resize => resize.index)->Set.fromArray->Set.values->Array.fromIterator
  indices->Array.sort(Int.compare)
  let deltas = indices->Array.map(index => {
    let size = sizeOf(v, index, keyAt(v.measurementsCache, index))
    let delta = size -. flat->flatGet(index * 2 + 1)
    flat->flatSet(index * 2 + 1, size)
    delta
  })
  let shift = ref(0.)
  let resized = Array.length(indices)
  for k in 0 to resized - 1 {
    shift := shift.contents +. deltas->Array.getUnsafe(k)
    let by = shift.contents
    if by !== 0. {
      let end = k + 1 < resized ? indices->Array.getUnsafe(k + 1) + 1 : count
      for i in indices->Array.getUnsafe(k) + 1 to end - 1 {
        flat->flatSet(i * 2, flat->flatGet(i * 2) +. by)
      }
    }
  }
  let first = indices->Array.getUnsafe(0)
  let kept = ref(0)
  for b in 0 to Array.length(built) - 1 {
    let index = built->Array.getUnsafe(b)
    if index < first {
      built->Array.setUnsafe(kept.contents, index)
      kept := kept.contents + 1
    } else {
      items->Array.setUnsafe(index, Key(keyAt(v.measurementsCache, index)))
    }
  }
  built->setLength(kept.contents)
  {flat, items, built}
}

let rebuildMeasurements = (v: t, options: measurementOptions, min) => {
  let {count, paddingStart, scrollMargin, getItemKey, gap} = options
  let previous = v.measurementsCache
  let need = count * 2
  let flat = if TypedArray.length(previous.flat) < need {
    let next = Float64Array.fromLength(need)
    if min > 0 {
      next->flatCopy(previous.flat->TypedArray.subarray(~start=0, ~end=min * 2))
    }
    next
  } else {
    previous.flat
  }
  let items = min === 0 ? emptySlots(count) : previous.items->Array.copy
  let runningStart = ref(
    if min === 0 {
      paddingStart +. scrollMargin
    } else {
      flat->flatGet((min - 1) * 2) +. flat->flatGet((min - 1) * 2 + 1) +. gap
    },
  )
  for i in min to count - 1 {
    let key = getItemKey(i)
    items->Array.setUnsafe(i, Key(key))
    let size = sizeOf(v, i, key)
    flat->flatSet(i * 2, runningStart.contents)
    flat->flatSet(i * 2 + 1, size)
    runningStart := runningStart.contents +. size +. gap
  }
  let built = min === 0 ? [] : previous.built->Array.filter(index => index < min)
  {flat, items, built}
}

let getMeasurements = (v: t) => {
  let deps = {options: getMeasurementOptions(v), version: v.itemSizeCacheVersion}
  let memo = v.measurementsMemo
  if memo->Memo.changed(deps) {
    let {options, version} = deps
    let resizes = v.pendingResizes
    let shift =
      Array.length(resizes) > 0 &&
      canShiftFromPendingResizes(v) &&
      resizes->Array.every(({index}) =>
        keyAt(v.measurementsCache, index) === options.getItemKey(index)
      )
    v.builtMeasurementOptions = Some(options)
    v.builtItemSizeCacheVersion = version
    v.pendingResizes = []
    if options.enabled {
      let min = v.pendingMin->Option.getOr(0)
      v.pendingMin = None
      v.measurementsCache = shift
        ? shiftMeasurements(v, resizes, options.count)
        : rebuildMeasurements(v, options, min)
    } else {
      v.measurementsCache = {flat: Float64Array.fromLength(0), items: [], built: []}
      v.itemSizeCache->Map.clear
    }
    memo.result = v.measurementsCache
  }
  memo.result
}

let getLayoutTotalSize = (v: t) => {
  let {flat, items} = getMeasurements(v)
  let {scrollMargin, paddingStart, paddingEnd} = v.options
  let count = Array.length(items)
  let end = if count === 0 {
    scrollMargin +. paddingStart
  } else {
    flat->flatGet((count - 1) * 2) +. flat->flatGet((count - 1) * 2 + 1)
  }
  Math.max(end -. scrollMargin +. paddingEnd, 0.)
}

// The last row that starts at or before `value`.
let findNearestBinarySearch = (flat, high, value) => {
  let low = ref(0)
  let high = ref(high)
  let found = ref(-1)
  while found.contents < 0 && low.contents <= high.contents {
    let middle = (low.contents + high.contents) / 2
    let current = flat->flatGet(middle * 2)
    if current < value {
      low := middle + 1
    } else if current > value {
      high := middle - 1
    } else {
      found := middle
    }
  }
  if found.contents >= 0 {
    found.contents
  } else if low.contents > 0 {
    low.contents - 1
  } else {
    0
  }
}

let findRange = ({flat, items}, outerSize, scrollOffset, lanes): range => {
  let lastIndex = Array.length(items) - 1
  if Array.length(items) <= lanes {
    {startIndex: 0, endIndex: lastIndex}
  } else {
    let startIndex = findNearestBinarySearch(flat, lastIndex, scrollOffset)
    let endIndex = ref(startIndex)
    let limit = scrollOffset +. outerSize
    while (
      endIndex.contents < lastIndex &&
        flat->flatGet(endIndex.contents * 2) +. flat->flatGet(endIndex.contents * 2 + 1) < limit
    ) {
      endIndex := endIndex.contents + 1
    }
    {startIndex, endIndex: endIndex.contents}
  }
}

let calculateRange = (v: t) => {
  let measurements = getMeasurements(v)
  let outerSize = getSize(v)
  let scrollOffset = getScrollOffset(v)
  let lanes = v.options.lanes
  let listEnd = getLayoutTotalSize(v) +. v.options.scrollMargin
  let trailing = v.trailing
  let memo = v.rangeMemo
  if memo->Memo.changed({measurements, outerSize, scrollOffset, lanes, listEnd, trailing}) {
    v.range = if Array.length(measurements.items) === 0 || outerSize === 0. {
      None
    } else {
      let maxScrollOffset = Math.max(listEnd +. trailing -. outerSize, 0.)
      Some(findRange(measurements, outerSize, Math.min(scrollOffset, maxScrollOffset), lanes))
    }
    memo.result = v.range
  }
  memo.result
}

let notifyDeps = (v: t, range: option<range>): notifyDeps =>
  switch range {
  | Some({startIndex, endIndex}) => {
      isScrolling: v.isScrolling,
      startIndex: Some(startIndex),
      endIndex: Some(endIndex),
    }
  | None => {isScrolling: v.isScrolling, startIndex: None, endIndex: None}
  }

let maybeNotify = (v: t) => {
  let _ = calculateRange(v)
  let deps = notifyDeps(v, v.range)
  if v.maybeNotifyMemo->Memo.changed(deps) {
    notify(v, deps.isScrolling)
  }
}

let getVirtualIndexes = (v: t) => {
  let rendered = notifyDeps(v, calculateRange(v))
  v.maybeNotifyMemo.deps = Null.make(rendered)
  let {rangeExtractor, overscan, count, lanes} = v.options
  let {startIndex, endIndex} = rendered
  let memo = v.indexesMemo
  if memo->Memo.changed({rangeExtractor, overscan, count, startIndex, endIndex, lanes}) {
    memo.result = switch (startIndex, endIndex) {
    | (Some(startIndex), Some(endIndex)) =>
      rangeExtractor({startIndex, endIndex, overscan, count, lanes})
    | _ => []
    }
  }
  memo.result
}

let getVirtualItems = (v: t) => {
  let indexes = getVirtualIndexes(v)
  let measurements = getMeasurements(v)
  let hold = v.holdOffset
  let memo = v.itemsMemo
  if memo->Memo.changed({indexes, measurements, hold}) {
    let virtualItems = []
    for k in 0 to Array.length(indexes) - 1 {
      let item = measurements->itemAt(indexes->Array.getUnsafe(k))
      virtualItems->Array.push(
        hold === 0. ? item : {...item, start: item.start -. hold, end: item.end -. hold},
      )
    }
    memo.result = virtualItems
  }
  memo.result
}

let getTotalSize = (v: t) => {
  let total = Math.max(getLayoutTotalSize(v) -. v.holdOffset, 0.)
  v.drawnListEnd = total +. v.options.scrollMargin
  total
}

let elementMaxScrollOffset = (v: t) =>
  switch v.scrollElement {
  | Some(element) => Some(Page.scrollHeight(element) -. Page.clientHeight(element))
  | None => None
  }

let getMaxScrollOffset = (v: t) => elementMaxScrollOffset(v)->Option.getOr(0.) +. v.holdOffset

// Space the element scrolls past the drawn list, such as its padding.
let readTrailing = (v: t, elementMax) =>
  switch elementMax {
  | Some(elementMax) =>
    let trailing = elementMax +. getSize(v) -. v.drawnListEnd
    v.trailing = trailing > 0. ? trailing : 0.
  | None => ()
  }

let scrollToOffset = (v: t, offset) => {
  v.pendingWrite = Some({target: offset})
  switch v.scrollElement {
  | Some(element) =>
    element->Page.scrollTo({top: offset -. v.holdOffset, behavior: None})
    v.lastSeenOffset = Some(Page.scrollTop(element))
  | None => ()
  }
}

let isUnscrollable = (v: t) =>
  if getLayoutTotalSize(v) +. v.options.scrollMargin -. getSize(v) > 0. {
    false
  } else if (
    v.drawnListEnd !==
      Math.max(getLayoutTotalSize(v) -. v.holdOffset, 0.) +. v.options.scrollMargin
  ) {
    false
  } else {
    switch elementMaxScrollOffset(v) {
    | Some(elementMax) => elementMax <= 0.5
    | None => false
    }
  }

// A list that no longer fills its element is back at the top, without a scroll event.
let resetUnscrollableOffset = (v: t) =>
  if v.scrollElement !== None && v.options.enabled && !v.reportedOverscroll {
    switch v.scrollOffset {
    | Some(target) if target > 0. && v.holdOffset === 0. && isUnscrollable(v) =>
      v.scrollOffset = Some(0.)
      switch v.pendingWrite {
      | Some(write) if Math.abs(write.target -. target) < 1.01 => write.target = 0.
      | _ => ()
      }
      notify(v, false)
    | _ => ()
    }
  }

let classifyScrollEvent = (v: t, offset, isScrolling) =>
  switch v.pendingWrite {
  | None if isScrolling && v.scrollOffset === Some(offset) => Spurious
  | Some({target}) if Math.abs(offset -. target) < 1.5 => ReadBack
  | _ => External
  }

let onElementOffset = (v: t, elementOffset, isScrolling) => {
  let elementMax = isScrolling ? elementMaxScrollOffset(v) : None
  readTrailing(v, elementMax)
  v.reportedOverscroll =
    elementOffset < 0. ||
      switch elementMax {
      | Some(elementMax) => elementOffset > elementMax +. 1.
      | None => false
      }
  v.lastSeenOffset = Some(elementOffset)
  let offset = elementOffset +. v.holdOffset
  let kind = classifyScrollEvent(v, offset, isScrolling)
  if kind !== Spurious {
    let offset = switch v.pendingWrite {
    | Some({target}) if kind === ReadBack => target
    | _ => offset
    }
    v.pendingWrite = None
    let prevOffset = getScrollOffset(v)
    v.scrollDirection = if !isScrolling {
      Idle
    } else if prevOffset === offset {
      v.scrollDirection
    } else if prevOffset < offset {
      Forward
    } else {
      Backward
    }
    v.scrollOffset = Some(offset)
    v.isScrolling = isScrolling
    maybeNotify(v)
  }
}

let observeElementRect = (element, onRect) => {
  let read = () =>
    onRect({
      width: Math.round(Page.clientWidth(element)),
      height: Math.round(Page.clientHeight(element)),
    })
  read()
  let observer = Page.resizeObserver(read)
  observer->Page.observe(element, {box: "content-box"})
  () => observer->Page.unobserve(element)
}

let passive: Page.listenerOptions = {passive: true}

let observeElementOffset = (element, window, resetDelay, onOffset) => {
  let timer = ref(None)
  let handler = () => {
    let offset = Page.scrollTop(element)
    window->Page.clearTimeout(timer.contents)
    timer :=
      Some(window->Page.setTimeout(() => onOffset(Page.scrollTop(element), false), resetDelay))
    onOffset(offset, true)
  }
  element->Page.addEventListener("scroll", handler, passive)
  () => {
    element->Page.removeEventListener("scroll", handler)
    window->Page.clearTimeout(timer.contents)
  }
}

let touchListener: Page.listenerOptions = {capture: true, passive: true}

let observeTouch = (v: t, element) => {
  let onTouchStart = () => v.touching = true
  let onTouchEnd = () => v.touching = false
  element->Page.addEventListener("touchstart", onTouchStart, touchListener)
  element->Page.addEventListener("touchend", onTouchEnd, touchListener)
  element->Page.addEventListener("touchcancel", onTouchEnd, touchListener)
  () => {
    element->Page.removeEventListenerWith("touchstart", onTouchStart, touchListener)
    element->Page.removeEventListenerWith("touchend", onTouchEnd, touchListener)
    element->Page.removeEventListenerWith("touchcancel", onTouchEnd, touchListener)
    v.touching = false
  }
}

let cleanup = (v: t) => {
  v.unsubs->Array.forEach(unsubscribe => unsubscribe())
  v.unsubs = []
  v.isScrolling = false
  v.scrollDirection = Idle
  v.holdOffset = 0.
  v.reportedOverscroll = false
  v.trailing = 0.
  v.pendingWrite = None
  if v.scrollElement !== None {
    v.detachedFrom = v.scrollElement
  }
  v.scrollElement = None
  v.targetWindow = None
}

let attach = (v: t, element) => {
  let window = element->Page.ownerDocument->Page.defaultView
  v.scrollElement = Some(element)
  v.targetWindow = Some(window)
  if !v.ownInitialOffset {
    v.scrollOffset = Some(Page.scrollTop(element))
  } else if v.detachedFrom === Some(element) && v.scrollOffset !== None {
    let offset = Page.scrollTop(element)
    switch v.lastSeenOffset {
    | Some(seen) if Math.abs(offset -. seen) > 1. => v.scrollOffset = Some(offset)
    | _ => ()
    }
  }
  v.detachedFrom = None
  v.unsubs->Array.push(
    observeElementRect(element, rect => {
      v.scrollRect = Some(rect)
      maybeNotify(v)
    }),
  )
  v.unsubs->Array.push(
    observeElementOffset(element, window, v.options.isScrollingResetDelay, (offset, isScrolling) =>
      onElementOffset(v, offset, isScrolling)
    ),
  )
  v.unsubs->Array.push(observeTouch(v, element))
  scrollToOffset(v, getScrollOffset(v))
  readTrailing(v, elementMaxScrollOffset(v))
  maybeNotify(v)
}

let didMount = (v: t, ()) => cleanup(v)

let willUpdate = (v: t) => {
  let scrollElement = v.options.enabled ? v.options.getScrollElement() : None
  if v.scrollElement !== scrollElement {
    cleanup(v)
    switch scrollElement {
    | Some(element) => attach(v, element)
    | None => maybeNotify(v)
    }
  }
  if v.scrollElement !== None {
    resetUnscrollableOffset(v)
  }
}

// The item as the caller of the predicate may see it: pending resizes make the cached one stale.
let callbackItem = (v: t, index, key, start, size) => {
  let cached = v.measurementsCache->itemAt(index)
  if cached.start === start && cached.size === size {
    cached
  } else {
    {index, key, start, size, end: start +. size, lane: cached.lane}
  }
}

exception ScrollCompensation

let resizeItem = (v: t, index, size) =>
  if isIndexInRange(v, index) {
    if !isBuiltWithCurrentOptions(v) || !onlyPendingResizesSinceBuild(v) {
      let _ = getMeasurements(v)
    }
    let flat = v.measurementsCache.flat
    let key = v.options.getItemKey(index)
    let itemStart = flat->flatGet(index * 2)
    let itemSize = switch v.itemSizeCache->Map.get(key) {
    | Some(measured) => measured
    | None => flat->flatGet(index * 2 + 1)
    }
    let delta = size -. itemSize
    if delta !== 0. {
      let scrollOffset = getScrollOffset(v)
      let shouldAdjustByDefault = if v.itemSizeCache->Map.has(key) {
        itemStart +. itemSize <= scrollOffset && v.scrollDirection !== Backward
      } else {
        itemStart < scrollOffset
      }
      let shouldAdjust = switch v.shouldAdjustScrollPositionOnItemSizeChange {
      | Some(predicate) => predicate(callbackItem(v, index, key, itemStart, itemSize), delta, v)
      | None => shouldAdjustByDefault
      }
      switch v.pendingMin {
      | Some(min) if min <= index => ()
      | _ => v.pendingMin = Some(index)
      }
      v.itemSizeCache->Map.set(key, size)
      v.itemSizeCacheVersion = v.itemSizeCacheVersion + 1
      v.pendingResizes->Array.push({index, delta, lane: 0})
      if shouldAdjust {
        // Moving the scroll position with a resized row is outside this port.
        throw(ScrollCompensation)
      }
      notify(v, false)
    } else if !(v.itemSizeCache->Map.has(key)) {
      v.itemSizeCache->Map.set(key, size)
    }
  }

let getOffsetForAlignment = (v: t, toOffset, align, itemSize) => {
  if v.scrollElement === None {
    0.
  } else {
    let size = getSize(v)
    let scrollOffset = getScrollOffset(v)
    let align = switch align {
    | Auto => toOffset >= scrollOffset +. size ? End : Start
    | align => align
    }
    let toOffset = switch align {
    | Center => toOffset +. (itemSize -. size) /. 2.
    | End => toOffset -. size
    | _ => toOffset
    }
    Math.max(Math.min(getMaxScrollOffset(v), toOffset), 0.)
  }
}

let clampIndex = (v: t, index) => Math.Int.max(0, Math.Int.min(index, v.options.count - 1))

// The edge of the viewport an item is past; none for an item in view or one that fills it.
let getAutoEdge = (v: t, index) => {
  let measurements = getMeasurements(v)
  if Array.length(measurements.items) === 0 {
    None
  } else {
    let item = measurements->itemAt(clampIndex(v, index))
    let size = getSize(v)
    let scrollOffset = getScrollOffset(v)
    let viewStart = scrollOffset +. v.options.scrollPaddingStart
    let viewEnd = scrollOffset +. size -. v.options.scrollPaddingEnd
    let isLarger = size > 0. && item.size > viewEnd -. viewStart
    if isLarger && item.start <= viewStart && item.end >= viewEnd {
      None
    } else if item.end >= viewEnd {
      Some(End)
    } else if item.start <= viewStart {
      Some(Start)
    } else {
      None
    }
  }
}

let getOffsetForIndex = (v: t, index, align) => {
  let autoEdge = align === Auto ? getAutoEdge(v, index) : None
  let index = clampIndex(v, index)
  let size = getSize(v)
  let scrollOffset = getScrollOffset(v)
  let measurements = getMeasurements(v)
  if Array.length(measurements.items) === 0 {
    None
  } else {
    let item = measurements->itemAt(index)
    let {scrollPaddingStart, scrollPaddingEnd, paddingEnd, count} = v.options
    switch (align, autoEdge) {
    | (Auto, None) => Some((scrollOffset, align))
    | _ =>
      let align = if align === Auto {
        let fits = size <= 0. || item.size <= size -. scrollPaddingStart -. scrollPaddingEnd
        autoEdge === Some(End) && fits ? End : Start
      } else {
        align
      }
      if align === End && index === count - 1 {
        let maxOffset = getMaxScrollOffset(v)
        let ownEnd = item.end +. scrollPaddingEnd -. size
        let toOffset = Math.min(maxOffset -. paddingEnd +. scrollPaddingEnd, maxOffset)
        let toOffset = toOffset +. scrollPaddingStart >= item.end ? ownEnd : toOffset
        Some((Math.max(Math.min(toOffset, maxOffset), 0.), align))
      } else {
        let toOffset =
          align === End ? item.end +. scrollPaddingEnd : item.start -. scrollPaddingStart
        Some((getOffsetForAlignment(v, toOffset, align, item.size), align))
      }
    }
  }
}

let measure = (v: t) => {
  v.pendingMin = None
  v.itemSizeCache->Map.clear
  v.itemSizeCacheVersion = v.itemSizeCacheVersion + 1
  notify(v, false)
}
