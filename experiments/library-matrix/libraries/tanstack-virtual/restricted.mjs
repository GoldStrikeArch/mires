// Single vertical lane, index keys and React-rendered styles, as in the matrix ports.
// The List and seeded driver below are identical to reference.mjs.
import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'

const { useLayoutEffect, useReducer, useRef, useState } = React
const { jsx, jsxs } = JsxRuntime

const defaultKey = index => index
function defaultRange({ startIndex, endIndex, count, lanes, overscan }) {
  const extra = overscan * Math.max(1, lanes)
  const first = Math.max(0, startIndex - extra)
  const last = Math.min(count - 1, endIndex + extra)
  const indexes = []
  for (let i = first; i <= last; i++) indexes.push(i)
  return indexes
}

// Compare the same fixed set of fields as the typed ports, including identities of
// measurement snapshots and option callbacks. Each call supplies a fresh record.
class Memo {
  constructor(same, result, deps) {
    this.same = same
    this.result = result
    this.deps = deps
  }

  changed(next) {
    if (this.deps && this.same(this.deps, next)) return false
    this.deps = next
    return true
  }
}

class Measurements {
  constructor(flat = new Float64Array(0), items = [], built = []) {
    this.flat = flat
    this.items = items
    this.built = built
  }

  // A slot holds its numeric key until the first read materializes the item.
  keyAt(index) {
    const slot = this.items[index]
    return typeof slot === 'number' ? slot : slot.key
  }

  itemAt(index) {
    const slot = this.items[index]
    if (typeof slot !== 'number') return slot
    const start = this.flat[2 * index]
    const size = this.flat[2 * index + 1]
    const item = { index, key: slot, start, size, end: start + size, lane: 0 }
    this.items[index] = item
    this.built.push(index)
    return item
  }
}

function firstVisible(flat, last, offset) {
  let low = 0
  let high = last
  while (low <= high) {
    const mid = Math.floor((low + high) / 2)
    const start = flat[2 * mid]
    if (start < offset) low = mid + 1
    else if (start > offset) high = mid - 1
    else return mid
  }
  return Math.max(low - 1, 0)
}

function findRange({ flat, items }, height, offset, lanes) {
  const last = items.length - 1
  if (items.length <= lanes) return { startIndex: 0, endIndex: last }
  const startIndex = firstVisible(flat, last, offset)
  let endIndex = startIndex
  const limit = offset + height
  while (endIndex < last && flat[2 * endIndex] + flat[2 * endIndex + 1] < limit) endIndex++
  return { startIndex, endIndex }
}

function observeRect(element, onRect) {
  const read = () => onRect({ width: Math.round(element.clientWidth), height: Math.round(element.clientHeight) })
  read()
  const observer = new ResizeObserver(read)
  observer.observe(element, { box: 'content-box' })
  return () => observer.unobserve(element)
}

function observeOffset(element, view, delay, onOffset) {
  let timer
  const reset = () => onOffset(element.scrollTop, false)
  const scroll = () => {
    const offset = element.scrollTop
    view.clearTimeout(timer)
    timer = view.setTimeout(reset, delay)
    onOffset(offset, true)
  }
  element.addEventListener('scroll', scroll, { passive: true })
  return () => {
    element.removeEventListener('scroll', scroll)
    view.clearTimeout(timer)
  }
}

function observeTouch(element, instance) {
  const options = { capture: true, passive: true }
  const start = () => { instance.isTouching = true }
  const end = () => { instance.isTouching = false }
  element.addEventListener('touchstart', start, options)
  element.addEventListener('touchend', end, options)
  element.addEventListener('touchcancel', end, options)
  return () => {
    element.removeEventListener('touchstart', start, options)
    element.removeEventListener('touchend', end, options)
    element.removeEventListener('touchcancel', end, options)
    instance.isTouching = false
  }
}

class Virtualizer {
  constructor(config) {
    this.setOptions(config)
    this.scrollElement = null
    this.targetWindow = null
    this.detachedFrom = null
    this.lastSeenOffset = null
    this.unsubs = []
    this.isScrolling = false
    this.isTouching = false
    this.scrollDirection = null
    this.scrollRect = null
    this.scrollOffset = null
    this.pendingWrite = null
    this.reportedOverscroll = false
    this.holdOffset = 0
    this.trailing = 0
    this.drawnListEnd = Infinity
    this.itemSizeCache = new Map()
    this.version = 0
    this.builtVersion = -1
    this.builtOptions = null
    this.pendingResizes = []
    this.pendingMin = null
    this.measurements = new Measurements()
    this.shouldAdjustScrollPositionOnItemSizeChange = null

    this.optionsMemo = new Memo((a, b) =>
      a.count === b.count && a.paddingStart === b.paddingStart && a.scrollMargin === b.scrollMargin &&
      a.getItemKey === b.getItemKey && a.enabled === b.enabled && a.lanes === b.lanes &&
      a.laneAssignmentMode === b.laneAssignmentMode && a.gap === b.gap, null)
    this.measurementsMemo = new Memo((a, b) =>
      a.options === b.options && a.version === b.version, this.measurements)
    this.rangeMemo = new Memo((a, b) =>
      a.measurements === b.measurements && a.height === b.height && a.offset === b.offset &&
      a.lanes === b.lanes && a.listEnd === b.listEnd && a.trailing === b.trailing, null)
    this.notifyMemo = new Memo((a, b) =>
      a.isScrolling === b.isScrolling && a.startIndex === b.startIndex && a.endIndex === b.endIndex,
      undefined, this.notifyDeps(null))
    this.indexesMemo = new Memo((a, b) =>
      a.rangeExtractor === b.rangeExtractor && a.overscan === b.overscan && a.count === b.count &&
      a.startIndex === b.startIndex && a.endIndex === b.endIndex && a.lanes === b.lanes, [])
    this.itemsMemo = new Memo((a, b) =>
      a.indexes === b.indexes && a.measurements === b.measurements && a.hold === b.hold, [])
  }

  setOptions(config) {
    this.ownInitialOffset = config.initialOffset != null
    this.options = {
      count: config.count,
      getScrollElement: config.getScrollElement,
      estimateSize: config.estimateSize,
      initialOffset: config.initialOffset ?? 0,
      overscan: config.overscan ?? 1,
      onChange: config.onChange ?? (() => {}),
      paddingStart: 0, paddingEnd: 0, scrollPaddingStart: 0, scrollPaddingEnd: 0,
      getItemKey: defaultKey, rangeExtractor: defaultRange, initialRect: { width: 0, height: 0 },
      scrollMargin: 0, gap: 0, lanes: 1, isScrollingResetDelay: 150, enabled: true, laneAssignmentMode: 'estimate',
    }
  }

  getSize() {
    this.scrollRect = this.options.enabled ? this.scrollRect ?? this.options.initialRect : null
    return this.scrollRect?.height ?? 0
  }

  getScrollOffset() {
    this.scrollOffset = this.options.enabled ? this.scrollOffset ?? this.options.initialOffset : null
    return this.scrollOffset ?? 0
  }

  getMeasurementOptions() {
    const { count, paddingStart, scrollMargin, getItemKey, enabled, lanes, laneAssignmentMode, gap } = this.options
    const deps = { count, paddingStart, scrollMargin, getItemKey, enabled, lanes, laneAssignmentMode, gap }
    if (this.optionsMemo.changed(deps)) {
      this.pendingMin = null
      this.optionsMemo.result = { ...deps }
    }
    return this.optionsMemo.result
  }

  onlyResizesSinceBuild() {
    return this.version === this.builtVersion + this.pendingResizes.length
  }

  getMeasurements() {
    const options = this.getMeasurementOptions()
    if (!this.measurementsMemo.changed({ options, version: this.version })) return this.measurementsMemo.result
    const resizes = this.pendingResizes
    const shift = resizes.length > 0 && this.options.lanes === 1 && this.getMeasurementOptions() === this.builtOptions &&
      this.onlyResizesSinceBuild() && resizes.every(({ index }) => this.measurements.keyAt(index) === options.getItemKey(index))
    this.builtOptions = options
    this.builtVersion = this.version
    this.pendingResizes = []
    if (options.enabled) {
      const from = this.pendingMin ?? 0
      this.pendingMin = null
      this.measurements = shift ? this.shiftMeasurements(resizes, options.count) : this.rebuildMeasurements(options, from)
    } else {
      this.measurements = new Measurements()
      this.itemSizeCache.clear()
    }
    this.measurementsMemo.result = this.measurements
    return this.measurements
  }

  sizeOf(index, key) {
    return this.itemSizeCache.get(key) ?? this.options.estimateSize(index)
  }

  rebuildMeasurements({ count, paddingStart, scrollMargin, gap, getItemKey }, from) {
    const previous = this.measurements
    let flat = previous.flat
    if (flat.length < count * 2) {
      flat = new Float64Array(count * 2)
      if (from > 0) flat.set(previous.flat.subarray(0, from * 2))
    }
    const items = from === 0 ? new Array(count) : previous.items.slice()
    let start = from === 0 ? paddingStart + scrollMargin : flat[2 * from - 2] + flat[2 * from - 1] + gap
    for (let i = from; i < count; i++) {
      const key = getItemKey(i)
      items[i] = key
      const size = this.sizeOf(i, key)
      flat[2 * i] = start
      flat[2 * i + 1] = size
      start += size + gap
    }
    return new Measurements(flat, items, from === 0 ? [] : previous.built.filter(index => index < from))
  }

  shiftMeasurements(resizes, count) {
    const { flat, items, built } = this.measurements
    const indexes = [...new Set(resizes.map(resize => resize.index))].sort((a, b) => a - b)
    // A row may have been resized several times within a single flush.
    const deltas = indexes.map(index => {
      const size = this.sizeOf(index, this.measurements.keyAt(index))
      const delta = size - flat[2 * index + 1]
      flat[2 * index + 1] = size
      return delta
    })
    let shift = 0
    for (let k = 0; k < indexes.length; k++) {
      shift += deltas[k]
      if (shift === 0) continue
      const end = k + 1 < indexes.length ? indexes[k + 1] + 1 : count
      for (let i = indexes[k] + 1; i < end; i++) flat[2 * i] += shift
    }
    let kept = 0
    for (const index of built) {
      if (index < indexes[0]) built[kept++] = index
      else items[index] = this.measurements.keyAt(index)
    }
    built.length = kept
    // A new identity invalidates range and item memos even when the buffers stay in place.
    return new Measurements(flat, items, built)
  }

  getLayoutTotalSize() {
    const { flat, items } = this.getMeasurements()
    const { paddingStart, paddingEnd, scrollMargin } = this.options
    const last = items.length - 1
    const end = last < 0 ? scrollMargin + paddingStart : flat[2 * last] + flat[2 * last + 1]
    return Math.max(0, end - scrollMargin + paddingEnd)
  }

  getTotalSize() {
    const total = Math.max(this.getLayoutTotalSize() - this.holdOffset, 0)
    this.drawnListEnd = total + this.options.scrollMargin
    return total
  }

  calculateRange() {
    const measurements = this.getMeasurements()
    const height = this.getSize()
    const offset = this.getScrollOffset()
    const { lanes, scrollMargin } = this.options
    const listEnd = this.getLayoutTotalSize() + scrollMargin
    const trailing = this.trailing
    if (this.rangeMemo.changed({ measurements, height, offset, lanes, listEnd, trailing })) {
      const max = Math.max(0, listEnd + trailing - height)
      this.rangeMemo.result = measurements.items.length === 0 || height === 0 ? null
        : findRange(measurements, height, Math.min(offset, max), lanes)
    }
    return this.rangeMemo.result
  }

  notifyDeps(range) {
    return { isScrolling: this.isScrolling, startIndex: range?.startIndex, endIndex: range?.endIndex }
  }

  maybeNotify() {
    const deps = this.notifyDeps(this.calculateRange())
    if (this.notifyMemo.changed(deps)) this.options.onChange(this, deps.isScrolling)
  }

  getVirtualIndexes() {
    const rendered = this.notifyDeps(this.calculateRange())
    this.notifyMemo.deps = rendered
    const { startIndex, endIndex } = rendered
    const { count, lanes, overscan, rangeExtractor } = this.options
    if (this.indexesMemo.changed({ rangeExtractor, overscan, count, startIndex, endIndex, lanes })) {
      this.indexesMemo.result = startIndex == null ? [] : rangeExtractor({ startIndex, endIndex, overscan, count, lanes })
    }
    return this.indexesMemo.result
  }

  getVirtualItems() {
    const indexes = this.getVirtualIndexes()
    const measurements = this.getMeasurements()
    const hold = this.holdOffset
    if (this.itemsMemo.changed({ indexes, measurements, hold })) {
      this.itemsMemo.result = indexes.map(index => {
        const item = measurements.itemAt(index)
        return hold === 0 ? item : { ...item, start: item.start - hold, end: item.end - hold }
      })
    }
    return this.itemsMemo.result
  }

  elementMaxScrollOffset() {
    const element = this.scrollElement
    return element ? element.scrollHeight - element.clientHeight : null
  }

  getMaxScrollOffset() {
    return (this.elementMaxScrollOffset() ?? 0) + this.holdOffset
  }

  readTrailing(max) {
    if (max != null) this.trailing = Math.max(max + this.getSize() - this.drawnListEnd, 0)
  }

  onElementOffset(top, scrolling) {
    const max = scrolling ? this.elementMaxScrollOffset() : null
    this.readTrailing(max)
    this.reportedOverscroll = top < 0 || (max != null && top > max + 1)
    this.lastSeenOffset = top
    let offset = top + this.holdOffset
    // Accept rounding by the element on readback of a programmatic scroll.
    if (!this.pendingWrite && scrolling && this.scrollOffset === offset) return
    if (this.pendingWrite && Math.abs(offset - this.pendingWrite.target) < 1.5) offset = this.pendingWrite.target
    this.pendingWrite = null
    const previous = this.getScrollOffset()
    if (!scrolling) this.scrollDirection = null
    else if (offset !== previous) this.scrollDirection = offset > previous ? 'forward' : 'backward'
    this.scrollOffset = offset
    this.isScrolling = scrolling
    this.maybeNotify()
  }

  cleanup() {
    for (const unsubscribe of this.unsubs) unsubscribe()
    this.unsubs = []
    this.isScrolling = false
    this.scrollDirection = null
    this.holdOffset = 0
    this.reportedOverscroll = false
    this.trailing = 0
    this.pendingWrite = null
    if (this.scrollElement) this.detachedFrom = this.scrollElement
    this.scrollElement = null
    this.targetWindow = null
  }

  attach(element) {
    this.scrollElement = element
    this.targetWindow = element.ownerDocument.defaultView
    if (!this.ownInitialOffset) {
      this.scrollOffset = element.scrollTop
    } else if (element === this.detachedFrom && this.scrollOffset != null) {
      const top = element.scrollTop
      if (this.lastSeenOffset != null && Math.abs(top - this.lastSeenOffset) > 1) this.scrollOffset = top
    }
    this.detachedFrom = null
    this.unsubs.push(observeRect(element, rect => {
      this.scrollRect = rect
      this.maybeNotify()
    }))
    this.unsubs.push(observeOffset(element, this.targetWindow, this.options.isScrollingResetDelay,
      (offset, scrolling) => this.onElementOffset(offset, scrolling)))
    this.unsubs.push(observeTouch(element, this))
    const target = this.getScrollOffset()
    this.pendingWrite = { target }
    element.scrollTo({ top: target - this.holdOffset, behavior: undefined })
    this.lastSeenOffset = element.scrollTop
    this.readTrailing(this.elementMaxScrollOffset())
    this.maybeNotify()
  }

  willUpdate() {
    const element = this.options.enabled ? this.options.getScrollElement() : null
    if (element !== this.scrollElement) {
      this.cleanup()
      if (!element) {
        this.maybeNotify()
        return
      }
      this.attach(element)
    }
    // Shrinking the list into its viewport can reset scrollTop without an event.
    const target = this.scrollOffset
    if (!element || !this.options.enabled || this.reportedOverscroll || !(target > 0) || this.holdOffset !== 0) return
    if (this.getLayoutTotalSize() + this.options.scrollMargin > this.getSize()) return
    if (this.drawnListEnd !== Math.max(0, this.getLayoutTotalSize() - this.holdOffset) + this.options.scrollMargin) return
    if (this.elementMaxScrollOffset() > 0.5) return
    this.scrollOffset = 0
    if (this.pendingWrite && Math.abs(this.pendingWrite.target - target) < 1.01) this.pendingWrite.target = 0
    this.options.onChange(this, false)
  }

  callbackItem(index, key, start, size) {
    const cached = this.measurements.itemAt(index)
    return cached.start === start && cached.size === size ? cached
      : { index, key, start, size, end: start + size, lane: cached.lane }
  }

  resizeItem(index, size) {
    if (index < 0 || index >= this.options.count) return
    if (this.getMeasurementOptions() !== this.builtOptions || !this.onlyResizesSinceBuild()) this.getMeasurements()
    const { flat } = this.measurements
    const key = this.options.getItemKey(index)
    const start = flat[2 * index]
    const oldSize = this.itemSizeCache.get(key) ?? flat[2 * index + 1]
    const delta = size - oldSize
    if (delta === 0) {
      if (!this.itemSizeCache.has(key)) this.itemSizeCache.set(key, size)
      return
    }
    const offset = this.getScrollOffset()
    const adjustByDefault = this.itemSizeCache.has(key)
      ? start + oldSize <= offset && this.scrollDirection !== 'backward'
      : start < offset
    const predicate = this.shouldAdjustScrollPositionOnItemSizeChange
    const adjust = predicate ? predicate(this.callbackItem(index, key, start, oldSize), delta, this) : adjustByDefault
    if (this.pendingMin == null || index < this.pendingMin) this.pendingMin = index
    this.itemSizeCache.set(key, size)
    this.version++
    this.pendingResizes.push({ index, delta, lane: 0 })
    if (adjust) throw new Error('Scroll compensation is outside the restricted workload')
    this.options.onChange(this, false)
  }

  clampIndex(index) {
    return Math.max(0, Math.min(index, this.options.count - 1))
  }

  getAutoEdge(index) {
    const measurements = this.getMeasurements()
    if (!measurements.items.length) return null
    const item = measurements.itemAt(this.clampIndex(index))
    const height = this.getSize()
    const offset = this.getScrollOffset()
    const first = offset + this.options.scrollPaddingStart
    const last = offset + height - this.options.scrollPaddingEnd
    if (height > 0 && item.size > last - first && item.start <= first && item.end >= last) return null
    if (item.end >= last) return 'end'
    if (item.start <= first) return 'start'
    return null
  }

  getOffsetForAlignment(target, align, itemSize) {
    if (!this.scrollElement) return 0
    const height = this.getSize()
    const offset = this.getScrollOffset()
    if (align === 'auto') align = target >= offset + height ? 'end' : 'start'
    if (align === 'center') target += (itemSize - height) / 2
    if (align === 'end') target -= height
    return Math.max(0, Math.min(this.getMaxScrollOffset(), target))
  }

  getOffsetForIndex(requested, align) {
    const edge = align === 'auto' ? this.getAutoEdge(requested) : null
    const index = this.clampIndex(requested)
    const height = this.getSize()
    const offset = this.getScrollOffset()
    const measurements = this.getMeasurements()
    if (!measurements.items.length) return undefined
    const item = measurements.itemAt(index)
    const { scrollPaddingStart, scrollPaddingEnd, count, paddingEnd } = this.options
    if (align === 'auto') {
      if (!edge) return [offset, align]
      const fits = height <= 0 || item.size <= height - scrollPaddingStart - scrollPaddingEnd
      align = edge === 'end' && fits ? 'end' : 'start'
    }
    if (align === 'end' && index === count - 1) {
      const max = this.getMaxScrollOffset()
      const end = Math.min(max - paddingEnd + scrollPaddingEnd, max)
      const target = end + scrollPaddingStart >= item.end ? item.end + scrollPaddingEnd - height : end
      return [Math.max(0, Math.min(target, max)), align]
    }
    const target = align === 'end' ? item.end + scrollPaddingEnd : item.start - scrollPaddingStart
    return [this.getOffsetForAlignment(target, align, item.size), align]
  }

  measure() {
    this.pendingMin = null
    this.itemSizeCache.clear()
    this.version++
    this.options.onChange(this, false)
  }
}

function applyDirectStyles(direct) {
  if (direct.current.enabled) throw new Error('Direct DOM updates are outside the restricted workload')
}

function useVirtualizer(config) {
  const { useFlushSync = true, directDomUpdates = false, onChange } = config
  const [, dispatch] = useReducer(count => count + 1, 0)
  const rerender = useRef(dispatch).current
  const direct = useRef({ enabled: directDomUpdates })
  direct.current.enabled = directDomUpdates
  const measuringFromRef = useRef(false)
  const resolved = {
    ...config,
    onChange(instance, sync) {
      applyDirectStyles(direct)
      if (useFlushSync && sync && !measuringFromRef.current) ReactDOM.flushSync(rerender)
      else rerender()
      onChange?.(instance, sync)
    },
  }
  const [instance] = useState(() => new Virtualizer(resolved))
  instance.setOptions(resolved)
  useLayoutEffect(() => () => instance.cleanup(), [])
  useLayoutEffect(() => {
    applyDirectStyles(direct)
    instance.willUpdate()
  })
  useLayoutEffect(() => {
    applyDirectStyles(direct)
  })
  return instance
}

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0

const ALIGN = ['start', 'center', 'end', 'auto']
const keepScroll = () => false

const List = ({ sizes, initialCount, chunk, height, overscan, handle }) => {
  const parentRef = useRef(null)
  const [count, setCount] = useState(initialCount)
  const virtualizer = useVirtualizer({
    count,
    getScrollElement: () => parentRef.current,
    estimateSize: (index) => sizes[index],
    overscan,
  })
  virtualizer.shouldAdjustScrollPositionOnItemSizeChange = keepScroll
  handle.current = virtualizer
  return jsxs('div', { className: 'app', children: [
    jsx('button', { type: 'button', onClick: () => setCount((value) => value + chunk), children: 'Load more' }),
    jsx('div', { ref: parentRef, className: 'list', style: { height: `${height}px`, width: '400px', overflow: 'auto' }, children:
      jsx('div', { style: { height: `${virtualizer.getTotalSize()}px`, width: '100%', position: 'relative' }, children:
        virtualizer.getVirtualItems().map((item) => jsx('div', {
          className: item.index % 2 ? 'odd' : 'even',
          style: { position: 'absolute', top: 0, left: 0, width: '100%', height: `${item.size}px`, transform: `translateY(${item.start}px)` },
          children: `Row ${item.index}`,
        }, item.index)) }) }),
  ] })
}

export function run(input) {
  const { count, chunk, grows, height, overscan, steps } = input
  const random = mulberry32(input.seed)
  const int = (n) => Math.floor(random() * n)
  const content = mulberry32(input.seed + input.salt)
  const sizes = Array.from({ length: count + chunk * grows }, () => 24 + Math.floor(content() * 57))
  const handle = { current: null }
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = ReactDOMClient.createRoot(host)
  const out = []
  try {
    ReactDOM.flushSync(() => root.render(jsx(List, { sizes, initialCount: count, chunk, height, overscan, handle })))
    const button = host.querySelector('button')
    const list = host.querySelector('.list')
    const virtualizer = handle.current
    let hash = 0
    let rendered = 0
    let rows = count
    const look = () => {
      const items = virtualizer.getVirtualItems()
      rendered += items.length
      for (const item of items) hash = mix(mix(mix(hash, item.index), item.start), item.size)
    }
    const scrollTo = (top) => {
      list.scrollTop = top
      list.dispatchEvent(new Event('scroll'))
      look()
    }
    look()
    if (input.detail) out.push(host.innerHTML)
    for (let step = 0; step < steps; step++) {
      const op = int(100)
      if (op < 35) {
        scrollTo(8 + int(virtualizer.getTotalSize() - height - 8))
      } else if (op < 65) {
        const direction = int(2) === 0 ? 1 : -1
        for (let tick = 4 + int(8); tick > 0; tick--) scrollTo(list.scrollTop + direction * (8 + int(120)))
      } else if (op < 85) {
        const items = virtualizer.getVirtualItems()
        const changes = 1 + int(6)
        ReactDOM.flushSync(() => {
          for (let i = 0; i < changes; i++) virtualizer.resizeItem(items[int(items.length)].index, 24 + int(120))
        })
        look()
      } else if (op < 95) {
        const [offset, align] = virtualizer.getOffsetForIndex(int(rows), ALIGN[int(4)])
        hash = mix(hash, align.length)
        scrollTo(Math.floor(offset))
      } else if (op < 98) {
        if (rows < sizes.length) {
          rows += chunk
          ReactDOM.flushSync(() => button.click())
          look()
        }
      } else {
        ReactDOM.flushSync(() => virtualizer.measure())
        look()
      }
      if (input.detail || step % 50 === 49) {
        const items = virtualizer.getVirtualItems()
        out.push([op, rows, items[0].index, items.at(-1).index, virtualizer.getTotalSize(), virtualizer.scrollOffset, list.scrollTop, hash])
      }
      if (input.detail) out.push(host.innerHTML)
    }
    out.push([rendered, hash])
    return out
  } finally {
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
  }
}
