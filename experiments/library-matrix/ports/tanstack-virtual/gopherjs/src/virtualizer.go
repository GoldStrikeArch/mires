package main

import (
	"math"
	"slices"

	"github.com/gopherjs/gopherjs/js"
)

type direction int

const (
	idle direction = iota
	forward
	backward
)

type align int

const (
	alignStart align = iota
	alignCenter
	alignEnd
	alignAuto
)

func (a align) String() string {
	switch a {
	case alignStart:
		return "start"
	case alignCenter:
		return "center"
	case alignEnd:
		return "end"
	}
	return "auto"
}

type scrollEventKind int

const (
	spurious scrollEventKind = iota
	readBack
	external
)

type resize struct {
	index int
	delta float64
	lane  int
}

type pendingWrite struct{ target float64 }

const none = -1

// Virtualizer is the Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the
// start.
type Virtualizer struct {
	options                   *options
	ownInitialOffset          bool
	detachedFrom              *js.Object
	seen                      bool // lastSeenOffset is set
	lastSeenOffset            float64
	scrollElement             *js.Object
	targetWindow              *js.Object
	unsubs                    []func()
	isScrolling               bool
	scrollDirection           direction
	scrollRect                *rect
	hasOffset                 bool // scrollOffset is set
	scrollOffset              float64
	measurementsCache         *measurements
	itemSizeCache             map[int]float64
	itemSizeCacheVersion      int
	builtMeasurementOptions   *measurementOptions
	builtItemSizeCacheVersion int
	pendingResizes            []*resize
	pendingMin                int // none without one
	holdOffset                float64
	reportedOverscroll        bool
	trailing                  float64
	drawnListEnd              float64
	pendingWrite              *pendingWrite
	isTouching                bool
	visible                   *visibleRange

	shouldAdjustScrollPositionOnItemSizeChange func(item *VirtualItem, delta float64, instance *Virtualizer) bool

	notifyMemo             memo[*notifyDeps, struct{}]
	measurementOptionsMemo memo[*measurementOptions, *measurementOptions]
	measurementsMemo       memo[*measurementDeps, *measurements]
	rangeMemo              memo[*rangeDeps, *visibleRange]
	indexesMemo            memo[*indexDeps, *indexList]
	itemsMemo              memo[*itemDeps, []*VirtualItem]
}

func newVirtualizer(c *config) *Virtualizer {
	v := &Virtualizer{
		options:                   mergeOptions(c),
		ownInitialOffset:          c.initialOffset != nil,
		measurementsCache:         &measurements{},
		itemSizeCache:             map[int]float64{},
		builtItemSizeCacheVersion: -1,
		pendingMin:                none,
		drawnListEnd:              math.Inf(1),
	}
	v.notifyMemo.deps = &notifyDeps{false, none, none}
	return v
}

func (v *Virtualizer) setOptions(c *config) {
	v.ownInitialOffset = c.initialOffset != nil
	v.options = mergeOptions(c)
}

func (v *Virtualizer) notify(sync bool) { v.options.onChange(v, sync) }

func (v *Virtualizer) notifyDeps(r *visibleRange) *notifyDeps {
	if r == nil {
		return &notifyDeps{v.isScrolling, none, none}
	}
	return &notifyDeps{v.isScrolling, r.startIndex, r.endIndex}
}

func (v *Virtualizer) maybeNotify() {
	v.calculateRange()
	deps := v.notifyDeps(v.visible)
	if v.notifyMemo.changed(deps) {
		v.notify(deps.isScrolling)
	}
}

func (v *Virtualizer) isIndexInRange(index int) bool { return index >= 0 && index < v.options.count }

func (v *Virtualizer) getSize() float64 {
	if !v.options.enabled {
		v.scrollRect = nil
		return 0
	}
	if v.scrollRect == nil {
		v.scrollRect = v.options.initialRect
	}
	return v.scrollRect.height
}

func (v *Virtualizer) getScrollOffset() float64 {
	if !v.options.enabled {
		v.hasOffset = false
		return 0
	}
	if !v.hasOffset {
		v.hasOffset, v.scrollOffset = true, v.options.initialOffset
	}
	return v.scrollOffset
}

func (v *Virtualizer) getMeasurementOptions() *measurementOptions {
	o := v.options
	deps := &measurementOptions{o.count, o.paddingStart, o.scrollMargin, o.getItemKey, o.enabled, o.lanes,
		o.laneAssignmentMode, o.gap}
	if v.measurementOptionsMemo.changed(deps) {
		v.pendingMin = none
		v.measurementOptionsMemo.result = &measurementOptions{deps.count, deps.paddingStart, deps.scrollMargin,
			deps.getItemKey, deps.enabled, deps.lanes, deps.laneAssignmentMode, deps.gap}
	}
	return v.measurementOptionsMemo.result
}

func (v *Virtualizer) onlyPendingResizesSinceBuild() bool {
	return v.itemSizeCacheVersion == v.builtItemSizeCacheVersion+len(v.pendingResizes)
}

func (v *Virtualizer) isBuiltWithCurrentOptions() bool {
	return v.getMeasurementOptions() == v.builtMeasurementOptions
}

func (v *Virtualizer) canShiftFromPendingResizes() bool {
	return v.options.lanes == 1 && v.isBuiltWithCurrentOptions() && v.onlyPendingResizesSinceBuild()
}

func (v *Virtualizer) keepsKeys(resizes []*resize, o *measurementOptions) bool {
	for _, r := range resizes {
		if v.measurementsCache.keys[r.index] != o.getItemKey.key(r.index) {
			return false
		}
	}
	return true
}

func (v *Virtualizer) getMeasurements() *measurements {
	deps := &measurementDeps{v.getMeasurementOptions(), v.itemSizeCacheVersion}
	if !v.measurementsMemo.changed(deps) {
		return v.measurementsMemo.result
	}
	o, resizes := deps.options, v.pendingResizes
	shift := len(resizes) > 0 && v.canShiftFromPendingResizes() && v.keepsKeys(resizes, o)
	v.builtMeasurementOptions = o
	v.builtItemSizeCacheVersion = deps.version
	v.pendingResizes = nil
	if o.enabled {
		first := max(v.pendingMin, 0)
		v.pendingMin = none
		if shift {
			v.measurementsCache = v.shiftMeasurements(resizes, o.count)
		} else {
			v.measurementsCache = v.rebuildMeasurements(o, first)
		}
	} else {
		v.measurementsCache = &measurements{}
		clear(v.itemSizeCache)
	}
	v.measurementsMemo.result = v.measurementsCache
	return v.measurementsCache
}

func (v *Virtualizer) sizeOf(index, key int) float64 {
	if size, ok := v.itemSizeCache[key]; ok {
		return size
	}
	return v.options.estimateSize(index)
}

// shiftMeasurements is for changes of sizes only: every later row moves by the resizes before it.
func (v *Virtualizer) shiftMeasurements(resizes []*resize, count int) *measurements {
	m := v.measurementsCache
	flat := m.flat
	indices := make([]int, len(resizes))
	for k, r := range resizes {
		indices[k] = r.index
	}
	slices.Sort(indices)
	indices = slices.Compact(indices)
	deltas := make([]float64, len(indices))
	for k, index := range indices {
		size := v.sizeOf(index, m.keys[index])
		deltas[k] = size - flat[index*2+1]
		flat[index*2+1] = size
	}
	shift := 0.0
	for k, index := range indices {
		shift += deltas[k]
		if shift == 0 {
			continue
		}
		end := count
		if k+1 < len(indices) {
			end = indices[k+1] + 1
		}
		for i := index + 1; i < end; i++ {
			flat[i*2] += shift
		}
	}
	kept := 0
	for _, index := range m.built {
		if index < indices[0] {
			m.built[kept] = index
			kept++
		} else {
			m.items[index] = nil
		}
	}
	return &measurements{flat, m.keys, m.items, m.built[:kept]}
}

func (v *Virtualizer) rebuildMeasurements(measured *measurementOptions, first int) *measurements {
	count, gap := measured.count, measured.gap
	previous := v.measurementsCache
	flat := previous.flat
	if len(flat) < count*2 {
		flat = make([]float64, count*2)
		copy(flat[:first*2], previous.flat)
	}
	keys, items := make([]int, count), make([]*VirtualItem, count)
	var built []int
	runningStart := measured.paddingStart + measured.scrollMargin
	if first > 0 {
		copy(keys, previous.keys)
		copy(items[:first], previous.items)
		for _, index := range previous.built {
			if index < first {
				built = append(built, index)
			}
		}
		runningStart = flat[(first-1)*2] + flat[(first-1)*2+1] + gap
	}
	for i := first; i < count; i++ {
		key := measured.getItemKey.key(i)
		keys[i] = key
		size := v.sizeOf(i, key)
		flat[i*2] = runningStart
		flat[i*2+1] = size
		runningStart += size + gap
	}
	return &measurements{flat, keys, items, built}
}

func (v *Virtualizer) calculateRange() *visibleRange {
	m := v.getMeasurements()
	outerSize := v.getSize()
	offset := v.getScrollOffset()
	lanes := v.options.lanes
	listEnd := v.getLayoutTotalSize() + v.options.scrollMargin
	trailing := v.trailing
	if v.rangeMemo.changed(&rangeDeps{m, outerSize, offset, lanes, listEnd, trailing}) {
		if len(m.items) == 0 || outerSize == 0 {
			v.visible = nil
		} else {
			maxScrollOffset := max(listEnd+trailing-outerSize, 0)
			v.visible = findRange(m, outerSize, min(offset, maxScrollOffset), lanes)
		}
		v.rangeMemo.result = v.visible
	}
	return v.rangeMemo.result
}

func (v *Virtualizer) getVirtualIndexes() *indexList {
	rendered := v.notifyDeps(v.calculateRange())
	v.notifyMemo.deps = rendered
	o, start, end := v.options, rendered.startIndex, rendered.endIndex
	if v.indexesMemo.changed(&indexDeps{o.rangeExtractor, o.overscan, o.count, start, end, o.lanes}) {
		if start == none {
			v.indexesMemo.result = &indexList{}
		} else {
			v.indexesMemo.result = &indexList{o.rangeExtractor.extract(&extent{start, end, o.overscan, o.count, o.lanes})}
		}
	}
	return v.indexesMemo.result
}

func (v *Virtualizer) getVirtualItems() []*VirtualItem {
	list := v.getVirtualIndexes()
	m, hold := v.getMeasurements(), v.holdOffset
	if v.itemsMemo.changed(&itemDeps{list, m, hold}) {
		items := make([]*VirtualItem, len(list.indexes))
		for k, index := range list.indexes {
			item := m.itemAt(index)
			if hold != 0 {
				item = &VirtualItem{item.index, item.key, item.start - hold, item.size, item.end - hold, item.lane}
			}
			items[k] = item
		}
		v.itemsMemo.result = items
	}
	return v.itemsMemo.result
}

func (v *Virtualizer) getLayoutTotalSize() float64 {
	m, o := v.getMeasurements(), v.options
	end := o.scrollMargin + o.paddingStart
	if last := len(m.items) - 1; last >= 0 {
		end = m.flat[last*2] + m.flat[last*2+1]
	}
	return max(end-o.scrollMargin+o.paddingEnd, 0)
}

func (v *Virtualizer) getTotalSize() float64 {
	total := max(v.getLayoutTotalSize()-v.holdOffset, 0)
	v.drawnListEnd = total + v.options.scrollMargin
	return total
}

// elementMaxScrollOffset is the end of the element's scroll range; not ok without an element.
func (v *Virtualizer) elementMaxScrollOffset() (offset float64, ok bool) {
	if v.scrollElement == nil {
		return 0, false
	}
	return v.scrollElement.Get("scrollHeight").Float() - v.scrollElement.Get("clientHeight").Float(), true
}

func (v *Virtualizer) getMaxScrollOffset() float64 {
	elementMax, _ := v.elementMaxScrollOffset()
	return elementMax + v.holdOffset
}

// readTrailing reads the space the element scrolls past the drawn list, such as its padding.
func (v *Virtualizer) readTrailing(elementMax float64) {
	v.trailing = max(elementMax+v.getSize()-v.drawnListEnd, 0)
}

func (v *Virtualizer) scrollToOffset(offset float64) {
	v.pendingWrite = &pendingWrite{offset}
	if v.scrollElement == nil {
		return
	}
	to := object.New()
	to.Set("top", offset-v.holdOffset)
	to.Set("behavior", js.Undefined)
	v.scrollElement.Call("scrollTo", to)
	v.seen, v.lastSeenOffset = true, v.scrollElement.Get("scrollTop").Float()
}

func (v *Virtualizer) isUnscrollable() bool {
	if v.getLayoutTotalSize()+v.options.scrollMargin-v.getSize() > 0 {
		return false
	}
	if v.drawnListEnd != max(v.getLayoutTotalSize()-v.holdOffset, 0)+v.options.scrollMargin {
		return false
	}
	elementMax, ok := v.elementMaxScrollOffset()
	return ok && elementMax <= 0.5
}

// resetUnscrollableOffset puts a list that no longer fills its element back at the top, for which
// there is no scroll event.
func (v *Virtualizer) resetUnscrollableOffset() {
	if v.scrollElement == nil || !v.options.enabled || v.reportedOverscroll {
		return
	}
	target := v.scrollOffset
	if !v.hasOffset || target <= 0 || v.holdOffset != 0 || !v.isUnscrollable() {
		return
	}
	v.scrollOffset = 0
	if w := v.pendingWrite; w != nil && math.Abs(w.target-target) < 1.01 {
		w.target = 0
	}
	v.notify(false)
}

func (v *Virtualizer) classifyScrollEvent(offset float64, isScrolling bool) scrollEventKind {
	if v.pendingWrite == nil {
		if isScrolling && v.hasOffset && offset == v.scrollOffset {
			return spurious
		}
		return external
	}
	if math.Abs(offset-v.pendingWrite.target) < 1.5 {
		return readBack
	}
	return external
}

func (v *Virtualizer) onElementRect(r *rect) {
	v.scrollRect = r
	v.maybeNotify()
}

func (v *Virtualizer) onElementOffset(elementOffset float64, isScrolling bool) {
	elementMax, ok := 0.0, false
	if isScrolling {
		elementMax, ok = v.elementMaxScrollOffset()
	}
	if ok {
		v.readTrailing(elementMax)
	}
	v.reportedOverscroll = elementOffset < 0 || ok && elementOffset > elementMax+1
	v.seen, v.lastSeenOffset = true, elementOffset
	offset := elementOffset + v.holdOffset
	switch v.classifyScrollEvent(offset, isScrolling) {
	case spurious:
		return
	case readBack:
		offset = v.pendingWrite.target
	}
	v.pendingWrite = nil
	prevOffset := v.getScrollOffset()
	if !isScrolling {
		v.scrollDirection = idle
	} else if prevOffset < offset {
		v.scrollDirection = forward
	} else if prevOffset > offset {
		v.scrollDirection = backward
	}
	v.hasOffset, v.scrollOffset = true, offset
	v.isScrolling = isScrolling
	v.maybeNotify()
}

func (v *Virtualizer) observeTouch(element *js.Object) func() {
	options := object.New()
	options.Set("capture", true)
	options.Set("passive", true)
	onTouchStart := func() { v.isTouching = true }
	onTouchEnd := func() { v.isTouching = false }
	element.Call("addEventListener", "touchstart", onTouchStart, options)
	element.Call("addEventListener", "touchend", onTouchEnd, options)
	element.Call("addEventListener", "touchcancel", onTouchEnd, options)
	return func() {
		element.Call("removeEventListener", "touchstart", onTouchStart, options)
		element.Call("removeEventListener", "touchend", onTouchEnd, options)
		element.Call("removeEventListener", "touchcancel", onTouchEnd, options)
		v.isTouching = false
	}
}

func (v *Virtualizer) cleanup() {
	for _, unsubscribe := range v.unsubs {
		unsubscribe()
	}
	v.unsubs = nil
	v.isScrolling = false
	v.scrollDirection = idle
	v.holdOffset = 0
	v.reportedOverscroll = false
	v.trailing = 0
	v.pendingWrite = nil
	if v.scrollElement != nil {
		v.detachedFrom = v.scrollElement
	}
	v.scrollElement = nil
	v.targetWindow = nil
}

func (v *Virtualizer) attach(element *js.Object) {
	window := element.Get("ownerDocument").Get("defaultView")
	v.scrollElement = element
	v.targetWindow = window
	if !v.ownInitialOffset {
		v.hasOffset, v.scrollOffset = true, element.Get("scrollTop").Float()
	} else if element == v.detachedFrom && v.hasOffset {
		offset := element.Get("scrollTop").Float()
		if v.seen && math.Abs(offset-v.lastSeenOffset) > 1 {
			v.scrollOffset = offset
		}
	}
	v.detachedFrom = nil
	v.unsubs = append(v.unsubs, observeElementRect(element, v.onElementRect))
	v.unsubs = append(v.unsubs,
		observeElementOffset(element, window, v.options.isScrollingResetDelay, v.onElementOffset))
	v.unsubs = append(v.unsubs, v.observeTouch(element))
	v.scrollToOffset(v.getScrollOffset())
	if elementMax, ok := v.elementMaxScrollOffset(); ok {
		v.readTrailing(elementMax)
	}
	v.maybeNotify()
}

func (v *Virtualizer) didMount() func() { return v.cleanup }

func (v *Virtualizer) willUpdate() {
	var element *js.Object
	if v.options.enabled {
		element = v.options.getScrollElement()
	}
	if v.scrollElement != element {
		v.cleanup()
		if element == nil {
			v.maybeNotify()
			return
		}
		v.attach(element)
	}
	v.resetUnscrollableOffset()
}

// callbackItem is the item as the caller of the predicate may see it: pending resizes make the
// cached one stale.
func (v *Virtualizer) callbackItem(index, key int, start, size float64) *VirtualItem {
	cached := v.measurementsCache.itemAt(index)
	if cached.start == start && cached.size == size {
		return cached
	}
	return &VirtualItem{index, key, start, size, start + size, cached.lane}
}

func (v *Virtualizer) resizeItem(index int, size float64) {
	if !v.isIndexInRange(index) {
		return
	}
	if !v.isBuiltWithCurrentOptions() || !v.onlyPendingResizesSinceBuild() {
		v.getMeasurements()
	}
	flat := v.measurementsCache.flat
	key := v.options.getItemKey.key(index)
	itemStart := flat[index*2]
	itemSize, measured := v.itemSizeCache[key]
	if !measured {
		itemSize = flat[index*2+1]
	}
	delta := size - itemSize
	if delta == 0 {
		if !measured {
			v.itemSizeCache[key] = size
		}
		return
	}
	offset := v.getScrollOffset()
	shouldAdjust := itemStart < offset
	if measured {
		shouldAdjust = itemStart+itemSize <= offset && v.scrollDirection != backward
	}
	if predicate := v.shouldAdjustScrollPositionOnItemSizeChange; predicate != nil {
		shouldAdjust = predicate(v.callbackItem(index, key, itemStart, itemSize), delta, v)
	}
	if v.pendingMin == none || index < v.pendingMin {
		v.pendingMin = index
	}
	v.itemSizeCache[key] = size
	v.itemSizeCacheVersion++
	v.pendingResizes = append(v.pendingResizes, &resize{index, delta, 0})
	if shouldAdjust {
		panic("moving the scroll position with a resized row is outside this port")
	}
	v.notify(false)
}

func (v *Virtualizer) getOffsetForAlignment(toOffset float64, a align, itemSize float64) float64 {
	if v.scrollElement == nil {
		return 0
	}
	size, offset := v.getSize(), v.getScrollOffset()
	if a == alignAuto {
		a = alignStart
		if toOffset >= offset+size {
			a = alignEnd
		}
	}
	switch a {
	case alignCenter:
		toOffset += (itemSize - size) / 2
	case alignEnd:
		toOffset -= size
	}
	return max(min(v.getMaxScrollOffset(), toOffset), 0)
}

func (v *Virtualizer) clampIndex(index int) int { return max(0, min(index, v.options.count-1)) }

// getAutoEdge is the edge of the viewport an item is past; not ok for an item in view or one that
// fills it.
func (v *Virtualizer) getAutoEdge(index int) (edge align, ok bool) {
	m := v.getMeasurements()
	if len(m.items) == 0 {
		return 0, false
	}
	item := m.itemAt(v.clampIndex(index))
	size, offset := v.getSize(), v.getScrollOffset()
	viewStart := offset + v.options.scrollPaddingStart
	viewEnd := offset + size - v.options.scrollPaddingEnd
	isLarger := size > 0 && item.size > viewEnd-viewStart
	switch {
	case isLarger && item.start <= viewStart && item.end >= viewEnd:
		return 0, false
	case item.end >= viewEnd:
		return alignEnd, true
	case item.start <= viewStart:
		return alignStart, true
	}
	return 0, false
}

func (v *Virtualizer) getOffsetForIndex(index int, a align) (toOffset float64, _ align, ok bool) {
	edge, past := alignStart, false
	if a == alignAuto {
		edge, past = v.getAutoEdge(index)
	}
	index = v.clampIndex(index)
	size, offset, o := v.getSize(), v.getScrollOffset(), v.options
	m := v.getMeasurements()
	if len(m.items) == 0 {
		return 0, a, false
	}
	item := m.itemAt(index)
	if a == alignAuto {
		if !past {
			return offset, a, true
		}
		a = alignStart
		if edge == alignEnd && (size <= 0 || item.size <= size-o.scrollPaddingStart-o.scrollPaddingEnd) {
			a = alignEnd
		}
	}
	if a == alignEnd && index == o.count-1 {
		maxOffset := v.getMaxScrollOffset()
		ownEnd := item.end + o.scrollPaddingEnd - size
		toOffset = min(maxOffset-o.paddingEnd+o.scrollPaddingEnd, maxOffset)
		if toOffset+o.scrollPaddingStart >= item.end {
			toOffset = ownEnd
		}
		return max(min(toOffset, maxOffset), 0), a, true
	}
	toOffset = item.start - o.scrollPaddingStart
	if a == alignEnd {
		toOffset = item.end + o.scrollPaddingEnd
	}
	return v.getOffsetForAlignment(toOffset, a, item.size), a, true
}

func (v *Virtualizer) measure() {
	v.pendingMin = none
	clear(v.itemSizeCache)
	v.itemSizeCacheVersion++
	v.notify(false)
}

// findNearestBinarySearch is the last row that starts at or before value.
func findNearestBinarySearch(flat []float64, high int, value float64) int {
	low := 0
	for low <= high {
		middle := (low + high) / 2
		current := flat[middle*2]
		if current < value {
			low = middle + 1
		} else if current > value {
			high = middle - 1
		} else {
			return middle
		}
	}
	return max(low-1, 0)
}

func findRange(m *measurements, outerSize, scrollOffset float64, lanes int) *visibleRange {
	lastIndex, flat := len(m.items)-1, m.flat
	if len(m.items) <= lanes {
		return &visibleRange{0, lastIndex}
	}
	startIndex := findNearestBinarySearch(flat, lastIndex, scrollOffset)
	endIndex, limit := startIndex, scrollOffset+outerSize
	for endIndex < lastIndex && flat[endIndex*2]+flat[endIndex*2+1] < limit {
		endIndex++
	}
	return &visibleRange{startIndex, endIndex}
}

// rectReader is a type for its method value. A closure that calls a func, inside a function that
// calls one too, gives two nested labels of one name, and Rollup 3 drops the outer one.
type rectReader struct {
	element *js.Object
	onRect  func(*rect)
}

func (r *rectReader) read() {
	width, height := r.element.Get("clientWidth").Float(), r.element.Get("clientHeight").Float()
	r.onRect(&rect{math.Floor(width + 0.5), math.Floor(height + 0.5)})
}

func observeElementRect(element *js.Object, onRect func(*rect)) func() {
	reader := &rectReader{element, onRect}
	reader.read()
	observer := js.Global.Get("ResizeObserver").New(reader.read)
	options := object.New()
	options.Set("box", "content-box")
	observer.Call("observe", element, options)
	return func() { observer.Call("unobserve", element) }
}

func observeElementOffset(element, window *js.Object, resetDelay int, onOffset func(float64, bool)) func() {
	timer := js.Undefined
	reset := func() { onOffset(element.Get("scrollTop").Float(), false) }
	handler := func() {
		offset := element.Get("scrollTop").Float()
		window.Call("clearTimeout", timer)
		timer = window.Call("setTimeout", reset, resetDelay)
		onOffset(offset, true)
	}
	options := object.New()
	options.Set("passive", true)
	element.Call("addEventListener", "scroll", handler, options)
	return func() {
		element.Call("removeEventListener", "scroll", handler)
		window.Call("clearTimeout", timer)
	}
}
