package main

import (
	"slices"

	"github.com/gopherjs/gopherjs/js"
)

// react/components/GridLayout.

const defaultCols = 12

var defaultMaxRows = infinity

// The application may leave out any part of the configurations. The grid completes them with the
// defaults.
type gridConfig struct {
	cols, rowHeight, maxRows limit
	margin                   *spacing
	containerPadding         *spacing // nil for the margin
	direction                direction
	id                       identity
}

type dragConfig struct {
	enabled, bounded override
	threshold        limit
	id               identity
}

type resizeConfig struct {
	enabled override
	handles []handle
	id      identity
}

func (c *gridConfig) js() *js.Object   { return c.id.of(c) }
func (c *dragConfig) js() *js.Object   { return c.id.of(c) }
func (c *resizeConfig) js() *js.Object { return c.id.of(c) }

type gridSettings struct {
	cols, rowHeight, maxRows float64
	margin, containerPadding *spacing
	direction                direction
}

func (c *gridConfig) settings() *gridSettings {
	margin, padding := c.margin, c.containerPadding
	if margin == nil {
		margin = &spacing{x: 10, y: 10}
	}
	if padding == nil {
		padding = margin
	}
	return &gridSettings{c.cols.or(defaultCols), c.rowHeight.or(150), c.maxRows.or(defaultMaxRows), margin, padding, c.direction}
}

type dragSettings struct {
	enabled, bounded bool
	threshold        float64
}

func (c *dragConfig) settings() *dragSettings {
	return &dragSettings{c.enabled.or(true), c.bounded.or(false), c.threshold.or(3)}
}

type resizeSettings struct {
	enabled bool
	handles []handle
}

var defaultHandles = []handle{handleSE}

func (c *resizeConfig) settings() *resizeSettings {
	handles := c.handles
	if handles == nil {
		handles = defaultHandles
	}
	return &resizeSettings{c.enabled.or(true), handles}
}

// A gridGestureFunc gets the layout, the item before and after the step, and the placeholder.
type gridGestureFunc func(l *layout, before, after *layoutItem, p *placeholder, g gesture)

type layoutFunc func(l *layout)

// gridHandlers are the application's gesture callbacks.
type gridHandlers struct {
	onDragStart, onDrag, onDragStop       gridGestureFunc
	onResizeStart, onResize, onResizeStop gridGestureFunc
	id                                    identity
}

func (h *gridHandlers) js() *js.Object { return h.id.of(h) }

type gridLayoutProps struct {
	width          float64
	layout         *layout
	grid           *gridConfig
	drag           *dragConfig
	resize         *resizeConfig
	strategy       *positionStrategy
	constraints    []constraint
	compactor      *compactor // nil for the default
	autoSize       bool
	className      string
	style          *js.Object
	onLayoutChange *callback[layoutFunc]
	handlers       *gridHandlers
	children       *js.Object
}

// coreProps add the application's layout within the bounds of the grid.
type coreProps struct {
	*gridLayoutProps
	bounded *layout
}

// A settledStep is the last step of a gesture that left the layout as it was, for pointer moves within
// one cell.
type settledStep struct {
	key         string
	layout      *layout
	step        resolvedDrag
	placeholder *placeholder
}

// syncedWith is what the layout was last synchronised with.
type syncedWith struct {
	authored      *layout
	children      *js.Object
	cols, maxRows float64
	compactor     *compactor
}

func (s *settledStep) covers(key string, l *layout) bool {
	return s != nil && s.key == key && s.layout == l
}

type horizontalConfig struct {
	compactor *compactor
	cols      float64
}

func movedItem(before, after *layout, item *layoutItem) *layoutItem {
	if index := before.index(item); index >= 0 {
		return after.items[index]
	}
	return item
}

// useDragEvent is a handler that stays the same callback and runs the one of the latest render.
func useDragEvent(handler itemDragFunc) *callback[itemDragFunc] {
	latest := useLatest(handler)
	return useCallback(itemDragFunc(func(i string, at cell, g gesture) { latest.current(i, at, g) }))
}

func useResizeEvent(handler itemResizeFunc) *callback[itemResizeFunc] {
	latest := useLatest(handler)
	return useCallback(itemResizeFunc(func(i string, size gridSize, g gesture, h handle) { latest.current(i, size, g, h) }))
}

type moveFunc func(l *layout, item *layoutItem, x, y float64) *layout

var gridLayoutCore = component(renderGridLayout)

func renderGridLayout(props *coreProps) *js.Object {
	authored, propsLayout, list, handlers := props.layout, props.bounded, props.children, props.handlers
	grid := useMemo(props.grid.settings, props.grid.js())
	drag := useMemo(props.drag.settings, props.drag.js())
	resize := useMemo(props.resize.settings, props.resize.js())
	cols, rowHeight, maxRows, margin, containerPadding := grid.cols, grid.rowHeight, grid.maxRows, grid.margin, grid.containerPadding
	compactor := props.compactor
	if compactor == nil {
		compactor = defaultCompactor
	}
	usesTransforms := props.strategy.kind == positionTransform
	geometry := &geometry{cols, maxRows, rowHeight, props.width, margin, containerPadding, grid.direction}

	mounted, setMounted := useFlag()
	l, setLayout := useState(func() *layout { return synchronize(propsLayout, list, cols, maxRows, compactor) })
	activeDrag, setActiveDrag := useState(func() *placeholder { return nil })
	isResizing, setResizing := useFlag()
	oldDragItem := useRef[*layoutItem](nil)
	horizontalBase := useRef[*horizontalDragBase](nil)
	oldResizeItem := useRef[*layoutItem](nil)
	settled := useRef[*settledStep](nil)
	previousLayout := useRef(l)
	synced := useRef(syncedWith{authored, list, cols, maxRows, compactor})
	layoutMap := useMemo(func() map[string]*layoutItem { return indexByID(l) }, l.js())
	latestLayout := useLatest(l)
	latestConfig := useLatest(horizontalConfig{compactor, cols})
	previousConfig := useRef(horizontalConfig{compactor, cols})
	latestActiveDrag := useLatest(activeDrag)
	latestMap := useLatest(layoutMap)

	move := useCallback(moveFunc(func(l *layout, item *layoutItem, x, y float64) *layout {
		rules := moveRules{compactor.kind, compactor.preventCollision, compactor.allowOverlap}
		return moveWithoutMutation(l, item, x, y, rules)
	}), compactor.kind, compactor.preventCollision, compactor.allowOverlap)
	useEffect(func() {
		settled.current = nil
		if previous := previousConfig.current; cols != previous.cols || !compactor.same(previous.compactor) {
			horizontalBase.current = nil
			previousConfig.current = horizontalConfig{compactor, cols}
		}
	}, compactor.js(), cols, compactor.preventCollision, move.js())
	useEffect(func() {
		setMounted(true)
		if !equalLayout(l, propsLayout) {
			props.onLayoutChange.call(l)
		}
	})
	useEffect(func() {
		if activeDrag != nil {
			return
		}
		previous := synced.current
		layoutChanged := !equalLayout(authored, previous.authored)
		boundsChanged := cols != previous.cols || maxRows != previous.maxRows
		childrenChanged := !sameChildren(list, previous.children)
		if layoutChanged || boundsChanged || childrenChanged || !compactor.same(previous.compactor) {
			base := l
			if layoutChanged {
				base = propsLayout
			} else if boundsChanged {
				base = rebound(l, propsLayout, list, cols, maxRows)
			}
			if next := synchronize(base, list, cols, maxRows, compactor); !equalLayout(next, l) {
				setLayout.to(next)
			}
		}
		synced.current = syncedWith{authored, list, cols, maxRows, compactor}
	}, propsLayout.js(), list, cols, maxRows, compactor.js(), activeDrag.js(), l.js())
	notifyLayoutChange := useCallback(layoutFunc(func(next *layout) {
		if !sameLayout(next, previousLayout.current) {
			previousLayout.current = next
			props.onLayoutChange.call(next)
		}
	}), props.onLayoutChange.js())
	useEffect(func() {
		if activeDrag == nil {
			notifyLayoutChange.call(l)
		}
	}, l.js(), activeDrag.js(), notifyLayoutChange.js())
	containerHeight := useMemo(func() string {
		rows := bottom(l.items)
		return px(rows*rowHeight + (rows-1)*margin.y + containerPadding.y*2)
	}, l.js(), rowHeight, margin.js(), containerPadding.js())

	commitGesture := func(step *settledStep, currentLayout *layout) {
		settled.current = nil
		if samePositions(step.step.compacted, currentLayout) {
			isUnchanged := latestActiveDrag.current != nil && latestActiveDrag.current.same(step.placeholder)
			settled.current = step
			step.layout = step.step.compacted
			if isUnchanged {
				step.layout = currentLayout
				return
			}
		}
		latestActiveDrag.current = step.placeholder
		latestLayout.current = step.step.compacted
		setLayout.to(step.step.compacted)
		setActiveDrag.to(step.placeholder)
	}
	itemOf := func(currentLayout *layout, i string) *layoutItem {
		if currentLayout == l {
			return latestMap.current[i]
		}
		return currentLayout.find(i)
	}
	finishGesture := func(compacted *layout) {
		settled.current = nil
		latestActiveDrag.current = nil
		setActiveDrag.to(nil)
		setLayout.to(compacted)
		notifyLayoutChange.call(compacted)
	}

	onDragStart := useCallback(itemDragFunc(func(i string, _ cell, g gesture) {
		item := latestMap.current[i]
		if item == nil {
			return
		}
		config := latestConfig.current
		base := newHorizontalDragBase(latestLayout.current, item, config.compactor, config.cols)
		settled.current = nil
		oldDragItem.current = item.clone()
		horizontalBase.current = base
		started := placeholderOf(item)
		latestActiveDrag.current = started
		setActiveDrag.to(started)
		handlers.onDragStart(latestLayout.current, item, item, nil, g)
	}), handlers.js())
	resolveDragStep := func(currentLayout *layout, item *layoutItem, at cell) resolvedDrag {
		if base := horizontalBase.current; base != nil && base.covers(currentLayout, item, compactor, cols) {
			return base.resolve(at.x, at.y, compactor, cols)
		}
		newLayout := move.call(currentLayout, item, at.x, at.y)
		return resolvedDrag{newLayout, compactor.compact(newLayout, cols), movedItem(currentLayout, newLayout, item)}
	}
	onDrag := useDragEvent(func(i string, at cell, g gesture) {
		currentLayout, oldItem := latestLayout.current, oldDragItem.current
		item := itemOf(currentLayout, i)
		if oldItem == nil || oldItem.i != i || item == nil {
			return
		}
		key := i + "," + number(at.x) + "," + number(at.y)
		if hit := settled.current; hit.covers(key, currentLayout) {
			handlers.onDrag(hit.step.newLayout, oldItem, hit.step.moved, hit.placeholder, g)
			return
		}
		step := resolveDragStep(currentLayout, item, at)
		shown := step.compacted.find(i)
		if shown == nil {
			shown = item
		}
		placed := placeholderOf(shown)
		handlers.onDrag(step.newLayout, oldItem, step.moved, placed, g)
		commitGesture(&settledStep{key: key, step: step, placeholder: placed}, currentLayout)
	})
	onDragStop := useDragEvent(func(i string, at cell, g gesture) {
		currentLayout, oldItem := latestLayout.current, oldDragItem.current
		item := itemOf(currentLayout, i)
		if oldItem == nil || oldItem.i != i || item == nil {
			return
		}
		step := resolveDragStep(currentLayout, item, at)
		handlers.onDragStop(step.compacted, oldItem, step.moved, nil, g)
		oldDragItem.current = nil
		horizontalBase.current = nil
		finishGesture(step.compacted)
	})
	onResizeStart := useCallback(itemResizeFunc(func(i string, _ gridSize, g gesture, _ handle) {
		if g.event.Type == "keydown" && (oldDragItem.current != nil || oldResizeItem.current != nil) {
			return
		}
		item := latestMap.current[i]
		if item == nil {
			return
		}
		settled.current = nil
		oldResizeItem.current = item.clone()
		setResizing(true)
		handlers.onResizeStart(latestLayout.current, item, item, nil, g)
	}), handlers.js())
	onResize := useResizeEvent(func(i string, size gridSize, g gesture, h handle) {
		currentLayout, oldItem := latestLayout.current, oldResizeItem.current
		if oldItem == nil || oldItem.i != i {
			return
		}
		key := i + "," + number(size.w) + "," + number(size.h) + "," + string(h)
		if hit := settled.current; hit.covers(key, currentLayout) {
			handlers.onResize(hit.step.newLayout, oldItem, hit.step.moved, hit.placeholder, g)
			return
		}
		item := itemOf(currentLayout, i)
		if item == nil {
			return
		}
		resized, isFound := resizeItem(currentLayout, item, size, h, compactor, move)
		if !isFound {
			return
		}
		// Read the moved item now: compaction moves the items of its input.
		placed := placeholderOf(resized.moved)
		handlers.onResize(resized.newLayout, oldItem, resized.moved, placed, g)
		resized.compacted = compactor.compact(resized.newLayout, cols)
		if shown := resized.compacted.find(i); shown != nil && h.isNorth() {
			shown.y = placed.y
		}
		commitGesture(&settledStep{key: key, step: resized, placeholder: placed}, currentLayout)
	})
	onResizeStop := useResizeEvent(func(i string, _ gridSize, g gesture, _ handle) {
		oldItem := oldResizeItem.current
		if oldItem == nil || oldItem.i != i {
			return
		}
		currentLayout := latestLayout.current
		compacted := compactor.compact(currentLayout, cols)
		item := latestMap.current[i]
		if currentLayout != l {
			item = compacted.find(i)
		}
		handlers.onResizeStop(compacted, oldItem, item, nil, g)
		oldResizeItem.current = nil
		setResizing(false)
		finishGesture(compacted)
	})

	gestures := &itemHandlers{onDragStart, onDrag, onDragStop, onResizeStart, onResize, onResizeStop}
	itemElement := func(child *js.Object) *js.Object {
		if !react.Call("isValidElement", child).Bool() || child.Get("key") == nil {
			return nil
		}
		item := layoutMap[child.Get("key").String()]
		if item == nil {
			return nil
		}
		isDraggable := item.draggable.or(!item.static && drag.enabled)
		handles := item.resizeHandles
		if handles == nil {
			handles = resize.handles
		}
		return jsxKeyed(gridItem, propsOf(&gridItemProps{
			geometry:      geometry,
			item:          item,
			at:            cell{item.x, item.y},
			size:          gridSize{item.w, item.h},
			handlers:      gestures,
			isDraggable:   isDraggable,
			isResizable:   item.resizable.or(!item.static && resize.enabled),
			isBounded:     isDraggable && drag.bounded && item.bounded.or(true),
			cssTransforms: usesTransforms && mounted,
			strategy:      props.strategy,
			dragThreshold: drag.threshold,
			resizeHandles: handles,
			constraints:   props.constraints,
			child:         child,
		}), item.i)
	}
	content := js.S{children.Call("map", list, itemElement), nil}
	if activeDrag != nil {
		content[1] = props.placeholderElement(activeDrag, geometry, isResizing)
	}
	style := object.New()
	if props.autoSize {
		style.Set("height", containerHeight)
	} else {
		style.Set("height", nil) // keeps its place before the props' style
	}
	root := object.New()
	if grid.direction == rtl {
		root.Set("dir", "rtl")
	}
	root.Set("className", classes("react-grid-layout", props.className))
	root.Set("style", object.Call("assign", style, props.style))
	root.Set("children", content)
	return jsxs("div", root)
}

func (props *coreProps) placeholderElement(p *placeholder, geometry *geometry, isResizing bool) *js.Object {
	return jsx(gridItem, propsOf(&gridItemProps{
		geometry:      geometry,
		item:          &layoutItem{i: p.i, x: p.x, y: p.y, w: p.w, h: p.h, limits: noLimits},
		at:            cell{p.x, p.y},
		size:          gridSize{p.w, p.h},
		className:     classes("react-grid-placeholder", when(isResizing, "placeholder-resizing")),
		cssTransforms: props.strategy.kind == positionTransform,
		strategy:      props.strategy,
		resizeHandles: defaultHandles,
		constraints:   props.constraints,
		child:         jsx("div", object.New()),
	}))
}

// resizeItem gives an item a new size. A west or north handle moves the item, but not out of the grid.
// The result is not compacted yet.
func resizeItem(l *layout, item *layoutItem, size gridSize, h handle, compactor *compactor, move *callback[moveFunc]) (resolvedDrag, bool) {
	x, y, w, height := item.x, item.y, size.w, size.h
	if h.isWest() {
		x += item.w - w
		if x < 0 {
			x, w = 0, item.w
		}
	}
	if h.isNorth() {
		y += item.h - height
		if y < 0 {
			y, height = 0, item.h
		}
	}
	isBlocked := false
	if compactor.preventCollision && !compactor.allowOverlap {
		wanted := item.clone()
		wanted.x, wanted.y, wanted.w, wanted.h = x, y, w, height
		isBlocked = slices.ContainsFunc(allCollisions(l.items, wanted), func(other *layoutItem) bool { return other.i != item.i })
	}
	if isBlocked {
		x, y, w, height = item.x, item.y, item.w, item.h
	}
	resizedLayout, resized := withLayoutItem(l, item.i, func(found *layoutItem) {
		found.w, found.h = w, height
		if h.isNorth() {
			found.y = y
		}
	})
	if resized == nil {
		return resolvedDrag{}, false
	}
	newLayout := resizedLayout
	if (h.isWest() || h.isNorth()) && !isBlocked {
		newLayout = move.call(resizedLayout, resized, x, y)
	}
	return resolvedDrag{newLayout: newLayout, moved: movedItem(resizedLayout, newLayout, resized)}, true
}

var gridLayout = component(func(props *gridLayoutProps) *js.Object {
	cols, maxRows := props.grid.cols.or(defaultCols), props.grid.maxRows.or(defaultMaxRows)
	bounded := useMemo(func() *layout { return boundLayout(props.layout, cols, maxRows) }, props.layout.js(), cols, maxRows)
	return jsx(gridLayoutCore, propsOf(&coreProps{props, bounded}))
})
