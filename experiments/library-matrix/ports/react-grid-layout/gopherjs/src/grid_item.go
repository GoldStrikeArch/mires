package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

// react/components/GridItem.

type gesture struct {
	event *domEvent
	node  *js.Object
}

type itemDragFunc func(i string, at cell, g gesture)
type itemResizeFunc func(i string, size gridSize, g gesture, h handle)

// itemHandlers are what the grid does with the gestures on its items.
type itemHandlers struct {
	onDragStart, onDrag, onDragStop       *callback[itemDragFunc]
	onResizeStart, onResize, onResizeStop *callback[itemResizeFunc]
}

func (a *itemHandlers) same(b *itemHandlers) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.onDrag == b.onDrag && a.onDragStop == b.onDragStop && a.onResize == b.onResize && a.onResizeStop == b.onResizeStop
}

type gridItemProps struct {
	*geometry
	item          *layoutItem // for the constraints; it may move after the render, unlike at and size
	at            cell
	size          gridSize
	className     string
	handlers      *itemHandlers // nil for the placeholder
	isDraggable   bool
	isResizable   bool
	isBounded     bool
	cssTransforms bool
	strategy      *positionStrategy
	dragThreshold float64
	resizeHandles []handle
	constraints   []constraint
	child         *js.Object
}

func sameGridItem(a, b *gridItemProps) bool {
	return a.at == b.at && a.size == b.size && *a.item.limits == *b.item.limits && *a.geometry == *b.geometry &&
		a.child == b.child && a.strategy.scale == b.strategy.scale && a.isDraggable == b.isDraggable &&
		a.isResizable == b.isResizable && a.isBounded == b.isBounded && a.cssTransforms == b.cssTransforms &&
		a.handlers.same(b.handlers)
}

// A pendingDrag is a press that has not moved far enough to be a drag.
type pendingDrag struct{ x, y, deltaX, deltaY float64 }

// A stylePainter writes styles to an element outside React, and clears the properties that earlier
// ones set.
type stylePainter struct{ painted map[string]bool }

func (p *stylePainter) paint(element, style *js.Object) {
	target := element.Get("style")
	for name := range p.painted {
		if style.Get(name) == js.Undefined {
			target.Set(name, "")
		}
	}
	for _, name := range js.Keys(style) {
		p.painted[name] = true
		target.Set(name, style.Get(name))
	}
}

func keyDelta(key string, h handle) gridSize {
	across, down := 0.0, 0.0
	if h.isEast() {
		across = 1
	} else if h.isWest() {
		across = -1
	}
	if h.isSouth() {
		down = 1
	} else if h.isNorth() {
		down = -1
	}
	switch key {
	case "ArrowRight":
		return gridSize{w: across}
	case "ArrowLeft":
		return gridSize{w: -across}
	case "ArrowDown":
		return gridSize{h: down}
	case "ArrowUp":
		return gridSize{h: -down}
	default:
		return gridSize{}
	}
}

// A gridItemView is one render of an item: its props, its state and what its handlers do.
type gridItemView struct {
	*gridItemProps
	least, most              gridSize
	isDragging, isResizing   bool
	setDragging, setResizing func(value bool)
	element                  *js.Object // a ref
	dragPosition             *ref[point]
	resizePosition           *ref[rect]
	painter                  *ref[*stylePainter]
	pending                  *ref[*pendingDrag]
	scroller                 *ref[*edgeScroll]
	box                      rect
}

func (v *gridItemView) stopEdgeScroll() {
	if v.scroller.current != nil {
		v.scroller.current.stop()
	}
	v.scroller.current = nil
}

func (v *gridItemView) contextOf(node *js.Object) *constraintContext {
	return &constraintContext{v.geometry, func() float64 {
		if node == nil || node.Get("offsetParent") == nil {
			return 0
		}
		return node.Get("offsetParent").Get("clientHeight").Float()
	}}
}

func (v *gridItemView) constrainedCell(at point) cell {
	return applyPosition(v.constraints, v.item, v.cellAt(at, v.size.w), v.contextOf(nil))
}

func (v *gridItemView) constrainedSize(size gridSize, h handle, node *js.Object) gridSize {
	return applySize(v.constraints, v.item, size, h, v.contextOf(node))
}

func (v *gridItemView) logical(h handle) handle {
	if v.direction == rtl {
		return h.mirrored()
	}
	return h
}

func (v *gridItemView) paint(r rect) {
	element := v.element.Get("current")
	if element == nil {
		return
	}
	style := v.strategy.calcStyle(r)
	if v.painter.current == nil {
		v.painter.current = &stylePainter{map[string]bool{}}
	}
	v.painter.current.paint(element, style)
}

// settlePaint ends painting: rendering has caught up with the painted style.
func (v *gridItemView) settlePaint() {
	used, element := v.painter.current, v.element.Get("current")
	if used == nil || element == nil {
		return
	}
	v.painter.current = nil
	used.paint(element, v.strategy.calcStyle(v.box))
}

func (v *gridItemView) onDragStart(event *domEvent, data dragData) {
	parentNode := data.node.Get("offsetParent")
	if v.handlers == nil || parentNode == nil {
		return
	}
	scale := v.strategy.scale
	parent, own := rectOf(parentNode), rectOf(data.node)
	from := point{own.Left / scale, own.Top / scale}
	if v.strategy.calcDragPosition != nil {
		client := point{event.ClientX, event.ClientY}
		from = v.strategy.calcDragPosition(client, point{client.left - own.Left, client.top - own.Top})
	}
	v.dragPosition.current = point{
		from.left - parent.Left/scale + parentNode.Get("scrollLeft").Float() - parentNode.Get("clientLeft").Float(),
		from.top - parent.Top/scale + parentNode.Get("scrollTop").Float() - parentNode.Get("clientTop").Float(),
	}
	v.stopEdgeScroll()
	v.scroller.current = newEdgeScroll(data.node)
	v.setDragging(true)
	if v.dragThreshold > 0 {
		v.pending.current = &pendingDrag{x: event.ClientX, y: event.ClientY}
		return
	}
	v.handlers.onDragStart.call(v.item.i, v.constrainedCell(v.dragPosition.current), gesture{event, data.node})
}

func (v *gridItemView) onDrag(event *domEvent, data dragData) {
	if v.handlers == nil || !v.isDragging {
		return
	}
	deltaX, deltaY := data.deltaX, data.deltaY
	if press := v.pending.current; press != nil {
		press.deltaX += deltaX
		press.deltaY += deltaY
		if math.Hypot(event.ClientX-press.x, event.ClientY-press.y) < v.dragThreshold {
			return
		}
		v.pending.current = nil
		deltaX, deltaY = press.deltaX, press.deltaY
		resting := v.restingRect(v.at, v.size)
		v.dragPosition.current = point{resting.left, resting.top}
		v.handlers.onDragStart.call(v.item.i, v.constrainedCell(v.dragPosition.current), gesture{event, data.node})
	}
	if v.scroller.current != nil {
		v.scroller.current.feed(event.ClientX, event.ClientY)
	}
	position := point{v.dragPosition.current.left + deltaX, v.dragPosition.current.top + deltaY}
	if parent := data.node.Get("offsetParent"); v.isBounded && parent != nil {
		extent := v.extentOf(v.size)
		position.top = clamp(position.top, 0, parent.Get("clientHeight").Float()-extent.height)
		position.left = clamp(position.left, 0, v.containerWidth-extent.width)
	}
	v.dragPosition.current = position
	v.paint(v.draggedRect(position, v.size))
	v.handlers.onDrag.call(v.item.i, v.constrainedCell(position), gesture{event, data.node})
}

func (v *gridItemView) onDragStop(event *domEvent, data dragData) {
	v.stopEdgeScroll()
	if v.handlers == nil || !v.isDragging {
		return
	}
	wasPending := v.pending.current != nil
	v.pending.current = nil
	position := v.dragPosition.current
	v.setDragging(false)
	v.dragPosition.current = point{}
	if !wasPending {
		v.handlers.onDragStop.call(v.item.i, v.constrainedCell(position), gesture{event, data.node})
	}
}

// resizeStep places the item for a step and returns what its handler gets.
func (v *gridItemView) resizeStep(data resizeData) (gridSize, handle) {
	resting := v.restingRect(v.at, v.size)
	v.resizePosition.current = resizeInDirection(data.handle, resting, data.size, v.containerWidth)
	if v.isResizing && data.phase == resizeMove {
		v.paint(v.resizePosition.current.rounded())
	}
	h := v.logical(data.handle)
	return v.constrainedSize(v.sizeOf(v.resizePosition.current), h, data.node), h
}

func (v *gridItemView) onResizeStart(event *domEvent, data resizeData) {
	v.setResizing(true)
	if v.handlers != nil {
		next, h := v.resizeStep(data)
		v.handlers.onResizeStart.call(v.item.i, next, gesture{event.native(), data.node}, h)
	}
}

func (v *gridItemView) onResize(event *domEvent, data resizeData) {
	if v.handlers != nil {
		next, h := v.resizeStep(data)
		v.handlers.onResize.call(v.item.i, next, gesture{event.native(), data.node}, h)
	}
}

func (v *gridItemView) onResizeStop(event *domEvent, data resizeData) {
	v.setResizing(false)
	v.resizePosition.current = rect{}
	if v.handlers != nil {
		next, h := v.resizeStep(data)
		v.handlers.onResizeStop.call(v.item.i, next, gesture{event.native(), data.node}, h)
	}
}

func (v *gridItemView) resizeByKey(event *domEvent, side handle) {
	if v.handlers == nil || !v.isResizable || v.isResizing || v.isDragging {
		return
	}
	if event.DefaultPrevented || event.CtrlKey || event.MetaKey || event.AltKey {
		return
	}
	delta := keyDelta(event.Key, side)
	if delta == (gridSize{}) {
		return
	}
	event.Call("preventDefault")
	event.Call("stopPropagation")
	node, h := event.CurrentTarget, v.logical(side)
	sized := v.element.Get("current")
	if sized == nil {
		sized = node
	}
	wanted := gridSize{
		clamp(v.size.w+delta.w, v.least.w, v.most.w),
		clamp(v.size.h+delta.h, v.least.h, v.most.h),
	}
	next := v.constrainedSize(wanted, h, sized)
	if next == v.size {
		return
	}
	g := gesture{event.native(), node}
	v.handlers.onResizeStart.call(v.item.i, v.size, g, h)
	v.handlers.onResize.call(v.item.i, next, g, h)
	v.handlers.onResizeStop.call(v.item.i, next, g, h)
}

func (v *gridItemView) renderHandle(h handle, ref *js.Object) *js.Object {
	least, most, now := v.item.limits.minW, v.item.limits.maxW, v.size.w
	orientation := ""
	switch h {
	case handleN, handleS:
		least, most, now = v.item.limits.minH, v.item.limits.maxH, v.size.h
		orientation = "vertical"
	case handleE, handleW:
		orientation = "horizontal"
	}
	span := object.New()
	span.Set("ref", ref)
	span.Set("className", "react-resizable-handle react-resizable-handle-"+string(h))
	span.Set("tabIndex", 0)
	span.Set("role", "slider")
	span.Set("aria-label", h.label())
	if orientation != "" {
		span.Set("aria-orientation", orientation)
	}
	span.Set("aria-valuemin", least.or(1))
	if maximum := most.or(infinity); isFinite(maximum) {
		span.Set("aria-valuemax", maximum)
	}
	span.Set("aria-valuenow", now)
	span.Set("aria-valuetext", number(v.size.w)+" by "+number(v.size.h))
	span.Set("onKeyDown", func(event *domEvent) { v.resizeByKey(event, h) })
	return jsx("span", span)
}

func useGridItem(props *gridItemProps) *gridItemView {
	limits := props.item.limits
	v := &gridItemView{
		gridItemProps: props,
		least:         gridSize{limits.minW.or(1), limits.minH.or(1)},
		most:          gridSize{limits.maxW.or(infinity), limits.maxH.or(infinity)},
	}
	v.isDragging, v.setDragging = useFlag()
	v.isResizing, v.setResizing = useFlag()
	v.element = react.Call("useRef", nil)
	v.dragPosition = useRef(point{})
	v.resizePosition = useRef(rect{})
	v.painter = useRef[*stylePainter](nil)
	v.pending = useRef[*pendingDrag](nil)
	v.scroller = useRef[*edgeScroll](nil)
	react.Call("useEffect", func() func() { return v.stopEdgeScroll }, js.S{})
	switch {
	case v.isDragging && v.pending.current == nil:
		v.box = v.draggedRect(v.dragPosition.current, v.size)
	case v.isResizing:
		v.box = v.resizePosition.current.rounded()
	default:
		v.box = v.restingRect(v.at, v.size)
	}
	useLayoutEffect(func() {
		if element := v.element.Get("current"); v.isDragging && v.scroller.current == nil && element != nil {
			v.scroller.current = newEdgeScroll(element)
		}
	}, v.isDragging)
	react.Call("useLayoutEffect", v.settlePaint)
	return v
}

func renderGridItem(props *gridItemProps) *js.Object {
	v := useGridItem(props)
	colWidth, margin := v.colWidth(), v.margin.js()
	child := children.Call("only", v.child)
	childProps := child.Get("props")
	own := object.New()
	own.Set("ref", v.element)
	own.Set("className", classes(
		"react-grid-item",
		optionalString(childProps.Get("className")),
		v.className,
		when(v.item.static, "static"),
		when(v.isResizing, "resizing"),
		when(v.isDraggable, "react-draggable"),
		when(v.isDragging, "react-draggable-dragging"),
		when(v.cssTransforms, "cssTransforms"),
	))
	own.Set("style", object.Call("assign", object.New(), childProps.Get("style"), v.strategy.calcStyle(v.box)))
	least, most := useExtent(v.geometry, v.least, colWidth, margin), useExtent(v.geometry, v.most, colWidth, margin)
	content := &resizableProps{
		draggable:      useMemo(func() draggableOptions { return draggableOptions{disabled: !v.isResizable} }, v.isResizable),
		className:      when(!v.isResizable, "react-resizable-hide"),
		size:           extent{v.box.width, v.box.height},
		minConstraints: least,
		maxConstraints: most,
		onResizeStart:  v.onResizeStart,
		onResize:       v.onResize,
		onResizeStop:   v.onResizeStop,
		transformScale: v.strategy.scale,
		resizeHandles:  v.resizeHandles,
		child:          react.Call("cloneElement", child, own),
	}
	if v.direction == rtl {
		content.resizeHandles = make([]handle, len(v.resizeHandles))
		for n, h := range v.resizeHandles {
			content.resizeHandles[n] = h.mirrored()
		}
	}
	if v.isResizable {
		content.renderHandle = v.renderHandle
	}
	return jsx(draggableCore, propsOf(&draggableCoreProps{
		disabled: !v.isDraggable,
		onStart:  v.onDragStart,
		onDrag:   v.onDrag,
		onStop:   v.onDragStop,
		cancel:   ".react-resizable-handle",
		scale:    v.strategy.scale,
		node:     v.element,
		child:    jsx(resizable, propsOf(content)),
	}))
}

func useExtent(g *geometry, size gridSize, colWidth float64, margin *js.Object) extent {
	return useMemo(func() extent { return g.extentOf(size) }, size.w, size.h, colWidth, g.rowHeight, margin)
}

var gridItem = react.Call("memo", component(renderGridItem), func(a, b *js.Object) bool {
	return sameGridItem(recordOf[gridItemProps](a), recordOf[gridItemProps](b))
})
