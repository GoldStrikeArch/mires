package main

import "github.com/gopherjs/gopherjs/js"

// react-resizable's Resizable: handles on a child, each one a draggableCore.

type phase uint8

const (
	resizeStart phase = iota
	resizeMove
	resizeStop
)

type resizeData struct {
	phase
	node *js.Object
	size extent
	handle
}

type resizeFunc func(event *domEvent, data resizeData)

// draggableOptions are what every handle's draggableCore gets.
type draggableOptions struct{ disabled bool }

type resizableProps struct {
	draggable                             draggableOptions
	className                             string
	size, minConstraints, maxConstraints  extent
	onResizeStart, onResize, onResizeStop resizeFunc
	transformScale                        float64
	resizeHandles                         []handle
	renderHandle                          func(h handle, ref *js.Object) *js.Object // nil for the default
	child                                 *js.Object
}

type phaseHandler struct {
	phase
	handle
}

type resizing struct {
	props          *resizableProps
	refs           map[handle]*js.Object
	handlers       map[phaseHandler]dragFunc
	handleRect     *domRect
	size           *extent
	slackW, slackH float64 // what the constraints have held back so far
}

func newResizing() *resizing {
	return &resizing{refs: map[handle]*js.Object{}, handlers: map[phaseHandler]dragFunc{}}
}

func (r *resizing) reset() {
	r.handleRect, r.size = nil, nil
	r.slackW, r.slackH = 0, 0
}

func (r *resizing) constrained(width, height float64) extent {
	least, most := r.props.minConstraints, r.props.maxConstraints
	fitW := min(most.width, max(least.width, width+r.slackW))
	fitH := min(most.height, max(least.height, height+r.slackH))
	r.slackW += width - fitW
	r.slackH += height - fitH
	return extent{fitW, fitH}
}

func (r *resizing) resize(phase phase, h handle, event *domEvent, data dragData) {
	if phase == resizeStart {
		r.reset()
	}
	deltaX, deltaY := data.deltaX, data.deltaY
	if h.isWest() || h.isNorth() {
		// These handles move with the item's edge.
		rect := rectOf(data.node)
		if last := r.handleRect; last != nil {
			if h.isWest() {
				deltaX += rect.Left - last.Left
			}
			if h.isNorth() {
				deltaY += rect.Top - last.Top
			}
		}
		r.handleRect = rect
	}
	if h.isWest() {
		deltaX = -deltaX
	}
	if h.isNorth() {
		deltaY = -deltaY
	}
	base := r.props.size
	if r.size != nil {
		base = *r.size
	}
	width, height := base.width, base.height
	if h != handleN && h != handleS {
		width += deltaX / r.props.transformScale
	}
	if h != handleE && h != handleW {
		height += deltaY / r.props.transformScale
	}
	next := r.constrained(width, height)
	switch phase {
	case resizeStart:
		r.size = &next
		r.props.onResizeStart(event, resizeData{phase, data.node, next, h})
	case resizeMove:
		r.size = &next
		if next != base {
			r.props.onResize(event, resizeData{phase, data.node, next, h})
		}
	case resizeStop:
		if r.size != nil {
			next = *r.size
		}
		r.props.onResizeStop(event, resizeData{phase, data.node, next, h})
		r.reset()
	}
}

func (r *resizing) handlerOf(phase phase, h handle) dragFunc {
	key := phaseHandler{phase, h}
	if r.handlers[key] == nil {
		r.handlers[key] = func(event *domEvent, data dragData) { r.resize(phase, h, event, data) }
	}
	return r.handlers[key]
}

func (r *resizing) handleElement(h handle) *js.Object {
	ref := r.refs[h]
	if ref == nil {
		ref = react.Call("createRef")
		r.refs[h] = ref
	}
	return jsxKeyed(draggableCore, propsOf(&draggableCoreProps{
		disabled: r.props.draggable.disabled,
		onStart:  r.handlerOf(resizeStart, h),
		onDrag:   r.handlerOf(resizeMove, h),
		onStop:   r.handlerOf(resizeStop, h),
		scale:    1,
		node:     ref,
		child:    r.renderHandle(h, ref),
	}), "resizableHandle-"+string(h))
}

func (r *resizing) renderHandle(h handle, ref *js.Object) *js.Object {
	if r.props.renderHandle != nil {
		return r.props.renderHandle(h, ref)
	}
	span := object.New()
	span.Set("ref", ref)
	span.Set("className", "react-resizable-handle react-resizable-handle-"+string(h))
	return jsx("span", span)
}

var resizable = function(func(boxed *js.Object) *js.Object {
	props := recordOf[resizableProps](boxed)
	self := useInstance(newResizing)
	self.props = props
	useMount(func() {}, self.reset)
	childProps := props.child.Get("props")
	content := children.Call("toArray", childProps.Get("children"))
	for _, h := range props.resizeHandles {
		content.Call("push", self.handleElement(h))
	}
	merged := object.New()
	merged.Set("className", classes(optionalString(childProps.Get("className")), props.className, "react-resizable"))
	merged.Set("onMouseDown", boxed.Get("onMouseDown"))
	merged.Set("onMouseUp", boxed.Get("onMouseUp"))
	merged.Set("children", content)
	return react.Call("cloneElement", props.child, merged)
})
