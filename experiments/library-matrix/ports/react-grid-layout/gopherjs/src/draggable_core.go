package main

import "github.com/gopherjs/gopherjs/js"

// react-draggable's DraggableCore, for the mouse.

type dragData struct {
	node           *js.Object
	deltaX, deltaY float64
}

type dragFunc func(event *domEvent, data dragData)

// draggableCoreProps do not pass on the handlers of an enclosing draggableCore.
type draggableCoreProps struct {
	disabled                bool
	onStart, onDrag, onStop dragFunc
	cancel                  string // a selector, or ""
	scale                   float64
	node                    *js.Object // a ref
	child                   *js.Object
}

func matchesUpTo(element *js.Object, selector string, base *js.Object) bool {
	for ; element != nil; element = element.Get("parentElement") {
		if element.Call("matches", selector).Bool() {
			return true
		}
		if element == base {
			return false
		}
	}
	return false
}

// A dragging is the class component's instance: it lives as long as the component and sees the latest
// props.
type dragging struct {
	props                               *draggableCoreProps
	isMounted, isDragging               bool
	last                                *point
	onMouseDown, onMouseMove, onMouseUp *js.Object
}

func newDragging() *dragging {
	d := &dragging{}
	d.onMouseDown = function(d.press)
	d.onMouseMove = function(d.move)
	d.onMouseUp = function(d.release)
	return d
}

func (d *dragging) mount() { d.isMounted = true }

func (d *dragging) unmount() {
	d.isMounted = false
	d.unbind()
}

func (d *dragging) press(event *domEvent) {
	if event.Button != 0 || event.CtrlKey || d.props.disabled {
		return
	}
	node := d.props.node.Get("current")
	if d.props.cancel != "" && matchesUpTo(event.Target, d.props.cancel, node) {
		return
	}
	at := d.pointOf(event, node)
	d.props.onStart(event, d.dataAt(at, node))
	if !d.isMounted {
		return
	}
	d.isDragging = true
	d.last = &at
	document.Call("addEventListener", "mousemove", d.onMouseMove, true)
	document.Call("addEventListener", "mouseup", d.onMouseUp, true)
}

func (d *dragging) move(event *domEvent) {
	node := d.props.node.Get("current")
	at := d.pointOf(event, node)
	d.props.onDrag(event, d.dataAt(at, node))
	if d.isMounted {
		d.last = &at
	} else {
		d.release(event)
	}
}

func (d *dragging) release(event *domEvent) {
	if !d.isDragging {
		return
	}
	node := d.props.node.Get("current")
	d.props.onStop(event, d.dataAt(d.pointOf(event, node), node))
	if !d.isMounted {
		return
	}
	d.unbind()
	d.isDragging = false
	d.last = nil
}

func (d *dragging) unbind() {
	document.Call("removeEventListener", "mousemove", d.onMouseMove, true)
	document.Call("removeEventListener", "mouseup", d.onMouseUp, true)
}

func (d *dragging) dataAt(at point, node *js.Object) dragData {
	if d.last == nil {
		return dragData{node: node}
	}
	return dragData{node, at.left - d.last.left, at.top - d.last.top}
}

func (d *dragging) pointOf(event *domEvent, node *js.Object) point {
	parent := node.Get("offsetParent")
	if parent == nil {
		parent = body()
	}
	left := event.ClientX + parent.Get("scrollLeft").Float()
	top := event.ClientY + parent.Get("scrollTop").Float()
	if parent != body() {
		rect := rectOf(parent)
		left -= rect.Left
		top -= rect.Top
	}
	return point{left / d.props.scale, top / d.props.scale}
}

var draggableCore = component(func(props *draggableCoreProps) *js.Object {
	self := useInstance(newDragging)
	self.props = props
	useMount(self.mount, self.unmount)
	added := object.New()
	added.Set("onMouseDown", self.onMouseDown)
	added.Set("onMouseUp", self.onMouseUp)
	return react.Call("cloneElement", children.Call("only", props.child), added)
})

// useInstance keeps a value as long as the component lives.
func useInstance[T any](create func() *T) *T {
	return unwrap[*T](react.Call("useState", func() *js.Object { return js.MakeWrapper(create()) }).Index(0))
}
