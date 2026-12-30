package main

import "github.com/gopherjs/gopherjs/js"

// The DOM as the port sees it.

var document = js.Global.Get("document")

// element is a DOM element. A nil pointer stands for none.
type element struct{ node *js.Object }

func elementOf(node *js.Object) *element {
	if node == nil || node == js.Undefined {
		return nil
	}
	return &element{node}
}

func (e *element) is(other *element) bool { return e != nil && other != nil && e.node == other.node }

func documentBody() *element                 { return elementOf(document.Get("body")) }
func activeElement() *element                { return elementOf(document.Get("activeElement")) }
func createElement(name string) *element     { return elementOf(document.Call("createElement", name)) }
func elementByID(id string) *element         { return elementOf(document.Call("getElementById", id)) }
func (e *element) appendChild(c *element)    { e.node.Call("appendChild", c.node) }
func (e *element) remove()                   { e.node.Call("remove") }
func (e *element) focus()                    { e.node.Call("focus") }
func (e *element) closest(s string) *element { return elementOf(e.node.Call("closest", s)) }
func (e *element) query(s string) *element   { return elementOf(e.node.Call("querySelector", s)) }
func (e *element) matches(s string) bool     { return e.node.Call("matches", s).Bool() }
func (e *element) parent() *element          { return elementOf(e.node.Get("parentElement")) }
func (e *element) firstChild() *element      { return elementOf(e.node.Get("firstChild")) }
func (e *element) nextSibling() *element     { return elementOf(e.node.Get("nextElementSibling")) }
func (e *element) previousSibling() *element { return elementOf(e.node.Get("previousElementSibling")) }
func (e *element) id() string                { return e.node.Get("id").String() }
func (e *element) hidden() bool              { return e.node.Get("hidden").Bool() }
func (e *element) value() string             { return e.node.Get("value").String() }
func (e *element) textContent() string       { return e.node.Get("textContent").String() }
func (e *element) innerHTML() string         { return e.node.Get("innerHTML").String() }
func (e *element) scrollTop() float64        { return e.node.Get("scrollTop").Float() }
func (e *element) offsetHeight() int         { return e.node.Get("offsetHeight").Int() }
func (e *element) setCSSText(css string)     { e.node.Get("style").Set("cssText", css) }

func (e *element) queryAll(selector string) []*element {
	nodes := e.node.Call("querySelectorAll", selector)
	elements := make([]*element, nodes.Length())
	for i := range elements {
		elements[i] = &element{nodes.Index(i)}
	}
	return elements
}

func (e *element) hasAttribute(name string) bool { return e.node.Call("hasAttribute", name).Bool() }

func (e *element) attribute(name string) optional {
	value := e.node.Call("getAttribute", name)
	if value == nil {
		return optional{}
	}
	return some(value.String())
}

func (e *element) setAttribute(name, value string) { e.node.Call("setAttribute", name, value) }

func (e *element) setStyleProperty(name, value string) {
	e.node.Get("style").Call("setProperty", name, value)
}

func (e *element) scrollToNearest() { e.node.Call("scrollIntoView", js.M{"block": "nearest"}) }

// setRangeText replaces a part of the text of an input and puts the cursor behind it.
func (e *element) setRangeText(text string, start, end int) {
	e.node.Call("setRangeText", text, start, end, "end")
}

// listen adds a listener and returns the function that removes it.
func (e *element) listen(name string, notify func()) (remove func()) {
	listener := function(notify)
	e.node.Call("addEventListener", name, listener)
	return func() { e.node.Call("removeEventListener", name, listener) }
}

func encodeURIComponent(text string) string {
	return js.Global.Call("encodeURIComponent", text).String()
}

// toLower uses JavaScript's mapping: Go's gives one letter for İ and knows no final sigma.
func toLower(text string) string { return object.Invoke(text).Call("toLowerCase").String() }

// observeSize calls a function when the element changes its size, until the returned one is called.
func observeSize(e *element, changed func()) (stop func()) {
	observer := js.Global.Get("ResizeObserver").New(changed)
	observer.Call("observe", e.node)
	return func() { observer.Call("unobserve", e.node) }
}

func requestAnimationFrame(callback func()) int {
	return js.Global.Call("requestAnimationFrame", callback).Int()
}

func cancelAnimationFrame(frame int) { js.Global.Call("cancelAnimationFrame", frame) }

// keyEvent is React's keyboard event.
type keyEvent struct{ event *js.Object }

func (e keyEvent) key() string            { return e.event.Get("key").String() }
func (e keyEvent) ctrlKey() bool          { return e.event.Get("ctrlKey").Bool() }
func (e keyEvent) altKey() bool           { return e.event.Get("altKey").Bool() }
func (e keyEvent) metaKey() bool          { return e.event.Get("metaKey").Bool() }
func (e keyEvent) defaultPrevented() bool { return e.event.Get("defaultPrevented").Bool() }
func (e keyEvent) preventDefault()        { e.event.Call("preventDefault") }

func (e keyEvent) isComposing() bool {
	return e.event.Get("nativeEvent").Get("isComposing").Bool() || e.event.Get("keyCode").Int() == 229
}

// domEvent is an event the user sends.
type domEvent struct{ event *js.Object }

func newEvent(constructor, name string, options js.M) domEvent {
	return domEvent{js.Global.Get(constructor).New(name, options)}
}

func (e *element) send(event domEvent) { e.node.Call("dispatchEvent", event.event) }

func (e *element) dispatch(name string) { e.send(newEvent("Event", name, js.M{})) }

func inputEvent() domEvent { return newEvent("Event", "input", js.M{"bubbles": true}) }

func pointerMoveEvent() domEvent {
	return newEvent("PointerEvent", "pointermove", js.M{"bubbles": true})
}

func clickEvent() domEvent {
	return newEvent("MouseEvent", "click", js.M{"bubbles": true, "cancelable": true})
}

type keyModifier int

const (
	noModifier keyModifier = iota
	ctrlKey
	altKey
	metaKey
	composing
)

func keyDownEvent(key string, modifier keyModifier) domEvent {
	return newEvent("KeyboardEvent", "keydown", js.M{
		"bubbles":     true,
		"cancelable":  true,
		"key":         key,
		"ctrlKey":     modifier == ctrlKey,
		"altKey":      modifier == altKey,
		"metaKey":     modifier == metaKey,
		"isComposing": modifier == composing,
	})
}
