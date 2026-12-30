package main

import (
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

// diff/props.js

var (
	// attributeNames are properties that Preact writes as attributes even when the element has them.
	attributeNames = map[string]bool{
		"width": true, "height": true, "href": true, "list": true, "form": true, "tabIndex": true,
		"download": true, "rowSpan": true, "colSpan": true, "role": true, "popover": true,
	}

	// eventClock is a logical clock: an event that is still bubbling does not call a listener that an
	// earlier one attached above it.
	eventClock   int
	eventProxies = map[string]*js.Object{}
)

func setProperty(dom domNode, name string, value, old value, namespace namespace) {
	switch {
	case name == "style":
		setStyles(dom.Get("style"), value, old)
	case strings.HasPrefix(name, "on"):
		setListener(dom, name, value, old)
	case namespace == svgNamespace:
		name = strings.Replace(strings.Replace(name, "xlinkH", "h", 1), "xlink:h", "h", 1)
		if strings.HasSuffix(name, "sName") {
			name = strings.TrimSuffix(name, "Name")
		}
		setAttribute(dom, name, value)
	case attributeNames[name] || !has(dom, name) || !assign(dom, name, toProperty(value)):
		setAttribute(dom, name, value)
	}
}

func toProperty(value value) any {
	switch value := value.(type) {
	case text:
		return string(value)
	case number:
		return int(value)
	case flag:
		return bool(value)
	default:
		return ""
	}
}

func setAttribute(dom domNode, name string, value value) {
	switch value := value.(type) {
	case *handler:
	case nil:
		dom.Call("removeAttribute", name)
	case flag:
		switch {
		case !bool(value) && !(len(name) > 4 && name[4] == '-'):
			dom.Call("removeAttribute", name)
		case bool(value) && name == "popover":
			dom.Call("setAttribute", name, "")
		default:
			dom.Call("setAttribute", name, bool(value))
		}
	default:
		dom.Call("setAttribute", name, toProperty(value))
	}
}

func (s *style) find(name string) (string, bool) {
	for _, property := range s.properties {
		if property.name == name {
			return property.value, true
		}
	}
	return "", false
}

func setStyles(target *js.Object, value, old value) {
	if css, ok := value.(text); ok {
		target.Set("cssText", string(css))
		return
	}
	if _, ok := old.(text); ok {
		target.Set("cssText", "")
	}
	next, ok := value.(*style)
	if !ok {
		next = &style{}
	}
	previous, ok := old.(*style)
	if !ok {
		previous = &style{}
	}
	for _, property := range previous.properties {
		if _, ok := next.find(property.name); !ok {
			setStyle(target, property.name, "")
		}
	}
	for _, property := range next.properties {
		if value, ok := previous.find(property.name); !ok || value != property.value {
			setStyle(target, property.name, property.value)
		}
	}
}

func setStyle(target *js.Object, name, value string) {
	if strings.HasPrefix(name, "-") {
		target.Call("setProperty", name, value)
	} else {
		target.Set(name, value)
	}
}

func setListener(dom domNode, name string, value, old value) {
	state := stateOrNew(dom)
	target := state.listener(name)
	if target == nil {
		target = &listener{name: name}
		state.listeners = append(state.listeners, target)
	}
	target.handler, _ = value.(*handler)
	if _, ok := old.(*handler); ok && target.handler != nil {
		return
	}

	proxy := eventProxies[name]
	if proxy == nil {
		proxy = js.MakeFunc(func(this *js.Object, arguments []*js.Object) any {
			dispatch(name, &event{Object: arguments[0]})
			return nil
		})
		eventProxies[name] = proxy
	}
	target.attached = eventClock
	bubbling := withoutCapture(name)
	event := bubbling[2:]
	if event[0] < 'a' {
		event = strings.ToLower(event)
	}
	method := "removeEventListener"
	if target.handler != nil {
		method = "addEventListener"
	}
	dom.Call(method, event, proxy, name != bubbling)
}

// withoutCapture strips a final "Capture" in any case, but not that of "PointerCapture".
func withoutCapture(name string) string {
	bubbling := name[:max(len(name)-len("Capture"), 0)]
	if !strings.EqualFold(name[len(bubbling):], "Capture") || strings.HasSuffix(strings.ToLower(bubbling), "pointer") {
		return name
	}
	return bubbling
}

func dispatch(name string, event *event) {
	state := stateOf(event.currentTarget)
	if state == nil {
		return
	}
	listener := state.listener(name)
	if dispatched := event.Get("_dispatched"); dispatched == js.Undefined {
		event.Set("_dispatched", eventClock)
		eventClock++
	} else if dispatched.Int() < listener.attached {
		return
	}
	if options.event != nil {
		event = options.event(event)
	}
	if listener.handler != nil {
		listener.handler.call(event)
	}
}
