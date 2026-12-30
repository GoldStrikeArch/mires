package main

import (
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

// The parts of the DOM the port uses.

var (
	document = js.Global.Get("document")
	window   = js.Global
)

func body() *js.Object { return document.Get("body") }

// A domEvent is a mouse or keyboard event, native or React's own.
type domEvent struct {
	*js.Object
	Button           int        `js:"button"`
	ClientX          float64    `js:"clientX"`
	ClientY          float64    `js:"clientY"`
	CtrlKey          bool       `js:"ctrlKey"`
	MetaKey          bool       `js:"metaKey"`
	AltKey           bool       `js:"altKey"`
	DefaultPrevented bool       `js:"defaultPrevented"`
	Key              string     `js:"key"`
	Type             string     `js:"type"`
	Target           *js.Object `js:"target"`
	CurrentTarget    *js.Object `js:"currentTarget"`
}

// native is the browser's event behind one of React's.
func (e *domEvent) native() *domEvent {
	if native := e.Get("nativeEvent"); native != js.Undefined {
		return &domEvent{Object: native}
	}
	return e
}

type domRect struct {
	*js.Object
	Left   float64 `js:"left"`
	Top    float64 `js:"top"`
	Right  float64 `js:"right"`
	Bottom float64 `js:"bottom"`
	Width  float64 `js:"width"`
	Height float64 `js:"height"`
}

func rectOf(element *js.Object) *domRect {
	return &domRect{Object: element.Call("getBoundingClientRect")}
}

func cssText(element *js.Object) string { return element.Get("style").Get("cssText").String() }

// number writes a number as a JS template does.
func number(value float64) string { return js.Global.Get("String").Invoke(value).String() }

// optionalString is a string prop, or "" if it is absent.
func optionalString(value *js.Object) string {
	if value == nil || value == js.Undefined {
		return ""
	}
	return value.String()
}

// classes joins the names that are not empty.
func classes(names ...string) string {
	present := names[:0]
	for _, name := range names {
		if name != "" {
			present = append(present, name)
		}
	}
	return strings.Join(present, " ")
}

func when(condition bool, name string) string {
	if condition {
		return name
	}
	return ""
}
