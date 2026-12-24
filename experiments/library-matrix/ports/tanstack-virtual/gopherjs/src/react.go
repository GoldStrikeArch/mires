package main

import "github.com/gopherjs/gopherjs/js"

// The React 19 bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
var (
	lib      = js.Global.Get("__matrixReact")
	react    = lib.Get("React")
	reactDOM = lib.Get("ReactDOM")
	client   = lib.Get("ReactDOMClient")
	runtime  = lib.Get("JsxRuntime")
	document = js.Global.Get("document")
	object   = js.Global.Get("Object")
	array    = js.Global.Get("Array")
)

// JS objects are filled field by field: a js.M would first build a Go map with boxed values.

func flushSync(f func()) { reactDOM.Call("flushSync", f) }
