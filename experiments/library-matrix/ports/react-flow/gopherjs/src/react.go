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
	fragment = runtime.Get("Fragment")
	document = js.Global.Get("document")
	object   = js.Global.Get("Object")
	array    = js.Global.Get("Array")
)

func jsx(kind any, props *js.Object) *js.Object  { return runtime.Call("jsx", kind, props) }
func jsxs(kind any, props *js.Object) *js.Object { return runtime.Call("jsxs", kind, props) }
func jsxKeyed(kind, props *js.Object, key string) *js.Object {
	return runtime.Call("jsx", kind, props, key)
}
func tag(name string, props *js.Object) *js.Object { return runtime.Call("jsx", name, props) }

func flushSync(f func()) { reactDOM.Call("flushSync", f) }

// MakeWrapper gives a Go record an opaque JS identity. Its Interface method
// recovers the original pointer, including when React returns a cached value.
func record[T any](value *js.Object) *T {
	if value == nil {
		return nil
	}
	return value.Interface().(*T)
}

func useContext[T any](context *js.Object) *T {
	return record[T](react.Call("useContext", context))
}

func useSyncExternalStore[T any](subscribe func(*js.Object) func(), getSnapshot func() *js.Object) *T {
	return record[T](react.Call("useSyncExternalStore", subscribe, getSnapshot, getSnapshot))
}

// formatFloat writes a number as a JS template does; strconv would use emulated 64-bit integers.
func formatFloat(value float64) string { return js.Global.Get("String").Invoke(value).String() }

// setNumber sets a prop to an optional number.
func setNumber(props *js.Object, name string, value number) {
	if isSet(value) {
		props.Set(name, float64(value))
	} else {
		props.Set(name, js.Undefined)
	}
}
