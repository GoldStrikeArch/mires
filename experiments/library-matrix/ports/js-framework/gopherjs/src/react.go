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

func jsx(kind any, props *js.Object) *js.Object { return runtime.Call("jsx", kind, props) }
func jsxKeyed(kind, props *js.Object, key int) *js.Object {
	return runtime.Call("jsx", kind, props, key)
}
func flushSync(f func()) { reactDOM.Call("flushSync", f) }

// Element props are filled field by field: a js.M would first build a Go map with boxed values.

func tag(name, class string, children any) *js.Object {
	props := object.New()
	props.Set("className", class)
	props.Set("children", children)
	return runtime.Call("jsx", name, props)
}

func tags(name, class string, children *js.Object) *js.Object {
	props := object.New()
	props.Set("className", class)
	props.Set("children", children)
	return runtime.Call("jsxs", name, props)
}

func icon(class string) *js.Object {
	props := object.New()
	props.Set("className", class)
	props.Set("aria-hidden", "true")
	return runtime.Call("jsx", "span", props)
}
