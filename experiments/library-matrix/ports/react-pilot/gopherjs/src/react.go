package main

import "github.com/gopherjs/gopherjs/js"

// The React 19 bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
var (
	lib       = js.Global.Get("__matrixReact")
	react     = lib.Get("React")
	reactDOM  = lib.Get("ReactDOM")
	client    = lib.Get("ReactDOMClient")
	runtime   = lib.Get("JsxRuntime")
	document  = js.Global.Get("document")
	emptyDeps = js.S{}
)

func jsx(kind interface{}, props js.M) *js.Object  { return runtime.Call("jsx", kind, props) }
func jsxs(kind interface{}, props js.M) *js.Object { return runtime.Call("jsxs", kind, props) }
func jsxKeyed(kind interface{}, props js.M, key int) *js.Object {
	return runtime.Call("jsx", kind, props, key)
}
func flushSync(f func()) { reactDOM.Call("flushSync", f) }
