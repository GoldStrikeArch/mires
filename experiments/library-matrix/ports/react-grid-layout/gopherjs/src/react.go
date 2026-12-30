package main

import "github.com/gopherjs/gopherjs/js"

// The React 19 bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
var (
	lib      = js.Global.Get("__matrixReact")
	react    = lib.Get("React")
	children = react.Get("Children")
	reactDOM = lib.Get("ReactDOM")
	client   = lib.Get("ReactDOMClient")
	runtime  = lib.Get("JsxRuntime")
	fragment = runtime.Get("Fragment")
	object   = js.Global.Get("Object")
)

func jsx(kind any, props *js.Object) *js.Object  { return runtime.Call("jsx", kind, props) }
func jsxs(kind any, props *js.Object) *js.Object { return runtime.Call("jsxs", kind, props) }
func jsxKeyed(kind any, props *js.Object, key string) *js.Object {
	return runtime.Call("jsx", kind, props, key)
}

func flushSync(f func()) { reactDOM.Call("flushSync", f) }

// function is the JS function of a Go one, for uses that depend on its identity.
func function(f any) *js.Object { return object.Invoke(f) }

// unwrap recovers the Go value of a wrapper made by MakeWrapper; null and undefined give the zero
// value.
func unwrap[T any](wrapper *js.Object) T {
	if wrapper == nil {
		var zero T
		return zero
	}
	return wrapper.Interface().(T)
}

// A component's props are one Go record in the field "value" of the JS props.
func propsOf[P any](props *P) *js.Object {
	boxed := object.New()
	boxed.Set("value", js.MakeWrapper(props))
	return boxed
}

func recordOf[P any](boxed *js.Object) *P { return unwrap[*P](boxed.Get("value")) }

func component[P any](render func(props *P) *js.Object) *js.Object {
	return function(func(boxed *js.Object) *js.Object { return render(recordOf[P](boxed)) })
}

// A ref is a React ref whose value stays in Go.
type ref[T any] struct{ current T }

func useRef[T any](initial T) *ref[T] {
	hook := react.Call("useRef", nil)
	if hook.Get("current") == nil {
		hook.Set("current", js.MakeWrapper(&ref[T]{initial}))
	}
	return unwrap[*ref[T]](hook.Get("current"))
}

// useLatest is a ref that holds the value of the latest render.
func useLatest[T any](value T) *ref[T] {
	latest := useRef(value)
	latest.current = value
	return latest
}

// dependencies makes an array of what may be no arguments: a nil slice would become null, which to
// React means that there is no list.
func dependencies(deps []any) js.S { return append(js.S{}, deps...) }

func useMemo[T any](compute func() T, deps ...any) T {
	memo := react.Call("useMemo", func() *js.Object { return js.MakeWrapper(&ref[T]{compute()}) }, dependencies(deps))
	return unwrap[*ref[T]](memo).current
}

// A callback is a function with an identity, for React and memo to compare: Go cannot compare functions.
type callback[T any] struct {
	call T
	id   identity
}

func (c *callback[T]) js() *js.Object { return c.id.of(c) }

func useCallback[T any](call T, deps ...any) *callback[T] {
	return useMemo(func() *callback[T] { return &callback[T]{call: call} }, deps...)
}

func useEffect(effect func(), deps ...any) { react.Call("useEffect", effect, dependencies(deps)) }
func useLayoutEffect(effect func(), deps ...any) {
	react.Call("useLayoutEffect", effect, dependencies(deps))
}

// useMount runs the first function after mounting and the second before unmounting.
func useMount(mount, unmount func()) {
	react.Call("useLayoutEffect", func() func() {
		mount()
		return unmount
	}, js.S{})
}

// An identified record is one that React compares by identity.
type identified interface{ js() *js.Object }

type setter[T identified] struct{ set *js.Object }

func (s setter[T]) to(value T) { s.set.Invoke(value.js()) }
func (s setter[T]) update(change func(current T) T) {
	s.set.Invoke(func(current *js.Object) *js.Object { return change(unwrap[T](current)).js() })
}

func useState[T identified](initial func() T) (T, setter[T]) {
	hook := react.Call("useState", func() *js.Object { return initial().js() })
	return unwrap[T](hook.Index(0)), setter[T]{hook.Index(1)}
}

func useFlag() (bool, func(value bool)) {
	hook := react.Call("useState", false)
	set := hook.Index(1)
	return hook.Index(0).Bool(), func(value bool) { set.Invoke(value) }
}

func useNumber(initial float64) (float64, func(value float64)) {
	hook := react.Call("useState", initial)
	set := hook.Index(1)
	return hook.Index(0).Float(), func(value float64) { set.Invoke(value) }
}
