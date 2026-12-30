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
	object   = js.Global.Get("Object")
)

// node is what a component renders: an element, a text, a list or nil.
type node = *js.Object

func text(content string) node { return object.Invoke(content).Call("valueOf") }

func list(nodes ...node) node { return object.Invoke(nodes) }

// textOf is the text of a child that is text.
func textOf(child node) optional {
	if child == nil {
		return optional{}
	}
	if content, ok := child.Interface().(string); ok {
		return some(content)
	}
	return optional{}
}

func jsx(kind any, props *js.Object) node { return runtime.Call("jsx", kind, props) }

func jsxs(kind any, props *js.Object) node { return runtime.Call("jsxs", kind, props) }

// function is the JS function of a Go one. A Go function has one, however often it is passed.
func function(f any) *js.Object { return object.Invoke(f) }

// boxed is a Go value behind a JS object, by which React knows it.
type boxed[T any] struct{ value T }

func box[T any](value T) *js.Object { return js.MakeWrapper(&boxed[T]{value}) }

func unbox[T any](object *js.Object) T { return object.Interface().(*boxed[T]).value }

// component is a component whose props are a P.
type component[P any] struct{ render *js.Object }

func newComponent[P any](render func(props P) node) component[P] {
	return component[P]{function(func(props *js.Object) node { return render(unbox[P](props.Get("value"))) })}
}

func (c component[P]) with(props P) node {
	return jsx(c.render, attributes{{"value", box(props)}}.object())
}

func (c component[P]) keyed(key string, props P) node {
	return runtime.Call("jsx", c.render, attributes{{"value", box(props)}}.object(), key)
}

// context is a React context without a default value.
type context[T any] struct{ object *js.Object }

func newContext[T any]() context[T] { return context[T]{react.Call("createContext")} }

func (c context[T]) use() (value T, ok bool) {
	provided := react.Call("useContext", c.object)
	if provided == js.Undefined {
		return value, false
	}
	return unbox[T](provided), true
}

// provide passes a value that box made. A new box makes the readers render again.
func (c context[T]) provide(value *js.Object, children node) node {
	return jsx(c.object.Get("Provider"), attributes{{"value", value}, {"children", children}}.object())
}

type reactRoot struct{ root *js.Object }

func createRoot(host *element) *reactRoot { return &reactRoot{client.Call("createRoot", host.node)} }

func (r *reactRoot) render(content node) { r.root.Call("render", content) }
func (r *reactRoot) unmount()            { r.root.Call("unmount") }

func flushSync(action func()) { reactDOM.Call("flushSync", action) }

func useID() string { return react.Call("useId").String() }

// ref is a React ref whose value stays in Go.
type ref[T any] struct{ current T }

func useRef[T any](initial T) *ref[T] {
	hook := react.Call("useRef", nil)
	if hook.Get("current") == nil {
		hook.Set("current", box(&ref[T]{initial}))
	}
	return unbox[*ref[T]](hook.Get("current"))
}

// elementRef is a ref that React sets to an element.
type elementRef struct{ ref *js.Object }

func useElementRef() elementRef { return elementRef{react.Call("useRef", nil)} }

func (r elementRef) current() *element   { return elementOf(r.ref.Get("current")) }
func (r elementRef) set(node *js.Object) { r.ref.Set("current", node) }

// dependencies makes an array of what may be no arguments: a nil slice would become null, which to
// React means that there is no list.
func dependencies(deps []any) js.S { return append(js.S{}, deps...) }

func useMemo[T any](compute func() T, deps ...any) T {
	return unbox[T](useBox(compute, deps...))
}

// useBox is useMemo for a value that goes back to React.
func useBox[T any](compute func() T, deps ...any) *js.Object {
	return react.Call("useMemo", func() *js.Object { return box(compute()) }, dependencies(deps))
}

// effect gives React undefined in place of a nil cleanup, which it would call.
func effect(run func() (cleanup func())) func() *js.Object {
	return func() *js.Object {
		if cleanup := run(); cleanup != nil {
			return function(cleanup)
		}
		return js.Undefined
	}
}

func useEffect(run func() (cleanup func()), deps ...any) {
	react.Call("useEffect", effect(run), dependencies(deps))
}

func useLayoutEffect(run func() (cleanup func()), deps ...any) {
	react.Call("useLayoutEffect", effect(run), dependencies(deps))
}

// useLayoutEffectAlways runs an effect after every render.
func useLayoutEffectAlways(run func()) { react.Call("useLayoutEffect", run) }

// state is a Go value in React's state. The box is its identity for the dependencies of a hook.
type state[T any] struct {
	value T
	box   *js.Object
	set   *js.Object
}

func useState[T any](initial func() T) state[T] {
	hook := react.Call("useState", func() *js.Object { return box(initial()) })
	return state[T]{unbox[T](hook.Index(0)), hook.Index(0), hook.Index(1)}
}

func (s state[T]) update(change func(current T) T) {
	s.set.Invoke(func(current *js.Object) *js.Object { return box(change(unbox[T](current))) })
}

// renderer makes a component render again.
type renderer struct{ set *js.Object }

func newToken() *js.Object { return object.New() }

// useRenderer returns a renderer and a value that is new in every render it causes.
func useRenderer() (renderer, *js.Object) {
	hook := react.Call("useState", newToken)
	return renderer{hook.Index(1)}, hook.Index(0)
}

func (r renderer) renderAgain() { r.set.Invoke(newToken()) }

// listenerSet is JavaScript's Set of the callbacks that React subscribes. React keeps a subscription
// as long as subscribe is the same function.
type listenerSet struct{ set, subscribe *js.Object }

func newListenerSet() listenerSet {
	set := js.Global.Get("Set").New()
	return listenerSet{set, function(func(notify *js.Object) func() {
		set.Call("add", notify)
		return func() { set.Call("delete", notify) }
	})}
}

func (l listenerSet) call() { l.set.Call("forEach", func(notify *js.Object) { notify.Invoke() }) }

// plain are the types that JavaScript has too. React compares them by value.
type plain interface{ string | bool | float64 }

func usePlainState[T plain](initial T) (T, func(next T)) {
	hook := react.Call("useState", initial)
	set := hook.Index(1)
	return hook.Index(0).Interface().(T), func(next T) { set.Invoke(next) }
}

func useSyncExternalStore[T plain](listeners listenerSet, snapshot func() T) T {
	return react.Call("useSyncExternalStore", listeners.subscribe, snapshot, snapshot).Interface().(T)
}
