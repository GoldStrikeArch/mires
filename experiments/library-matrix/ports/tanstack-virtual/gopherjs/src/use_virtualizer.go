package main

import "github.com/gopherjs/gopherjs/js"

// directUpdates is off, as by default.
type directUpdates struct{ enabled bool }

func (d *directUpdates) apply() {
	if d.enabled {
		panic("direct DOM updates are outside this port")
	}
}

var (
	countRenders = func(renders int) int { return renders + 1 }
	once         = array.New()
)

type hookOptions struct{ useFlushSync, directDomUpdates bool }

// useVirtualizer is the hook of @tanstack/react-virtual.
func useVirtualizer(c *config, hook hookOptions) *Virtualizer {
	rerender := react.Call("useRef", react.Call("useReducer", countRenders, 0).Index(1)).Get("current")
	directRef := react.Call("useRef", js.MakeWrapper(&directUpdates{hook.directDomUpdates}))
	direct := directRef.Get("current").Interface().(*directUpdates)
	direct.enabled = hook.directDomUpdates
	measuringFromRef := react.Call("useRef", false)
	onChange := c.onChange
	resolved := &config{c.count, c.getScrollElement, c.estimateSize, c.overscan, c.initialOffset,
		func(instance *Virtualizer, sync bool) {
			direct.apply()
			if hook.useFlushSync && sync && !measuringFromRef.Get("current").Bool() {
				reactDOM.Call("flushSync", rerender)
			} else {
				rerender.Invoke()
			}
			if onChange != nil {
				onChange(instance, sync)
			}
		}}
	state := react.Call("useState", func() *js.Object { return js.MakeWrapper(newVirtualizer(resolved)) })
	v := state.Index(0).Interface().(*Virtualizer)
	v.setOptions(resolved)
	react.Call("useLayoutEffect", func() func() { return v.didMount() }, once)
	react.Call("useLayoutEffect", func() {
		direct.apply()
		v.willUpdate()
	})
	react.Call("useLayoutEffect", func() { direct.apply() })
	return v
}
