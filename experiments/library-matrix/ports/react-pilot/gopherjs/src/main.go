// The React pilot (libraries/react-pilot/reference.mjs) in Go.
package main

import (
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

var effects int

var item = react.Call("memo", func(props *js.Object) *js.Object {
	id, sel := props.Get("id").Int(), props.Get("select")
	class := ""
	if props.Get("active").Bool() {
		class = "active"
	}
	return jsxs("li", js.M{
		"className": class,
		"onClick":   func() { sel.Invoke(id) },
		"children":  js.S{"item ", id},
	})
})

// app is one JS function, created once: a Go func value becomes a new JS wrapper on each use.
var app = js.InternalObject(js.MakeFunc(func(this *js.Object, args []*js.Object) interface{} { return render(args[0]) }))

func render(props *js.Object) *js.Object {
	count := props.Get("count").Int()
	clicksState, selectedState := react.Call("useState", 0), react.Call("useState", -1)
	clicks, setClicks := clicksState.Index(0).Int(), clicksState.Index(1)
	selected, setSelected := selectedState.Index(0).Int(), selectedState.Index(1)
	sel := react.Call("useCallback", func(id int) { setSelected.Invoke(id) }, emptyDeps)
	button := react.Call("useRef", nil)
	react.Call("useEffect", func() {
		effects++
		button.Get("current").Set("title", "clicked "+strconv.Itoa(clicks))
	}, js.S{clicks})
	items := make(js.S, count+clicks)
	for id := range items {
		items[id] = jsxKeyed(item, js.M{"id": id, "active": id == selected, "select": sel}, id)
	}
	return jsxs("div", js.M{"children": js.S{
		jsx("button", js.M{
			"ref":      button,
			"onClick":  func() { setClicks.Invoke(func(n int) int { return n + 1 }) },
			"children": clicks,
		}),
		jsx("ul", js.M{"style": js.M{"height": strconv.Itoa(count) + "px"}, "children": items}),
	}})
}

func run(input *js.Object) js.S {
	effects = 0
	host := document.Call("createElement", "div")
	document.Get("body").Call("appendChild", host)
	root := client.Call("createRoot", host)
	defer func() {
		flushSync(func() { root.Call("unmount") })
		host.Call("remove")
	}()
	flushSync(func() { root.Call("render", jsx(app, js.M{"count": input.Get("count").Int()})) })
	out := js.S{host.Get("innerHTML")}
	for i, clicks := 0, input.Get("clicks").Int(); i < clicks; i++ {
		flushSync(func() { host.Call("querySelector", "button").Call("click") })
		items := host.Call("querySelectorAll", "li")
		index := i * 7 % items.Length()
		flushSync(func() { items.Index(index).Call("click") })
		out = append(out, js.S{items.Length(), host.Call("querySelector", ".active").Get("textContent")})
	}
	return append(out, host.Get("innerHTML"), effects)
}

func main() { js.Module.Get("exports").Set("run", run) }
