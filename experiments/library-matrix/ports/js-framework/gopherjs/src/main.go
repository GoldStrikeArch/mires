// The keyed `react-hooks` entry of js-framework-benchmark in Go: the four components and the driver
// of libraries/js-framework/reference.mjs.
package main

import "github.com/gopherjs/gopherjs/js"

// React treats these props as opaque. MakeWrapper passes the Go pointers back to the
// components and the comparator, so unchanged rows retain their identity.
type rowProps struct {
	item     *rowData
	selected bool
	dispatch *js.Object
}

type buttonProps struct {
	id, title string
	cb        func()
}

type jumbotronProps struct{ dispatch *js.Object }

func send(dispatch *js.Object, kind actionKind, id int) {
	dispatch.Invoke(js.MakeWrapper(&tableAction{kind, id}))
}

var row = react.Call("memo", renderRow, sameRow)

func renderRow(props *rowProps) *js.Object {
	item, dispatch := props.item, props.dispatch
	class := ""
	if props.selected {
		class = "danger"
	}
	selectLink := object.New()
	selectLink.Set("onClick", func() { send(dispatch, actionSelect, item.id) })
	selectLink.Set("children", item.label)
	removeLink := object.New()
	removeLink.Set("onClick", func() { send(dispatch, actionRemove, item.id) })
	removeLink.Set("children", icon("glyphicon glyphicon-remove"))
	last := object.New()
	last.Set("className", "col-md-6")
	return tags("tr", class, array.Call("of",
		tag("td", "col-md-1", item.id),
		tag("td", "col-md-4", runtime.Call("jsx", "a", selectLink)),
		tag("td", "col-md-1", runtime.Call("jsx", "a", removeLink)),
		runtime.Call("jsx", "td", last),
	))
}

func sameRow(prev, next *rowProps) bool {
	return prev.selected == next.selected && prev.item == next.item
}

func renderButton(props *buttonProps) *js.Object {
	html := object.New()
	html.Set("type", "button")
	html.Set("className", "btn btn-primary btn-block")
	html.Set("id", props.id)
	html.Set("onClick", props.cb)
	html.Set("children", props.title)
	return tag("div", "col-sm-6 smallpad", runtime.Call("jsx", "button", html))
}

var jumbotron = react.Call("memo", renderJumbotron, always)

func always(prev, next *jumbotronProps) bool { return true }

func renderJumbotron(props *jumbotronProps) *js.Object {
	dispatch := props.dispatch
	title := object.New()
	title.Set("children", "React Hooks keyed")
	action := func(id, title string, kind actionKind) *js.Object {
		return jsx(renderButton, js.MakeWrapper(&buttonProps{id, title, func() { send(dispatch, kind, 0) }}))
	}
	return tag("div", "jumbotron", tags("div", "row", array.Call("of",
		tag("div", "col-md-6", runtime.Call("jsx", "h1", title)),
		tag("div", "col-md-6", tags("div", "row", array.Call("of",
			action("run", "Create 1,000 rows", actionRun),
			action("runlots", "Create 10,000 rows", actionRunLots),
			action("add", "Append 1,000 rows", actionAdd),
			action("update", "Update every 10th row", actionUpdate),
			action("clear", "Clear", actionClear),
			action("swaprows", "Swap Rows", actionSwapRows),
		))),
	)))
}

var initialState = js.MakeWrapper(&tableState{})

func reducer(state *tableState, action *tableAction) *js.Object {
	return js.MakeWrapper(reduce(state, action))
}

func renderMain(_ *js.Object) *js.Object {
	hook := react.Call("useReducer", reducer, initialState)
	state, dispatch := hook.Index(0).Interface().(*tableState), hook.Index(1)
	elements := array.New(len(state.data))
	for i, item := range state.data {
		props := &rowProps{item, state.selected == item.id, dispatch}
		elements.SetIndex(i, jsxKeyed(row, js.MakeWrapper(props), item.id))
	}
	tbody := object.New()
	tbody.Set("children", elements)
	return tags("div", "container", array.Call("of",
		jsx(jumbotron, js.MakeWrapper(&jumbotronProps{dispatch})),
		tag("table", "table table-hover table-striped test-data", runtime.Call("jsx", "tbody", tbody)),
		icon("preloadicon glyphicon glyphicon-remove"),
	))
}

func run(input *js.Object) js.S {
	seed, salt := input.Get("seed").Int(), input.Get("salt").Int()
	reset(int32(seed+salt), 1+salt, input.Get("rows").Int())
	pick := &mulberry32{int32(seed)}
	detail := input.Get("detail").Bool()
	host := document.Call("createElement", "div")
	document.Get("body").Call("appendChild", host)
	root := client.Call("createRoot", host)
	defer func() {
		flushSync(func() { root.Call("unmount") })
		host.Call("remove")
	}()
	click := func(node *js.Object) { flushSync(func() { node.Call("click") }) }
	flushSync(func() { root.Call("render", jsx(renderMain, object.New())) })
	out := js.S{}
	if detail {
		out = append(out, host.Get("innerHTML"))
	}
	body := host.Call("querySelector", "tbody")
	child := func(index int) *js.Object { return body.Get("children").Index(index) }
	script := input.Get("script")
	for repeat := input.Get("repeat").Int(); repeat > 0; repeat-- {
		for step := 0; step < script.Length(); step++ {
			op := script.Index(step).String()
			if op == "select" || op == "remove" {
				if count := body.Get("childElementCount").Int(); count > 0 {
					links := child(int(pick.next()*float64(count))).Call("querySelectorAll", "a")
					if op == "select" {
						click(links.Index(0))
					} else {
						click(links.Index(1))
					}
				}
			} else {
				click(host.Call("querySelector", "#"+op))
			}
			count := body.Get("childElementCount").Int()
			if count == 0 {
				out = append(out, js.S{0})
			} else {
				out = append(out, js.S{count, child(0).Get("textContent"), child(count / 2).Get("textContent"),
					child(count - 1).Get("textContent"), body.Call("querySelectorAll", ".danger").Length()})
			}
			if detail {
				out = append(out, host.Get("innerHTML"))
			}
		}
	}
	return out
}

func main() { js.Module.Get("exports").Set("run", run) }
