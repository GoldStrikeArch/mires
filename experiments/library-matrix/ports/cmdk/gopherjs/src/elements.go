package main

import "github.com/gopherjs/gopherjs/js"

// The host elements of cmdk and of the application.

// attributes are props in the order in which React writes them.
type attributes []attribute

type attribute struct {
	name  string
	value any
}

func (a attributes) object() *js.Object {
	props := object.New()
	for _, attribute := range a {
		props.Set(attribute.name, attribute.value)
	}
	return props
}

// present is a text prop, or undefined for the empty text.
func present(text string) any {
	if text == "" {
		return js.Undefined
	}
	return text
}

// primitive is @radix-ui/react-primitive: a component around each element, which copies its props.
func primitive(tag string) *js.Object {
	return function(func(props *js.Object) node { return jsx(tag, object.Call("assign", object.New(), props)) })
}

var (
	div      = primitive("div")
	inputBox = primitive("input")
)

var hiddenStyle = attributes{
	{"position", "absolute"},
	{"width", "1px"},
	{"height", "1px"},
	{"padding", "0"},
	{"margin", "-1px"},
	{"overflow", "hidden"},
	{"clip", "rect(0, 0, 0, 0)"},
	{"whiteSpace", "nowrap"},
	{"borderWidth", "0"},
}.object()

func rootElement(className string, onKeyDown func(event *js.Object), label string, ids menuIDs, content node) node {
	labelElement := jsx("label", attributes{
		{"cmdk-label", ""},
		{"htmlFor", ids.input},
		{"id", ids.label},
		{"style", hiddenStyle},
		{"children", label},
	}.object())
	return jsxs(div, attributes{
		{"tabIndex", -1},
		{"className", className},
		{"cmdk-root", ""},
		{"onKeyDown", onKeyDown},
		{"children", list(labelElement, content)},
	}.object())
}

// itemHandlers are the pointer handlers of an item, nil for none.
type itemHandlers struct{ pointerMove, click func() }

func handler(f func()) any {
	if f == nil {
		return js.Undefined
	}
	return f
}

func itemElement(ref elementRef, id string, disabled, selected bool, on itemHandlers, content node) node {
	return jsx(div, attributes{
		{"ref", ref.ref},
		{"id", id},
		{"cmdk-item", ""},
		{"role", "option"},
		{"aria-disabled", disabled},
		{"aria-selected", selected},
		{"data-disabled", disabled},
		{"data-selected", selected},
		{"onPointerMove", handler(on.pointerMove)},
		{"onClick", handler(on.click)},
		{"children", content},
	}.object())
}

func groupElement(ref elementRef, className string, hidden bool, heading, items node) node {
	props := attributes{
		{"ref", ref.ref},
		{"className", className},
		{"cmdk-group", ""},
		{"role", "presentation"},
	}
	if hidden {
		props = append(props, attribute{"hidden", true})
	}
	return jsxs(div, append(props, attribute{"children", list(heading, items)}).object())
}

func groupHeadingElement(ref elementRef, id string, heading node) node {
	return jsx("div", attributes{
		{"ref", ref.ref},
		{"cmdk-group-heading", ""},
		{"aria-hidden", true},
		{"id", id},
		{"children", heading},
	}.object())
}

func groupItemsElement(labelledBy string, items node) node {
	return jsx("div", attributes{
		{"cmdk-group-items", ""},
		{"role", "group"},
		{"aria-labelledby", present(labelledBy)},
		{"children", items},
	}.object())
}

func separatorElement() node {
	return jsx(div, attributes{{"cmdk-separator", ""}, {"role", "separator"}}.object())
}

func inputElement(props inputProps, ids menuIDs, active, value string, onChange func(event *js.Object)) node {
	return jsx(inputBox, attributes{
		{"autoFocus", props.autoFocus},
		{"placeholder", props.placeholder},
		{"cmdk-input", ""},
		{"autoComplete", "off"},
		{"autoCorrect", "off"},
		{"spellCheck", false},
		{"aria-autocomplete", "list"},
		{"role", "combobox"},
		{"aria-expanded", true},
		{"aria-controls", ids.list},
		{"aria-labelledby", ids.label},
		{"aria-activedescendant", present(active)},
		{"id", ids.input},
		{"type", "text"},
		{"value", value},
		{"onChange", onChange},
	}.object())
}

func listElement(ref elementRef, maxHeight, active, id string, content node) node {
	return jsx(div, attributes{
		{"ref", ref.ref},
		{"style", attributes{{"maxHeight", maxHeight}, {"overflow", "auto"}}.object()},
		{"cmdk-list", ""},
		{"role", "listbox"},
		{"tabIndex", -1},
		{"aria-activedescendant", present(active)},
		{"aria-label", "Suggestions"},
		{"id", id},
		{"children", content},
	}.object())
}

// listSizerElement gets a new ref function in every render, as in the original, so that React sets it
// again.
func listSizerElement(onRef func(node *js.Object), content node) node {
	return jsx("div", attributes{{"ref", onRef}, {"cmdk-list-sizer", ""}, {"children", content}}.object())
}

func emptyElement(className string, content node) node {
	return jsx(div, attributes{
		{"className", className},
		{"cmdk-empty", ""},
		{"role", "presentation"},
		{"children", content},
	}.object())
}

// textElement is an element of the application, which has nothing but a text.
func textElement(tag, content string) node {
	return jsx(tag, attributes{{"children", content}}.object())
}

func fragmentOf(nodes ...node) node {
	return jsxs(fragment, attributes{{"children", list(nodes...)}}.object())
}
