package main

import "strconv"

// The table of js-framework-benchmark, its toolbar and its statistics.

type buttonProps struct {
	id    string
	press func()
}

var button = function(func(props *buttonProps) (child, error) {
	return h("button", attributes{
		{"type", text("button")},
		{"className", text("btn")},
		{"id", text(props.id)},
		{"onClick", on(func(*event) { props.press() })},
	}, text(props.id)), nil
})

type toolbarProps struct {
	size        int
	dispatch    func(action action)
	toggleTheme func()
}

var toolbar = function(func(props *toolbarProps) (child, error) {
	buttons := make(children, len(commands))
	for i, command := range commands {
		run := runCommand{command, props.size}
		buttons[i] = button.keyed(nameKey(command), &buttonProps{string(command), func() { props.dispatch(run) }})
	}
	return h("div", attributes{{"className", text("toolbar")}},
		buttons,
		button.of(&buttonProps{"theme", props.toggleTheme})), nil
})

type rowProps struct {
	item       *row
	isSelected bool
	dispatch   func(action action)
}

type tableRowComponent struct {
	base[rowProps, struct{}]
}

var tableRow = &componentType[rowProps]{func(props *rowProps) component {
	return &tableRowComponent{newBase(props, struct{}{})}
}}

func (r *tableRowComponent) shouldComponentUpdate(next *rowProps, _ struct{}) bool {
	return next.item != r.props.item || next.isSelected != r.props.isSelected
}

func (r *tableRowComponent) render() (child, error) {
	item, dispatch := r.props.item, r.props.dispatch
	class := text("")
	if r.props.isSelected {
		class = "danger"
	}
	return h("tr", attributes{{"className", class}},
		h("td", attributes{{"className", text("col-md-1")}}, text(strconv.Itoa(item.id))),
		h("td", attributes{{"className", text("col-md-4")}},
			h("a", attributes{{"onClick", on(func(*event) { dispatch(selectRow{item.id}) })}}, text(item.label))),
		h("td", attributes{{"className", text("col-md-1")}},
			h("a", attributes{{"onClick", on(func(*event) { dispatch(removeRow{item.id}) })}},
				h("span", attributes{
					{"className", text("glyphicon glyphicon-remove")},
					{"aria-hidden", text("true")},
				}))),
		h("td", attributes{{"className", text("col-md-6")}})), nil
}

type statsProps struct{ count, selected int }

// stats renders a list with keys, text, holes and an unkeyed nested list whose element types change.
var stats = function(func(props *statsProps) (child, error) {
	var selected child
	if props.selected != 0 {
		var title value
		if props.selected%2 == 0 {
			title = text("even")
		}
		selected = createElement("i", config{key: nameKey("selected"), attributes: attributes{{"title", title}}},
			text("row "), text(strconv.Itoa(props.selected)))
	}
	var digits children
	for _, digit := range strconv.Itoa(props.count + props.selected) {
		tag := "s"
		if (digit-'0')%2 == 0 {
			tag = "u"
		}
		digits = append(digits, h(tag, nil, text(string(digit))))
	}
	return children{
		createElement("b", config{key: nameKey("count")}, text(strconv.Itoa(props.count))),
		text(" rows"),
		selected,
		nil,
		digits,
	}, nil
})
