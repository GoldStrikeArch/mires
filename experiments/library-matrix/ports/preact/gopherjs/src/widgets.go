package main

import "strconv"

// The stateful tree around the table: hooks, context, a form, reordered fragments and errors.

// journal is what effects, lifecycles and refs report to the driver.
var journal []string

func record(entry string) { journal = append(journal, entry) }

func recorder(entry string) cleanup {
	return func() error {
		record(entry)
		return nil
	}
}

var theme = createContext("light")

type branchProps struct {
	path           string
	depth, breadth int
}

var branch *componentType[branchProps]

func init() { branch = function(renderBranch) }

func renderBranch(props *branchProps) (child, error) {
	path, depth := props.path, props.depth
	class := useContext(theme)
	isOpen, setOpen := useState(depth > 1)
	count, add := useReducer(func(sum, step int) int { return sum + step }, 0)
	button := useRef()
	label := useMemo(func() string { return path + "/" + strconv.Itoa(count) }, path, count)
	bump := useCallback(on(func(*event) {
		add(1)
		add(depth)
	}), depth)
	useLayoutEffect(func() (cleanup, error) {
		if isOpen {
			record("open " + path)
		} else {
			record("shut " + path)
		}
		return recorder("toggle " + path), nil
	}, path, isOpen)
	useEffect(func() (cleanup, error) {
		button.current.Set("title", label)
		record("count " + label)
		return recorder("leave " + label), nil
	}, label)

	var branches children
	if isOpen && depth > 0 {
		for i := 0; i < props.breadth; i++ {
			branches = append(branches,
				branch.keyed(idKey(i), &branchProps{path + "." + strconv.Itoa(i), depth - 1, props.breadth}))
		}
	}
	var list child
	if len(branches) > 0 {
		list = h("ul", nil, branches)
	}
	colour, sign := "", "+"
	if isOpen {
		colour, sign = "green", "-"
	}
	return h("li", attributes{{"className", text(class)}, {"style", &style{[]property{
		{"paddingLeft", strconv.Itoa(depth*8) + "px"},
		{"--level", strconv.Itoa(depth)},
		{"color", colour},
	}}}},
		createElement("button", config{ref: button, attributes: attributes{
			{"type", text("button")},
			{"className", text("bump")},
			{"onClick", bump},
		}}, text(label)),
		h("a", attributes{
			{"className", text("toggle")},
			{"aria-expanded", flag(isOpen)},
			{"onClick", on(func(*event) { setOpen(func(isOpen bool) bool { return !isOpen }) })},
		}, text(sign)),
		list), nil
}

type (
	formProps struct{ hint string }
	formState struct {
		text      string
		isChecked bool
		edits     int
	}
	formComponent struct{ base[formProps, formState] }
)

var form = &componentType[formProps]{func(props *formProps) component {
	return &formComponent{newBase(props, formState{})}
}}

func (f *formComponent) componentDidMount() error {
	record("form mounted")
	return nil
}

func (f *formComponent) componentDidUpdate(oldProps *formProps, oldState formState) error {
	record("form " + oldProps.hint + " " + strconv.Itoa(oldState.edits) +
		" > " + f.props.hint + " " + strconv.Itoa(f.state.edits))
	return nil
}

func (f *formComponent) componentWillUnmount() error {
	record("form unmounted")
	return nil
}

func (f *formComponent) edit(event *event) {
	content := event.target.Get("value").String() + "!"
	f.setState(func(state formState) formState {
		state.text = content
		return state
	}, nil)
	f.setState(func(state formState) formState {
		state.edits++
		return state
	}, nil)
}

func (f *formComponent) toggle(*event) {
	f.setState(func(state formState) formState {
		state.isChecked = !state.isChecked
		return state
	}, func() { record("checked") })
}

func (f *formComponent) render() (child, error) {
	state := f.state
	var labelStyle, force value
	var mark child
	if state.isChecked {
		labelStyle = text("color: red")
		mark = h("svg", attributes{{"className", text("mark")}, {"viewBox", text("0 0 8 8")}},
			h("path", attributes{{"d", text("M1 4l2 2 4-4")}}))
	} else {
		labelStyle = &style{[]property{{"color", "blue"}, {"fontWeight", "bold"}}}
		force = on(func(*event) { f.forceUpdate(func() { record("forced") }) })
	}
	return fragment(nil,
		h("input", attributes{
			{"id", text("text")},
			{"type", text("text")},
			{"placeholder", text(f.props.hint)},
			{"value", text(state.text)},
			{"onInput", on(f.edit)},
		}),
		h("input", attributes{
			{"id", text("check")},
			{"type", text("checkbox")},
			{"checked", flag(state.isChecked)},
			{"onChange", on(f.toggle)},
		}),
		h("label", attributes{
			{"id", text("force")},
			{"tabIndex", number(state.edits)},
			{"style", labelStyle},
			{"onClick", force},
		}, text(state.text)),
		mark), nil
}

type empty struct{}

var ghost = function(func(*empty) (child, error) { return nil, nil })

// A groupOrder is compared by address, as Preact compares arrays.
type groupOrder struct{ groups []int }

var allGroups = &groupOrder{[]int{0, 1, 2, 3, 4, 5, 6}}

var trace = &callbackRef{func(list domNode) (cleanup, error) {
	if list != nil {
		record("list attached")
	} else {
		record("list detached")
	}
	return nil, nil
}}

// groups renders keyed fragments of zero to three nodes, sampled and reordered by a click.
var groups = function(func(*empty) (child, error) {
	order, setOrder := useState(allGroups)
	fragments := make(children, len(order.groups))
	for i, group := range order.groups {
		name := strconv.Itoa(group)
		var term, description, note child
		if group%4 == 1 {
			term = ghost.of(&empty{})
		} else {
			term = h("dt", nil, text("term "+name))
		}
		if group%3 != 0 {
			description = h("dd", nil, text("text "+name))
		}
		if group%2 == 0 {
			note = text("(" + name + ")")
		}
		fragments[i] = fragment(idKey(group), term, description, note)
	}
	mix := on(func(*event) {
		setOrder(func(*groupOrder) *groupOrder { return &groupOrder{sample(allGroups.groups, 2)} })
	})
	size := strconv.Itoa(len(order.groups))
	rule := &callbackRef{func(domNode) (cleanup, error) {
		record("rule after " + size)
		return recorder("no rule after " + size), nil
	}}
	return createElement("dl", config{ref: trace},
		h("button", attributes{{"type", text("button")}, {"id", text("mix")}, {"onClick", mix}}, text("mix")),
		fragments,
		createElement("hr", config{ref: rule})), nil
})

type (
	boundaryProps     struct{ content child }
	boundaryState     struct{ err error }
	boundaryComponent struct {
		base[boundaryProps, boundaryState]
	}
)

var boundary = &componentType[boundaryProps]{func(props *boundaryProps) component {
	return &boundaryComponent{newBase(props, boundaryState{})}
}}

func (b *boundaryComponent) stateFromError(_ boundaryState, err error) boundaryState {
	return boundaryState{err}
}

func (b *boundaryComponent) componentDidCatch(err error) error {
	record("caught " + err.Error())
	return nil
}

func (b *boundaryComponent) render() (child, error) {
	if b.state.err == nil {
		return b.props.content, nil
	}
	retry := on(func(*event) {
		b.setState(func(boundaryState) boundaryState { return boundaryState{} }, nil)
	})
	return h("p", attributes{{"role", text("alert")}},
		text(b.state.err.Error()),
		h("button", attributes{
			{"type", text("button")},
			{"className", text("retry")},
			{"onClick", retry},
		}, text("retry"))), nil
}

type fuseKind string

const (
	renderFuse fuseKind = "render"
	layoutFuse fuseKind = "layout"
	effectFuse fuseKind = "effect"
)

type fuseError struct{ kind fuseKind }

func (e fuseError) Error() string { return string(e.kind) + " fuse" }

type fuseProps struct{ kind fuseKind }

// fuse fails on its third click: in the render, the layout effect or the effect.
var fuse = function(func(props *fuseProps) (child, error) {
	kind := props.kind
	heat, setHeat := useState(0)
	blow := func(at fuseKind) error {
		if at == kind && heat == 2 {
			return fuseError{kind}
		}
		return nil
	}
	if err := blow(renderFuse); err != nil {
		return nil, err
	}
	useLayoutEffect(func() (cleanup, error) { return nil, blow(layoutFuse) }, heat)
	useEffect(func() (cleanup, error) { return nil, blow(effectFuse) }, heat)
	return h("button", attributes{
		{"type", text("button")},
		{"className", text("fuse")},
		{"onClick", on(func(*event) { setHeat(func(heat int) int { return heat + 1 }) })},
	}, text(string(kind)+" "+strconv.Itoa(heat))), nil
})
