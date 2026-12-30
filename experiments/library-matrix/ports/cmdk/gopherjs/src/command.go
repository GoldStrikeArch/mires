package main

import (
	"strconv"
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

// The components of a command menu and the hooks they share.

var menuContext = newContext[*menu]()

func useMenu() *menu {
	m, ok := menuContext.use()
	if !ok {
		panic("a part of a command menu needs a root")
	}
	return m
}

// useAsRef keeps the value of the latest committed render.
func useAsRef[T any](value T) *ref[T] {
	latest := useRef(value)
	useLayoutEffectAlways(func() { latest.current = value })
	return latest
}

// useRadixID is @radix-ui/react-id.
func useRadixID() string { return "radix-" + useID() }

// useCommandState runs a selector against the state of the menu.
func useCommandState[T plain](selector func(state *menuState) T) T {
	m := useMenu()
	return useSyncExternalStore(m.listeners, func() T { return selector(&m.state) })
}

func useSearch() string { return useCommandState(func(s *menuState) string { return s.search }) }

func useSelectedItemID() string {
	return useCommandState(func(s *menuState) string { return s.selectedItemID })
}

// useValue tells the menu the value of an item or a group: its text, else the rendered text of source.
func useValue(id string, element elementRef, text optional, source elementRef, keywords []string) *ref[optional] {
	current := useRef(optional{})
	m := useMenu()
	useLayoutEffectAlways(func() {
		value := current.current
		if text.isSet {
			value = some(strings.TrimSpace(text.text))
		} else if source := source.current(); source != nil {
			value = some(strings.TrimSpace(source.textContent()))
		}
		trimmed := make([]string, len(keywords))
		for i, keyword := range keywords {
			trimmed[i] = strings.TrimSpace(keyword)
		}
		m.setText(id, value, trimmed)
		if element := element.current(); element != nil {
			if value.isSet {
				element.setAttribute(valueAttribute, value.text)
			} else {
				// A group without a heading has no value, which upstream writes so.
				element.setAttribute(valueAttribute, "undefined")
			}
		}
		current.current = value
	})
	return current
}

type rootProps struct {
	label, className string
	options          menuOptions
	children         node
}

var commandRoot = newComponent(func(props rootProps) node {
	options := props.options
	ids := menuIDs{list: useRadixID(), label: useRadixID(), input: useRadixID()}
	renderer, scheduled := useRenderer()
	created := useRef[*js.Object](nil)
	if created.current == nil {
		created.current = box(newMenu(options, ids, renderer))
	}
	m := unbox[*menu](created.current)

	useLayoutEffectAlways(func() { m.options = options })
	useLayoutEffect(func() func() {
		m.runTasks()
		return nil
	}, scheduled)
	useLayoutEffect(func() func() {
		if options.value.isSet {
			m.state.value = some(strings.TrimSpace(options.value.text))
			m.emit()
		}
		return nil
	}, options.value.isSet, options.value.text)
	useLayoutEffect(func() func() {
		m.schedule(scrollOnMount, m.scrollToSelected)
		return nil
	})

	onKeyDown := func(event *js.Object) { m.onKeyDown(keyEvent{event}) }
	content := menuContext.provide(created.current, props.children)
	return rootElement(props.className, onKeyDown, props.label, m.ids, content)
})

// memberOf is what a group tells its items.
type memberOf struct {
	id         string
	forceMount bool
}

var groupContext = newContext[memberOf]()

// showsAll tells whether every item and group shows, whatever its score is.
func (m *menu) showsAll(state *menuState, forceMount bool) bool {
	return forceMount || !m.options.shouldFilter || state.search == ""
}

type itemProps struct {
	value    optional
	keywords []string
	disabled bool
	onSelect func(value string)
	children node
}

// Snapshots of the selection, as an item sees it. Every item renders when the selection goes or comes
// back.
const (
	nothingSelected = ""
	itemSelected    = "this"
	otherSelected   = "other"
)

var commandItem = newComponent(func(props itemProps) node {
	disabled := props.disabled
	id := useRadixID()
	element := useElementRef()
	group, _ := groupContext.use()
	m := useMenu()
	onSelect := useAsRef(props.onSelect)
	useLayoutEffect(func() func() {
		if group.forceMount {
			return nil
		}
		return m.addItem(id, group.id)
	}, group.forceMount)
	text := props.value
	if !text.isSet {
		text = textOf(props.children)
	}
	value := useValue(id, element, text, element, props.keywords)

	selected := useCommandState(func(state *menuState) string {
		switch {
		case state.value.text == "":
			return nothingSelected
		case state.value == value.current:
			return itemSelected
		default:
			return otherSelected
		}
	})
	render := useCommandState(func(state *menuState) bool {
		return m.showsAll(state, group.forceMount) || m.isShown(id)
	})

	selectThis := func() { m.setValue(value.current, false) }
	choose := func() {
		selectThis()
		onSelect.current(value.current.text)
	}
	useEffect(func() func() {
		element := element.current()
		if element == nil || disabled {
			return nil
		}
		return element.listen(selectEvent, choose)
	}, render, props.onSelect, disabled)

	if !render {
		return nil
	}
	var on itemHandlers
	if !disabled {
		on.click = choose
		if !m.options.disablePointerSelection {
			on.pointerMove = selectThis
		}
	}
	return itemElement(element, id, disabled, selected == itemSelected, on, props.children)
})

type groupProps struct {
	heading    node // nil for none
	forceMount bool
	className  string
	children   node
}

var commandGroupBox = newComponent(func(props groupProps) node {
	id := useRadixID()
	element := useElementRef()
	headingElement := useElementRef()
	headingID := useRadixID()
	m := useMenu()
	render := useCommandState(func(state *menuState) bool {
		return m.showsAll(state, props.forceMount) || state.groups.has(id)
	})

	useLayoutEffect(func() func() { return m.addGroup(id) })
	useValue(id, element, textOf(props.heading), headingElement, nil)
	member := useBox(func() memberOf { return memberOf{id, props.forceMount} }, props.forceMount)

	var heading node
	labelledBy := ""
	if props.heading != nil {
		heading = groupHeadingElement(headingElement, headingID, props.heading)
		labelledBy = headingID
	}
	items := groupItemsElement(labelledBy, groupContext.provide(member, props.children))
	return groupElement(element, props.className, !render, heading, items)
})

type separatorProps struct{ alwaysRender bool }

var commandSeparator = newComponent(func(props separatorProps) node {
	render := useCommandState(func(state *menuState) bool { return state.search == "" })
	if !props.alwaysRender && !render {
		return nil
	}
	return separatorElement()
})

type inputProps struct {
	value         optional
	onValueChange func(value string)
	placeholder   string
	autoFocus     bool
}

var commandInput = newComponent(func(props inputProps) node {
	m := useMenu()
	search := useSearch()
	active := useSelectedItemID()

	useEffect(func() func() {
		if props.value.isSet {
			m.setSearch(props.value.text)
		}
		return nil
	}, props.value.isSet, props.value.text)

	value := search
	if props.value.isSet {
		value = props.value.text
	}
	return inputElement(props, m.ids, active, value, func(event *js.Object) {
		typed := elementOf(event.Get("target")).value()
		if !props.value.isSet {
			m.setSearch(typed)
		}
		props.onValueChange(typed)
	})
})

// publishHeight keeps the height of content in a style property of wrapper.
func publishHeight(content, wrapper *element) (stop func()) {
	frame := 0
	unobserve := observeSize(content, func() {
		frame = requestAnimationFrame(func() {
			height := strconv.FormatFloat(float64(content.offsetHeight()), 'f', 1, 64)
			wrapper.setStyleProperty("--cmdk-list-height", height+"px")
		})
	})
	return func() {
		cancelAnimationFrame(frame)
		unobserve()
	}
}

type listProps struct {
	maxHeight string
	children  node
}

var commandList = newComponent(func(props listProps) node {
	wrapper := useElementRef()
	height := useElementRef()
	active := useSelectedItemID()
	m := useMenu()
	useEffect(func() func() {
		content, wrapper := height.current(), wrapper.current()
		if content == nil || wrapper == nil {
			return nil
		}
		return publishHeight(content, wrapper)
	})
	onRef := func(node *js.Object) {
		height.set(node)
		m.list = elementOf(node)
	}
	return listElement(wrapper, props.maxHeight, active, m.ids.list, listSizerElement(onRef, props.children))
})

type emptyProps struct {
	className string
	children  node
}

var commandEmpty = newComponent(func(props emptyProps) node {
	render := useCommandState(func(state *menuState) bool { return state.count == 0 })
	if !render {
		return nil
	}
	return emptyElement(props.className, props.children)
})
