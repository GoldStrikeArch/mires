package main

import (
	"strconv"
	"strings"
)

// The application of program.mjs: a command palette over a catalogue in state.

// log is what the rows report: renders of item contents, selections and value changes.
type log struct {
	rendered, selects, changes int
	hash                       int32
}

// app is the state of the latest render, for the user that the program plays.
type app struct {
	catalog      *catalog
	setCatalog   func(update func(current *catalog) *catalog)
	setFiltering func(filtering bool)
	pulse        func()
}

type paletteProps struct {
	catalog          *catalog
	app              *app
	log              *log
	filter           filterFunc
	filtering        bool
	loop             bool
	vim              bool
	keyboardOnly     bool
	pinned           bool
	controlled       bool
	controlledSearch bool
}

// wordFilter is a filter an application might pass instead of commandScore: every typed word must
// occur.
func wordFilter(value, search string, keywords []string) float64 {
	words := strings.Fields(toLower(search))
	matches := func(text string) bool {
		text = toLower(text)
		for _, word := range words {
			if !strings.Contains(text, word) {
				return false
			}
		}
		return true
	}
	if matches(value) {
		return 1
	}
	for _, keyword := range keywords {
		if matches(keyword) {
			return 0.5
		}
	}
	return 0
}

type labelProps struct {
	command command
	log     *log
}

var commandLabel = newComponent(func(props labelProps) node {
	props.log.rendered++
	return fragmentOf(textElement("span", props.command.name), textElement("kbd", props.command.shortcut))
})

var noResults = newComponent(func(struct{}) node { return text("No command matches “" + useSearch() + "”") })

var commandCount = newComponent(func(struct{}) node {
	count := useCommandState(func(state *menuState) float64 { return float64(state.count) })
	return textElement("footer", strconv.Itoa(int(count))+" commands")
})

// listBuilder makes the children of the list.
type listBuilder struct {
	log      *log
	onSelect func(value string)
}

func (b listBuilder) item(c command) node {
	props := itemProps{disabled: c.disabled, onSelect: b.onSelect}
	if c.kind == textChild {
		props.children = text(c.name)
	} else {
		props.children = commandLabel.with(labelProps{c, b.log})
		props.keywords = c.keywords
	}
	if c.kind == explicitValue {
		props.value = some(c.name + " ")
	}
	return commandItem.keyed(c.id, props)
}

func (b listBuilder) items(commands []command) []node {
	items := make([]node, len(commands))
	for i, command := range commands {
		items[i] = b.item(command)
	}
	return items
}

func (b listBuilder) group(g *commandGroup) node {
	props := groupProps{forceMount: g.pinned, className: "group", children: list(b.items(g.commands)...)}
	switch g.style {
	case titleHeading:
		props.heading = text(g.title)
	case elementHeading:
		props.heading = textElement("strong", g.title)
	}
	return commandGroupBox.keyed(g.id, props)
}

func (b listBuilder) children(c *catalog, pinned bool) node {
	empty := emptyProps{className: "empty", children: noResults.with(struct{}{})}
	children := []node{commandEmpty.keyed("empty", empty)}
	children = append(children, b.items(c.loose)...)
	children = append(children, commandSeparator.keyed("separator", separatorProps{pinned}))
	for _, group := range c.groups {
		children = append(children, b.group(group))
	}
	return list(children...)
}

var palette = newComponent(func(props *paletteProps) node {
	log := props.log
	catalog := useState(func() *catalog { return props.catalog })
	filtering, setFiltering := usePlainState(props.filtering)
	value, setValue := usePlainState("")
	search, setSearch := usePlainState("")
	props.app.catalog, props.app.setCatalog, props.app.setFiltering = catalog.value, catalog.update, setFiltering

	// The log and the options of the application stay the same, so they are no dependencies.
	onValueChange := useMemo(func() func(string) {
		return func(next string) {
			log.changes++
			setValue(next)
		}
	})
	onSearchChange := useMemo(func() func(string) { return setSearch })
	onSelect := useMemo(func() func(string) {
		return func(selected string) {
			log.selects++
			log.hash = hashString(log.hash, selected)
		}
	})
	items := useMemo(func() node {
		return listBuilder{log, onSelect}.children(catalog.value, props.pinned)
	}, catalog.box, onSelect)

	options := menuOptions{
		onValueChange:           onValueChange,
		filter:                  props.filter,
		shouldFilter:            filtering,
		loop:                    props.loop,
		disablePointerSelection: props.keyboardOnly,
		vimBindings:             props.vim,
	}
	if props.controlled {
		options.value = some(value)
	}
	input := inputProps{onValueChange: onSearchChange, placeholder: "Type a command", autoFocus: true}
	if props.controlledSearch {
		input.value = some(search)
	}
	return commandRoot.with(rootProps{
		label:     "Command palette",
		className: "palette",
		options:   options,
		children: list(
			commandInput.keyed("input", input),
			commandList.keyed("list", listProps{maxHeight: "400px", children: items}),
			commandCount.keyed("count", struct{}{}),
		),
	})
})

// pulse is an update that takes the ones waiting from passive effects along.
var pulse = newComponent(func(app *app) node {
	set := react.Call("useState", 0).Index(1)
	app.pulse = func() { set.Invoke(func(count int) int { return count + 1 }) }
	return nil
})

func renderProgram(props *paletteProps) node {
	return fragmentOf(palette.with(props), pulse.with(props.app))
}
