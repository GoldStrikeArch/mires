package main

import (
	"cmp"
	"math"
	"slices"
)

// The state of a command menu, its scheduled work and the selection in the DOM.

const (
	groupSelector        = `[cmdk-group=""]`
	groupItemsSelector   = `[cmdk-group-items=""]`
	groupHeadingSelector = `[cmdk-group-heading=""]`
	itemSelector         = `[cmdk-item=""]`
	selectedItemSelector = itemSelector + `[aria-selected="true"]`
	validItemSelector    = itemSelector + `:not([aria-disabled="true"])`
	selectEvent          = "cmdk-item-select"
	valueAttribute       = "data-value"
)

// optional is a text that can be absent.
type optional struct {
	text  string
	isSet bool
}

func some(text string) optional { return optional{text: text, isSet: true} }

// filterFunc rates a value and its keywords for a search. Zero hides the item.
type filterFunc func(value, search string, keywords []string) float64

type menuOptions struct {
	value                   optional // the selected value, if the application controls it
	onValueChange           func(value string)
	filter                  filterFunc
	shouldFilter            bool
	loop                    bool
	disablePointerSelection bool
	vimBindings             bool
}

type menuState struct {
	search         string
	value          optional
	selectedItemID string // empty for none
	count          int
	scores         map[string]float64 // by item
	groups         stringSet          // the groups with a visible item
}

type menuIDs struct{ list, label, input string }

type stringSet map[string]struct{}

func (s stringSet) add(value string) { s[value] = struct{}{} }

func (s stringSet) has(value string) bool {
	_, ok := s[value]
	return ok
}

type itemText struct {
	value    string
	keywords []string
}

// taskKind names work for the next layout effect. There is one task of each kind at most.
type taskKind int

const (
	selectFirst taskKind = iota
	sortRescored
	addItems
	removeItem
	scrollToSelected
	scrollOnMount
	reportSelected
)

type direction int

const (
	next     direction = 1
	previous direction = -1
)

type menu struct {
	state     menuState
	options   menuOptions
	ids       menuIDs
	list      *element
	renderer  renderer // renders the root again, whose effect runs the tasks
	items     stringSet
	groups    map[string]stringSet
	texts     map[string]itemText
	listeners listenerSet
	tasks     map[taskKind]func()
	taskOrder []taskKind // the keys of tasks as they came, because a Go map has no order
}

func newMenu(options menuOptions, ids menuIDs, renderer renderer) *menu {
	return &menu{
		state:     menuState{value: some(options.value.text), scores: map[string]float64{}, groups: stringSet{}},
		options:   options,
		ids:       ids,
		renderer:  renderer,
		items:     stringSet{},
		groups:    map[string]stringSet{},
		texts:     map[string]itemText{},
		listeners: newListenerSet(),
		tasks:     map[taskKind]func(){},
	}
}

// The store

func (m *menu) emit() { m.listeners.call() }

func (m *menu) setSearch(search string) {
	if m.state.search == search {
		return
	}
	m.state.search = search
	m.filterItems()
	m.sort()
	m.schedule(selectFirst, m.selectFirstItem)
	m.emit()
}

func (m *menu) setValue(value optional, scroll bool) {
	if m.state.value == value {
		return
	}
	m.state.value = value
	m.focusInput()
	m.schedule(reportSelected, m.reportSelected)
	if scroll {
		m.schedule(scrollToSelected, m.scrollToSelected)
	}
	if m.options.value.isSet {
		m.options.onValueChange(value.text)
	} else {
		m.emit()
	}
}

func (m *menu) reportSelected() {
	m.state.selectedItemID = ""
	if item := m.selected(); item != nil {
		m.state.selectedItemID = item.id()
	}
	m.emit()
}

func (m *menu) focusInput() {
	active := activeElement()
	if active == nil || !(active.hasAttribute("cmdk-input") || active.hasAttribute("cmdk-root")) {
		return
	}
	target := elementByID(m.ids.input)
	if target == nil {
		target = elementByID(m.ids.list)
	}
	if target != nil {
		target.focus()
	}
}

// Scheduled work

func (m *menu) schedule(kind taskKind, run func()) {
	if _, ok := m.tasks[kind]; !ok {
		m.taskOrder = append(m.taskOrder, kind)
	}
	m.tasks[kind] = run
	m.renderer.renderAgain()
}

// runTasks also runs the tasks that a task adds. One that takes the place of a finished task is lost.
func (m *menu) runTasks() {
	for i := 0; i < len(m.taskOrder); i++ {
		m.tasks[m.taskOrder[i]]()
	}
	m.tasks, m.taskOrder = map[taskKind]func(){}, nil
}

// Items and groups

func (m *menu) setText(id string, value optional, keywords []string) {
	known, ok := m.texts[id]
	if !value.isSet || ok && known.value == value.text {
		return
	}
	m.texts[id] = itemText{value.text, keywords}
	m.state.scores[id] = m.score(value.text, keywords)
	m.schedule(sortRescored, m.sortRescored)
}

func (m *menu) sortRescored() {
	m.sort()
	m.emit()
}

// addItem returns the function that removes the item. The group is empty for none.
func (m *menu) addItem(id, group string) (remove func()) {
	m.items.add(id)
	if group != "" {
		m.membersOf(group).add(id)
	}
	m.schedule(addItems, m.showAddedItems)
	return func() { m.removeItem(id) }
}

func (m *menu) showAddedItems() {
	m.filterItems()
	m.sort()
	if m.state.value.text == "" {
		m.selectFirstItem()
	}
	m.emit()
}

func (m *menu) removeItem(id string) {
	delete(m.texts, id)
	delete(m.items, id)
	delete(m.state.scores, id)
	selected := m.selected()
	m.schedule(removeItem, func() {
		m.filterItems()
		if selected != nil && selected.id() == id {
			m.selectFirstItem()
		}
		m.emit()
	})
}

func (m *menu) membersOf(group string) stringSet {
	members, ok := m.groups[group]
	if !ok {
		members = stringSet{}
		m.groups[group] = members
	}
	return members
}

// addGroup returns the function that removes the group.
func (m *menu) addGroup(id string) (remove func()) {
	m.membersOf(id)
	return func() {
		delete(m.texts, id)
		delete(m.groups, id)
	}
}

// Scores, filtering and order

func (m *menu) score(value string, keywords []string) float64 {
	if value == "" {
		return 0
	}
	return m.options.filter(value, m.state.search, keywords)
}

func (m *menu) isIdle() bool { return m.state.search == "" || !m.options.shouldFilter }

func (m *menu) scoreOf(item *element) float64 { return m.state.scores[item.id()] }

func (m *menu) isShown(id string) bool { return m.state.scores[id] > 0 }

func (m *menu) filterItems() {
	if m.isIdle() {
		m.state.count = len(m.items)
		return
	}
	m.state.groups = stringSet{}
	count := 0
	for id := range m.items {
		value := m.texts[id].value
		keywords := m.texts[id].keywords
		rank := m.score(value, keywords)
		m.state.scores[id] = rank
		if rank > 0 {
			count++
		}
	}
	for id, members := range m.groups {
		for item := range members {
			if m.isShown(item) {
				m.state.groups.add(id)
				break
			}
		}
	}
	m.state.count = count
}

// sort moves the items into the order of their scores, and the groups into that of their best items.
func (m *menu) sort() {
	if m.isIdle() || m.list == nil {
		return
	}
	type rankedGroup struct {
		id   string
		best float64
	}
	var groups []rankedGroup
	for id := range m.state.groups {
		best := 0.0
		for item := range m.groups[id] {
			best = math.Max(m.state.scores[item], best)
		}
		groups = append(groups, rankedGroup{id, best})
	}

	items := m.validItems()
	slices.SortStableFunc(items, func(a, b *element) int { return cmp.Compare(m.scoreOf(b), m.scoreOf(a)) })
	for _, item := range items {
		parent := item.closest(groupItemsSelector)
		if parent == nil {
			parent = m.list
		}
		child := item
		if !item.parent().is(parent) {
			child = item.closest(groupItemsSelector + " > *")
		}
		if child != nil {
			parent.appendChild(child)
		}
	}

	slices.SortStableFunc(groups, func(a, b rankedGroup) int { return cmp.Compare(b.best, a.best) })
	for _, group := range groups {
		selector := groupSelector + "[" + valueAttribute + `="` + encodeURIComponent(group.id) + `"]`
		if element := m.list.query(selector); element != nil {
			element.parent().appendChild(element)
		}
	}
}

// The selection

func (m *menu) selected() *element {
	if m.list == nil {
		return nil
	}
	return m.list.query(selectedItemSelector)
}

func (m *menu) validItems() []*element {
	if m.list == nil {
		return nil
	}
	return m.list.queryAll(validItemSelector)
}

func (m *menu) selectFirstItem() {
	for _, item := range m.validItems() {
		if item.attribute("aria-disabled").text != "true" {
			value := item.attribute(valueAttribute)
			value.isSet = value.text != ""
			m.setValue(value, true)
			return
		}
	}
	m.setValue(optional{}, true)
}

func (m *menu) scrollToSelected() {
	item := m.selected()
	if item == nil {
		return
	}
	if parent := item.parent(); parent != nil && parent.firstChild().is(item) {
		// The first item of a group: the heading should be in view too.
		if group := item.closest(groupSelector); group != nil {
			if heading := group.query(groupHeadingSelector); heading != nil {
				heading.scrollToNearest()
			}
		}
	}
	item.scrollToNearest()
}

func (m *menu) selectItem(item *element) {
	if item != nil {
		m.setValue(item.attribute(valueAttribute), true)
	}
}

// selectEnd counts the items and then queries them again, as cmdk does.
func (m *menu) selectEnd(towards direction) {
	index := 0
	if towards == next {
		index = len(m.validItems()) - 1
	}
	if items := m.validItems(); index >= 0 && index < len(items) {
		m.selectItem(items[index])
	}
}

func (m *menu) selectBeside(towards direction) {
	selected := m.selected()
	items := m.validItems()
	index := -1
	for n, item := range items {
		if item.is(selected) {
			index = n
			break
		}
	}
	index += int(towards)
	if count := len(items); m.options.loop && count > 0 {
		if index < 0 {
			index = count - 1
		} else if index == count {
			index = 0
		}
	}
	if index >= 0 && index < len(items) {
		m.selectItem(items[index])
	}
}

func siblingGroup(group *element, towards direction) *element {
	step := (*element).nextSibling
	if towards == previous {
		step = (*element).previousSibling
	}
	for sibling := step(group); sibling != nil; sibling = step(sibling) {
		if sibling.matches(groupSelector) {
			return sibling
		}
	}
	return nil
}

func (m *menu) selectInNextGroup(towards direction) {
	if selected := m.selected(); selected != nil {
		for group := selected.closest(groupSelector); group != nil; {
			group = siblingGroup(group, towards)
			if group == nil {
				break
			}
			if item := group.query(validItemSelector); item != nil {
				m.selectItem(item)
				return
			}
		}
	}
	m.selectBeside(towards)
}

func (m *menu) move(event keyEvent, towards direction) {
	event.preventDefault()
	switch {
	case event.metaKey():
		m.selectEnd(towards)
	case event.altKey():
		m.selectInNextGroup(towards)
	default:
		m.selectBeside(towards)
	}
}

func (m *menu) onKeyDown(event keyEvent) {
	if event.defaultPrevented() || event.isComposing() {
		return
	}
	isVimKey := m.options.vimBindings && event.ctrlKey()
	switch event.key() {
	case "ArrowDown":
		m.move(event, next)
	case "ArrowUp":
		m.move(event, previous)
	case "n", "j":
		if isVimKey {
			m.move(event, next)
		}
	case "p", "k":
		if isVimKey {
			m.move(event, previous)
		}
	case "Home":
		event.preventDefault()
		m.selectEnd(previous)
	case "End":
		event.preventDefault()
		m.selectEnd(next)
	case "Enter":
		event.preventDefault()
		if item := m.selected(); item != nil {
			item.dispatch(selectEvent)
		}
	}
}
