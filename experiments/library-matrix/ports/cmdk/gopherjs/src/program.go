package main

import (
	"math"
	"strconv"
	"strings"
)

// The user of program.mjs, who types, presses keys, clicks and edits the commands through DOM events.

const (
	hostStyle = "position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif"
	typos     = "etaoinshrdlu-_ .é"
)

type programInput struct {
	seed, salt, commands, groups, distinct, disabled int
	blank, pinned                                    bool
	filter                                           string
	filtering, loop, vim, keyboardOnly               bool
	controlled, controlledSearch                     bool
	recall, length, steps                            int
	script                                           []string
	stride                                           int
	detail                                           bool
}

// stepOutput is a row or, if html is set, the markup after the row before it.
type stepOutput struct {
	row  *row
	html string
}

type row struct {
	op                         string
	typed                      string
	items                      int
	footer                     string
	selected                   optional
	isActive, isEmpty          bool
	scrollTop                  float64
	rendered, selects, changes int
	hash                       int32
}

type user struct {
	input     programInput
	random    *random
	generator *generator
	app       *app
	log       *log
	host      *element
	root      *reactRoot
	box, list *element
	output    []stepOutput
	target    []rune // the characters the user is still going to type
	filtering bool
}

func runProgram(input programInput) []stepOutput {
	u := &user{
		input:  input,
		random: newRandom(input.seed),
		generator: &generator{
			random:        newRandom(input.seed + input.salt),
			distinct:      input.distinct,
			disabledShare: input.disabled,
			blank:         input.blank,
			pinned:        input.pinned,
		},
		app:       &app{},
		log:       &log{},
		host:      createElement("div"),
		filtering: input.filtering,
	}
	u.host.setCSSText(hostStyle)
	documentBody().appendChild(u.host)
	u.root = createRoot(u.host)
	defer u.leave()
	u.play()
	return u.output
}

func (u *user) play() {
	input := u.input
	props := &paletteProps{
		catalog:          u.generator.newCatalog(input.commands, input.groups),
		app:              u.app,
		log:              u.log,
		filter:           commandScore,
		filtering:        input.filtering,
		loop:             input.loop,
		vim:              input.vim,
		keyboardOnly:     input.keyboardOnly,
		pinned:           input.pinned,
		controlled:       input.controlled,
		controlledSearch: input.controlledSearch,
	}
	if input.filter == "words" {
		props.filter = wordFilter
	}
	u.act(func() { u.root.render(renderProgram(props)) })
	u.box, u.list = u.host.query("[cmdk-input]"), u.host.query("[cmdk-list]")

	u.look("mount")
	for n := 0; n < input.steps; n++ {
		op := input.script[n%len(input.script)]
		u.step(op)
		u.look(op)
	}
}

func (u *user) leave() {
	flushSync(u.root.unmount)
	u.host.remove()
}

func (u *user) act(action func()) {
	flushSync(action)
	for i := 0; i < 2; i++ {
		flushSync(u.app.pulse)
	}
}

// What the page shows

func (u *user) look(op string) {
	log := u.log
	items := u.list.queryAll("[cmdk-item]")
	for n := 0; n < len(items); n += u.input.stride {
		log.hash = hashString(mix(log.hash, n), items[n].attribute(valueAttribute).text)
	}
	for _, group := range u.list.queryAll("[cmdk-group]") {
		log.hash = hashString(log.hash, group.attribute(valueAttribute).text)
		if group.hidden() {
			log.hash = mix(log.hash, 1)
		} else {
			log.hash = mix(log.hash, 0)
		}
	}
	next := &row{
		op:        op,
		typed:     u.box.value(),
		items:     len(items),
		footer:    u.host.query("footer").textContent(),
		isEmpty:   u.list.query("[cmdk-empty]") != nil,
		scrollTop: math.Floor(u.list.scrollTop() + 0.5),
		rendered:  log.rendered,
		selects:   log.selects,
		changes:   log.changes,
		hash:      log.hash,
	}
	if selected := u.list.query(`[cmdk-item][aria-selected="true"]`); selected != nil {
		next.selected = selected.attribute(valueAttribute)
		next.isActive = u.box.attribute("aria-activedescendant") == some(selected.id())
	}
	u.output = append(u.output, stepOutput{row: next})
	if u.input.detail {
		u.output = append(u.output, stepOutput{html: normaliseIDs(u.host.innerHTML())})
	}
}

// normaliseIDs numbers React's ids, which count up for the lifetime of the page, by first appearance.
func normaliseIDs(html string) string {
	seen := map[string]int{}
	parts := strings.Split(html, "radix-_r_")
	for i, part := range parts[1:] {
		id, rest, _ := strings.Cut(part, "_")
		if _, ok := seen[id]; !ok {
			seen[id] = len(seen)
		}
		parts[i+1] = "#" + strconv.Itoa(seen[id]) + rest
	}
	return strings.Join(parts, "")
}

// What the user does

// edit replaces the end of the text, as typing, pasting and deleting do, and tells the page.
func (u *user) edit(start int, text string) {
	u.act(func() {
		u.box.setRangeText(text, start, u.typedLength())
		u.box.send(inputEvent())
	})
}

func (u *user) typedLength() int { return len(unitsOf(u.box.value())) }

func (u *user) press(key string, modifier keyModifier) {
	u.act(func() { u.box.send(keyDownEvent(key, modifier)) })
}

func (u *user) point(event domEvent) {
	items := u.list.queryAll("[cmdk-item]")
	if len(items) == 0 {
		return
	}
	limit := len(items)
	if limit > 40 {
		limit = 40
	}
	item := items[u.random.below(limit)]
	u.act(func() { item.send(event) })
}

// chooseTarget takes some of the characters of a command's name, in order: what a user remembers of it.
func (u *user) chooseTarget() []rune {
	commands := u.app.catalog.commands()
	if len(commands) == 0 {
		return []rune{'?'}
	}
	text := commands[u.generator.pick(len(commands))].name
	if u.generator.pick(4) != 0 {
		text = toLower(text)
	}
	var kept []rune
	for _, character := range text {
		if u.generator.pick(100) < u.input.recall {
			kept = append(kept, character)
		}
	}
	if len(kept) == 0 {
		return []rune{'e'}
	}
	if len(kept) > u.input.length {
		kept = kept[:u.input.length]
	}
	return kept
}

func (u *user) change(update func(*catalog) *catalog) {
	u.act(func() { u.app.setCatalog(update) })
}

func (u *user) randomCommand() (chosen command, ok bool) {
	commands := u.app.catalog.commands()
	if len(commands) == 0 {
		return command{}, false
	}
	return commands[u.random.below(len(commands))], true
}

func (u *user) randomPlace() int { return u.random.below(len(u.app.catalog.groups) + 1) }

func (u *user) step(op string) {
	switch op {
	case "type":
		if len(u.target) == 0 {
			u.target = u.chooseTarget()
		}
		character := u.target[0]
		u.target = u.target[1:]
		u.edit(u.typedLength(), string(character))
	case "typo":
		characters := []rune(typos)
		u.edit(u.typedLength(), string(characters[u.generator.pick(len(characters))]))
	case "back":
		characters := []rune(u.box.value())
		if len(characters) > 0 {
			characters = characters[:len(characters)-1]
		}
		u.edit(len(unitsOf(string(characters))), "")
	case "clear":
		u.target = nil
		u.edit(0, "")
	case "paste":
		text := string(u.chooseTarget())
		u.target = nil
		u.edit(0, text)
	case "down":
		u.press("ArrowDown", noModifier)
	case "up":
		u.press("ArrowUp", noModifier)
	case "ctrl-n", "ctrl-p", "ctrl-j", "ctrl-k":
		u.press(strings.TrimPrefix(op, "ctrl-"), ctrlKey)
	case "alt-down":
		u.press("ArrowDown", altKey)
	case "alt-up":
		u.press("ArrowUp", altKey)
	case "meta-down":
		u.press("ArrowDown", metaKey)
	case "meta-up":
		u.press("ArrowUp", metaKey)
	case "home":
		u.press("Home", noModifier)
	case "end":
		u.press("End", noModifier)
	case "enter":
		u.press("Enter", noModifier)
	case "compose":
		u.press("Enter", composing)
	case "letter":
		u.press("n", noModifier)
	case "hover":
		u.point(pointerMoveEvent())
	case "click":
		u.point(clickEvent())
	case "filtering":
		u.filtering = !u.filtering
		next := u.filtering
		u.act(func() { u.app.setFiltering(next) })
	default:
		u.editCatalog(op)
	}
}

func (u *user) editCatalog(op string) {
	switch op {
	case "add":
		added := u.generator.newCommand()
		place := u.randomPlace()
		u.change(func(c *catalog) *catalog { return c.withCommand(place, added) })
	case "remove":
		if chosen, ok := u.randomCommand(); ok {
			u.change(func(c *catalog) *catalog { return c.withoutCommand(chosen.id) })
		}
	case "regroup":
		if chosen, ok := u.randomCommand(); ok {
			place := u.randomPlace()
			u.change(func(c *catalog) *catalog { return c.withoutCommand(chosen.id).withCommand(place, chosen) })
		}
	case "rename":
		if chosen, ok := u.randomCommand(); ok {
			chosen.name = u.generator.newName()
			u.change(func(c *catalog) *catalog { return c.replaceCommand(chosen) })
		}
	case "disable":
		if chosen, ok := u.randomCommand(); ok {
			chosen.disabled = !chosen.disabled
			u.change(func(c *catalog) *catalog { return c.replaceCommand(chosen) })
		}
	case "add-group":
		group := u.generator.newGroup(2)
		u.change(func(c *catalog) *catalog { return c.withGroup(group) })
	case "drop-group":
		if groups := u.app.catalog.groups; len(groups) > 0 {
			id := groups[u.random.below(len(groups))].id
			u.change(func(c *catalog) *catalog { return c.withoutGroup(id) })
		}
	default:
		panic("unknown operation " + op)
	}
}
