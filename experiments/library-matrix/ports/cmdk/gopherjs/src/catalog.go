package main

import "strconv"

// The commands of the palette and their generator. A changed catalogue shares the unchanged groups
// with the old one, so nothing changes a slice in place.

type commandKind int

const (
	textChild commandKind = iota
	explicitValue
	elementChild
	commandKinds
)

type headingStyle int

const (
	titleHeading headingStyle = iota
	elementHeading
	missingHeading
)

type command struct {
	id       string
	name     string
	kind     commandKind
	keywords []string
	shortcut string
	disabled bool
}

type commandGroup struct {
	id       string
	title    string
	style    headingStyle
	pinned   bool
	commands []command
}

type catalog struct {
	loose  []command
	groups []*commandGroup
}

func (c *catalog) commands() []command {
	all := append([]command(nil), c.loose...)
	for _, group := range c.groups {
		all = append(all, group.commands...)
	}
	return all
}

func (g *commandGroup) withCommands(commands []command) *commandGroup {
	next := *g
	next.commands = commands
	return &next
}

func added[T any](values []T, value T) []T {
	return append(append(make([]T, 0, len(values)+1), values...), value)
}

func hasCommand(commands []command, id string) bool {
	for _, command := range commands {
		if command.id == id {
			return true
		}
	}
	return false
}

// change applies a function to the list that has the command.
func (c *catalog) change(id string, change func([]command) []command) *catalog {
	next := &catalog{loose: c.loose, groups: append([]*commandGroup(nil), c.groups...)}
	if hasCommand(c.loose, id) {
		next.loose = change(c.loose)
	}
	for n, group := range c.groups {
		if hasCommand(group.commands, id) {
			next.groups[n] = group.withCommands(change(group.commands))
		}
	}
	return next
}

func (c *catalog) withoutCommand(id string) *catalog {
	return c.change(id, func(commands []command) []command {
		var kept []command
		for _, command := range commands {
			if command.id != id {
				kept = append(kept, command)
			}
		}
		return kept
	})
}

func (c *catalog) replaceCommand(next command) *catalog {
	return c.change(next.id, func(commands []command) []command {
		replaced := append([]command(nil), commands...)
		for n := range replaced {
			if replaced[n].id == next.id {
				replaced[n] = next
			}
		}
		return replaced
	})
}

// withCommand adds a command outside the groups (place 0) or to the n-th group (place n).
func (c *catalog) withCommand(place int, extra command) *catalog {
	if place == 0 {
		return &catalog{loose: added(c.loose, extra), groups: c.groups}
	}
	groups := append([]*commandGroup(nil), c.groups...)
	group := groups[place-1]
	groups[place-1] = group.withCommands(added(group.commands, extra))
	return &catalog{loose: c.loose, groups: groups}
}

func (c *catalog) withGroup(group *commandGroup) *catalog {
	return &catalog{loose: c.loose, groups: added(c.groups, group)}
}

func (c *catalog) withoutGroup(id string) *catalog {
	var kept []*commandGroup
	for _, group := range c.groups {
		if group.id != id {
			kept = append(kept, group)
		}
	}
	return &catalog{loose: c.loose, groups: kept}
}

type generator struct {
	random        *random
	distinct      int
	disabledShare int
	blank         bool
	pinned        bool
	nextCommand   int
	nextGroup     int
}

func (g *generator) pick(count int) int { return g.random.below(count) }

func (g *generator) choose(values []string) string { return values[g.pick(len(values))] }

func (g *generator) commandNumber() int {
	n := g.nextCommand
	g.nextCommand++
	return n
}

func (g *generator) nameFor(n int) string {
	verb := g.choose(verbs)
	noun := g.choose(nouns)
	return verb + " " + noun + " " + strconv.Itoa(n%g.distinct)
}

func (g *generator) newName() string { return g.nameFor(g.commandNumber()) }

// newCommand takes its random numbers in the order of program.mjs.
func (g *generator) newCommand() command {
	n := g.commandNumber()
	next := command{id: "c" + strconv.Itoa(n), kind: commandKind(g.pick(int(commandKinds)))}
	if !g.blank || n > 0 {
		next.name = g.nameFor(n)
	}
	next.keywords = make([]string, g.pick(4))
	for i := range next.keywords {
		next.keywords[i] = g.choose(keywords)
	}
	next.shortcut = "Ctrl+" + string(rune('A'+g.pick(26)))
	next.disabled = g.pick(100) < g.disabledShare
	return next
}

func (g *generator) newCommands(count int) []command {
	commands := make([]command, count)
	for i := range commands {
		commands[i] = g.newCommand()
	}
	return commands
}

func (g *generator) newGroup(size int) *commandGroup {
	n := g.nextGroup
	g.nextGroup++
	group := &commandGroup{
		id:     "g" + strconv.Itoa(n),
		title:  g.choose(headings) + " " + strconv.Itoa(n),
		pinned: g.pinned && n == 0,
	}
	switch n % 4 {
	case 1:
		group.style = elementHeading
	case 3:
		group.style = missingHeading
	}
	group.commands = g.newCommands(size)
	return group
}

func (g *generator) newCatalog(commands, groups int) *catalog {
	share := commands / (groups + 1)
	next := &catalog{loose: g.newCommands(commands - share*groups)}
	for i := 0; i < groups; i++ {
		next.groups = append(next.groups, g.newGroup(share))
	}
	return next
}

var verbs = []string{
	"Open", "Close", "Toggle", "New", "Copy", "Find in", "Go to", "Öffnen", "切り替え", "Créer", "Re-run", "Показать",
}

var nouns = []string{
	"File", "Folder", "Terminal", "Settings", "Color Theme", "Größe", "設定", "Emoji 😀 Picker", "Git: Commit",
	"user_name", "C++ Snippet", "İstanbul Office", "src/lib.rs", "Keyboard (All)", `Café "Menu"`, "Split & Join",
}

var keywords = []string{
	"edit", "view", "window", "version control", "New File", "größe", "設定", "search_all", "two-way", " padded ",
}

var headings = []string{"Files", "Ansicht", "ヘルプ", "Git & More", "Settings"}
