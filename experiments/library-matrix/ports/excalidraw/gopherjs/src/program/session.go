// Package program is the seeded session of libraries/excalidraw/program.mjs.
package program

import (
	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/history"
	"matrix/excalidraw/src/scene"
)

// Input is one input of the corpus.
type Input struct {
	Seed, Shapes, Steps int
	Spread, Marquee     float64
	Moves               int
	Prefix              string
	Weights             []int
}

type Output struct {
	Counts, Hashes []int
	Hash           int
	Visible        int
	Bounds         geometry.Bounds
	Undo, Redo     int
	Elements       []*element.Element
	Selected       []*element.Element
}

type action int

// The actions are in the order of the weights.
const (
	click action = iota
	marquee
	drag
	resize
	rotate
	group
	ungroup
	reorder
	create
	restyle
	remove
	undo
	redo
)

func nextAction(random *mulberry32, weights []int) action {
	total := 0
	for _, weight := range weights {
		total += weight
	}
	rest, i := random.below(total), 0
	for ; rest >= weights[i]; i++ {
		rest -= weights[i]
	}
	return action(i)
}

func perform(action action, ed *editor, h *history.History) []*element.Element {
	if action == undo || action == redo {
		travel := h.Undo
		if action == redo {
			travel = h.Redo
		}
		if !travel() {
			return nil
		}
		ed.clearSelection()
		return ed.scene.Visible()
	}
	if action != create && len(ed.scene.Visible()) == 0 {
		return nil
	}
	var elements []*element.Element
	switch action {
	case click:
		return ed.click()
	case marquee:
		return ed.marquee()
	case drag:
		elements = ed.drag()
	case resize:
		elements = ed.resize()
	case rotate:
		elements = ed.rotate()
	case group:
		elements = ed.group()
	case ungroup:
		elements = ed.ungroup()
	case reorder:
		elements = ed.reorder()
	case create:
		elements = ed.create()
	case restyle:
		elements = ed.restyle()
	case remove:
		elements = ed.remove()
	}
	h.Record()
	return elements
}

func Run(input Input) *Output {
	element.ReseedNonces(input.Seed)
	random := newRandom(input.Seed)
	generator := &generator{random: random, prefix: input.Prefix, spread: input.Spread}
	elements := make([]*element.Element, input.Shapes)
	for i := range elements {
		elements[i] = generator.element()
	}
	s := scene.New(elements)
	h := history.New(s)
	ed := &editor{scene: s, random: random, generator: generator, input: input, selection: scene.NewSelection()}
	output := &Output{}
	for step := 0; step < input.Steps; step++ {
		elements := perform(nextAction(random, input.Weights), ed, h)
		output.Counts = append(output.Counts, len(elements))
		output.Hashes = append(output.Hashes, hashPlacements(elements))
	}
	output.Hash = hashScene(s.Elements())
	output.Visible = len(s.Visible())
	output.Bounds = element.CommonBounds(s.Visible())
	output.Undo, output.Redo = h.Depth()
	output.Elements = s.Elements()
	output.Selected = ed.selected()
	return output
}
