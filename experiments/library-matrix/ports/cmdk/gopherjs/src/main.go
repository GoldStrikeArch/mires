package main

import "github.com/gopherjs/gopherjs/js"

// The boundary: the input is a JS object, and a step's output is a JS array or a string.

type jsInput struct {
	*js.Object
	Seed             int      `js:"seed"`
	Salt             int      `js:"salt"`
	Commands         int      `js:"commands"`
	Groups           int      `js:"groups"`
	Distinct         int      `js:"distinct"`
	Disabled         int      `js:"disabled"`
	Blank            bool     `js:"blank"`
	Pinned           bool     `js:"pinned"`
	Filter           string   `js:"filter"`
	Filtering        bool     `js:"filtering"`
	Loop             bool     `js:"loop"`
	Vim              bool     `js:"vim"`
	KeyboardOnly     bool     `js:"keyboardOnly"`
	Controlled       bool     `js:"controlled"`
	ControlledSearch bool     `js:"controlledSearch"`
	Recall           int      `js:"recall"`
	Length           int      `js:"length"`
	Steps            int      `js:"steps"`
	Script           []string `js:"script"`
	Stride           int      `js:"stride"`
	Detail           bool     `js:"detail"`
}

func inputOf(in *jsInput) programInput {
	return programInput{
		seed:             in.Seed,
		salt:             in.Salt,
		commands:         in.Commands,
		groups:           in.Groups,
		distinct:         in.Distinct,
		disabled:         in.Disabled,
		blank:            in.Blank,
		pinned:           in.Pinned,
		filter:           in.Filter,
		filtering:        in.Filtering,
		loop:             in.Loop,
		vim:              in.Vim,
		keyboardOnly:     in.KeyboardOnly,
		controlled:       in.Controlled,
		controlledSearch: in.ControlledSearch,
		recall:           in.Recall,
		length:           in.Length,
		steps:            in.Steps,
		script:           in.Script,
		stride:           in.Stride,
		detail:           in.Detail,
	}
}

func (r *row) js() js.S {
	var selected any
	if r.selected.isSet {
		selected = r.selected.text
	}
	return js.S{
		r.op, r.typed, r.items, r.footer, selected, r.isActive, r.isEmpty, r.scrollTop,
		r.rendered, r.selects, r.changes, r.hash,
	}
}

func run(in *jsInput) js.S {
	var output js.S
	for _, step := range runProgram(inputOf(in)) {
		if step.row != nil {
			output = append(output, step.row.js())
		} else {
			output = append(output, step.html)
		}
	}
	return output
}

func main() { js.Module.Get("exports").Set("run", run) }
