// Package main is prosemirror-model 1.26.0 and prosemirror-transform 1.13.1 in Go, compiled to
// JavaScript by GopherJS: the subset that libraries/prosemirror/CONTRACT.md defines, and the seeded
// session that uses it.
//
//   - model: documents, schemas, content expressions, positions, slices and Node.replace;
//   - transform: steps, position mapping, and the operations that are made of steps;
//   - program: the session of libraries/prosemirror/program.mjs;
//   - boundary.go: the JS form of the result.
package main

import (
	"github.com/gopherjs/gopherjs/js"

	"matrix/prosemirror/src/program"
)

func readInput(input *js.Object) program.Input {
	list := input.Get("expressions")
	expressions := make([]string, list.Length())
	for i := range expressions {
		expressions[i] = list.Index(i).String()
	}
	return program.Input{
		Seed:        input.Get("seed").Int(),
		Salt:        input.Get("salt").Int(),
		Blocks:      input.Get("blocks").Int(),
		Edits:       input.Get("edits").Int(),
		Undo:        input.Get("undo").Int(),
		Rounds:      input.Get("rounds").Int(),
		Burst:       input.Get("burst").Int(),
		Expressions: expressions,
		Probe:       input.Get("probe").Bool(),
	}
}

func run(input *js.Object) *js.Object {
	output, err := program.Run(readInput(input))
	if err != nil {
		panic(err)
	}
	return outputToJS(output, input.Get("detail").Bool())
}

func main() {
	js.Module.Get("exports").Set("run", run)
}
