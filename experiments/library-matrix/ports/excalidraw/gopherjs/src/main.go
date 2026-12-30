// Package main is the scene logic of @excalidraw/element 0.18.0-f0063e113 in Go, compiled to JavaScript by
// GopherJS: the subset that libraries/excalidraw/CONTRACT.md defines, and the seeded session that uses it.
//
//   - geometry: points, boxes, segments, curves and ellipses;
//   - element: elements, their changes, bounds and hit tests;
//   - scene: the scene, fractional indices, selection and z-order;
//   - gesture: drag, resize and rotate;
//   - history: undo and redo over deltas;
//   - program: the session of libraries/excalidraw/program.mjs;
//   - boundary.go: the JS form of the input and the result.
package main

import (
	"github.com/gopherjs/gopherjs/js"

	"matrix/excalidraw/src/program"
)

func run(input *js.Object) *js.Object {
	return outputToJS(program.Run(inputFromJS(input)), input.Get("detail").Bool())
}

func main() {
	js.Module.Get("exports").Set("run", run)
}
