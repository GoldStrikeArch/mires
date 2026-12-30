package main

import (
	"github.com/gopherjs/gopherjs/js"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/program"
)

func inputFromJS(input *js.Object) program.Input {
	list := input.Get("weights")
	weights := make([]int, list.Length())
	for i := range weights {
		weights[i] = list.Index(i).Int()
	}
	return program.Input{
		Seed:    input.Get("seed").Int(),
		Shapes:  input.Get("shapes").Int(),
		Steps:   input.Get("steps").Int(),
		Spread:  input.Get("spread").Float(),
		Marquee: input.Get("marquee").Float(),
		Moves:   input.Get("moves").Int(),
		Prefix:  input.Get("prefix").String(),
		Weights: weights,
	}
}

// arrayToJS makes a plain array; GopherJS would turn a slice of numbers into a typed array.
func arrayToJS[T any](values []T, convert func(T) any) *js.Object {
	array := js.Global.Get("Array").New()
	for _, value := range values {
		array.Call("push", convert(value))
	}
	return array
}

func plain[T any](value T) any { return value }

type field struct {
	name  string
	value any
}

// objectToJS keeps the order of the fields, which a js.M would lose.
func objectToJS(fields ...field) *js.Object {
	object := js.Global.Get("Object").New()
	for _, field := range fields {
		object.Set(field.name, field.value)
	}
	return object
}

func elementToJS(e *element.Element) any {
	points := js.Global.Get("Array").New()
	for _, point := range e.Points {
		points.Call("push", arrayToJS([]float64{point.X, point.Y}, plain[float64]))
	}
	return objectToJS(
		field{"id", e.ID},
		field{"type", string(e.Kind)},
		field{"x", e.X},
		field{"y", e.Y},
		field{"width", e.Width},
		field{"height", e.Height},
		field{"angle", e.Angle},
		field{"strokeColor", e.StrokeColor},
		field{"backgroundColor", e.BackgroundColor},
		field{"fillStyle", e.FillStyle},
		field{"strokeWidth", e.StrokeWidth},
		field{"strokeStyle", string(e.StrokeStyle)},
		field{"roughness", e.Roughness},
		field{"opacity", e.Opacity},
		field{"groupIds", arrayToJS(e.GroupIDs, plain[string])},
		field{"index", e.Index},
		field{"seed", e.Seed},
		field{"version", e.Version},
		field{"versionNonce", e.VersionNonce},
		field{"roundness", int(e.Roundness)},
		field{"isDeleted", e.IsDeleted},
		field{"points", points},
	)
}

func outputToJS(output *program.Output, detail bool) *js.Object {
	bounds := output.Bounds
	object := objectToJS(
		field{"counts", arrayToJS(output.Counts, plain[int])},
		field{"hashes", arrayToJS(output.Hashes, plain[int])},
		field{"hash", output.Hash},
		field{"visible", output.Visible},
		field{"bounds", arrayToJS([]float64{bounds.MinX, bounds.MinY, bounds.MaxX, bounds.MaxY}, plain[float64])},
		field{"history", arrayToJS([]int{output.Undo, output.Redo}, plain[int])},
	)
	if detail {
		object.Set("elements", arrayToJS(output.Elements, elementToJS))
		object.Set("selection", arrayToJS(output.Selected, func(e *element.Element) any { return e.ID }))
	}
	return object
}
