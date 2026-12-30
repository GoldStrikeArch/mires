package main

import (
	"github.com/gopherjs/gopherjs/js"

	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/program"
	"matrix/prosemirror/src/transform"
)

// chunkSize keeps the arguments of one call well below the limits of the engines.
const chunkSize = 8192

func newArray(items ...interface{}) *js.Object {
	array := js.Global.Get("Array").New()
	for _, item := range items {
		array.Call("push", item)
	}
	return array
}

func newObject() *js.Object { return js.Global.Get("Object").New() }

// textToJS returns a JS string. It is not made from the Go string, which cannot hold the lone
// surrogate of a message that cuts a pair in half.
func textToJS(text model.Text) *js.Object {
	fromCharCode := js.Global.Get("String").Get("fromCharCode")
	chunks := newArray()
	units := text.Units()
	for len(units) > chunkSize {
		chunks.Call("push", fromCharCode.Call("apply", nil, units[:chunkSize]))
		units = units[chunkSize:]
	}
	chunks.Call("push", fromCharCode.Call("apply", nil, units))
	return chunks.Call("join", "")
}

func textsToJS(texts []model.Text) *js.Object {
	array := newArray()
	for _, text := range texts {
		array.Call("push", textToJS(text))
	}
	return array
}

func valueToJS(value model.Value) interface{} {
	switch value := value.(type) {
	case model.Bool:
		return bool(value)
	case model.Number:
		return int(value)
	case model.String:
		return textToJS(model.Text(value))
	case model.Array:
		array := newArray()
		for _, item := range value {
			array.Call("push", valueToJS(item))
		}
		return array
	case *model.Object:
		object := newObject()
		for _, name := range value.Names() {
			object.Set(name, valueToJS(value.Get(name)))
		}
		return object
	}
	return nil
}

func stepsToJS(steps []transform.Step) *js.Object {
	array := newArray()
	for _, step := range steps {
		array.Call("push", valueToJS(step.JSON()))
	}
	return array
}

func summaryToJS(s program.Summary) *js.Object {
	return newArray(s.Size, s.ChildCount, s.Hash, s.TextHash)
}

func differenceToJS(d *program.Difference) interface{} {
	if d == nil {
		return nil
	}
	return newArray(d.Start, d.EndA, d.EndB)
}

func roundToJS(r *program.Round) *js.Object {
	return newArray(r.First, r.Sent, r.Second, len(r.Rebased), r.Cursor,
		r.Summary.Size, r.Summary.ChildCount, r.Summary.Hash, r.Summary.TextHash, r.Equal)
}

func outputToJS(o *program.Output, detail bool) *js.Object {
	phases, operations, rounds := newArray(), newArray(), newArray()
	for _, phase := range o.Phases {
		phases.Call("push", summaryToJS(phase))
	}
	for _, tally := range o.Operations {
		operations.Call("push", newArray(tally.Applied, tally.Idle, tally.Rejected))
	}
	for _, round := range o.Rounds {
		rounds.Call("push", roundToJS(round))
	}
	differences := newArray()
	for _, difference := range o.Differences {
		differences.Call("push", differenceToJS(difference))
	}
	result := newObject()
	result.Set("expressions", textsToJS(o.Expressions))
	result.Set("probes", textsToJS(o.Probes))
	result.Set("phases", phases)
	result.Set("operations", operations)
	result.Set("steps", newArray(o.Log, len(o.History), o.Done, o.Undone))
	result.Set("differences", differences)
	result.Set("restored", newArray(o.Restored[0], o.Restored[1]))
	result.Set("rounds", rounds)
	result.Set("hash", o.Hash)
	if detail {
		result.Set("detail", detailToJS(o))
	}
	return result
}

func detailToJS(o *program.Output) *js.Object {
	rebased := newArray()
	for _, round := range o.Rounds {
		rebased.Call("push", stepsToJS(round.Rebased))
	}
	detail := newObject()
	detail.Set("start", valueToJS(o.Start.JSON()))
	detail.Set("steps", stepsToJS(o.History))
	detail.Set("rejections", textsToJS(o.Rejections))
	detail.Set("edited", valueToJS(o.Edited.JSON()))
	detail.Set("middle", textToJS(o.Middle.Describe()))
	detail.Set("rebased", rebased)
	detail.Set("shared", valueToJS(o.Shared.JSON()))
	return detail
}
