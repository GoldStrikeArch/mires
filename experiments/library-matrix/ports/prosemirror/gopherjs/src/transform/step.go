// Package transform holds the steps that change documents, the mapping of positions through them,
// and the editing commands that are made of steps: prosemirror-transform 1.13.1 in Go.
package transform

import (
	"matrix/prosemirror/src/model"
)

// Step is an atomic change of a document that can be inverted, mapped through other changes and
// serialized.
type Step interface {
	// ID names the kind of the step in its JSON form.
	ID() string
	// Apply returns an error only for a step that does not belong to the document.
	Apply(doc *model.Node) (StepResult, error)
	// StepMap returns the ranges that the step replaces.
	StepMap() *StepMap
	// Invert returns the step that undoes this one; doc is the document before it.
	Invert(doc *model.Node) (Step, error)
	// Map returns the step with its positions mapped, or nil if its content was deleted.
	Map(mapping *Mapping) Step
	// Merge returns one step with the effect of this and next after it, or nil if that is not simple.
	Merge(next Step) Step
	JSON() *model.Object
}

// StepResult is the new document, or why the step does not apply.
type StepResult struct {
	Doc    *model.Node
	Failed *model.Text // nil when the step applies.
}

func failed(message string) (StepResult, error) {
	text := model.NewText(message)
	return StepResult{Failed: &text}, nil
}

// failedOn turns the errors of one kind into a failure.
func failedOn(kind model.ErrorKind, doc *model.Node, err error) (StepResult, error) {
	if e, ok := err.(*model.Error); ok && e.Kind == kind {
		return StepResult{Failed: &e.Message}, nil
	}
	return StepResult{Doc: doc}, err
}

func applyReplace(doc *model.Node, from, to int, slice *model.Slice) (StepResult, error) {
	replaced, err := doc.Replace(from, to, slice)
	return failedOn(model.ReplaceError, replaced, err)
}

// replaceNode replaces a node by updated without content; the content stays as the open end of the
// slice.
func replaceNode(doc *model.Node, pos int, updated *model.Node) (StepResult, error) {
	slice := model.ClosedSlice(model.NewFragment(updated))
	if !updated.IsLeaf() {
		slice.OpenEnd = 1
	}
	return applyReplace(doc, pos, pos+1, slice)
}

// mapNodePos maps the position of a node, and reports whether the node is still there.
func mapNodePos(mapping *Mapping, pos int) (mapped int, ok bool) {
	result := mapping.MapResult(pos, 1)
	return result.Pos, !result.DeletedAfter()
}

func stepJSON(s Step, fields ...model.Field) *model.Object {
	json := model.NewObject(model.Field{Name: "stepType", Value: model.Str(s.ID())})
	for _, field := range fields {
		json.Set(field.Name, field.Value)
	}
	return json
}

func numberField(name string, value int) model.Field {
	return model.Field{Name: name, Value: model.Number(value)}
}

type decoder func(schema *model.Schema, json *model.Object) (Step, error)

// decoders holds the functions that read the steps, by the ID of the step.
var decoders map[string]decoder

func init() {
	decoders = map[string]decoder{
		"replace":        replaceStepFromJSON,
		"replaceAround":  replaceAroundStepFromJSON,
		"addMark":        addMarkStepFromJSON,
		"removeMark":     removeMarkStepFromJSON,
		"markSet":        markSetStepFromJSON,
		"addNodeMark":    addNodeMarkStepFromJSON,
		"removeNodeMark": removeNodeMarkStepFromJSON,
		"attr":           attrStepFromJSON,
		"docAttr":        docAttrStepFromJSON,
	}
}

// StepFromJSON reads a serialized step.
func StepFromJSON(schema *model.Schema, value model.Value) (Step, error) {
	json, _ := value.(*model.Object)
	id, ok := json.Name("stepType")
	if !ok {
		return nil, invalidJSON("Step")
	}
	decode := decoders[id]
	if decode == nil {
		return nil, model.NewRangeError("No step type ", id, " defined")
	}
	return decode(schema, json)
}

func invalidJSON(owner string) error {
	return model.NewRangeError("Invalid input for ", owner, ".fromJSON")
}

// numbers returns the integer fields with the given names, and whether they all are there.
func numbers(json *model.Object, names ...string) ([]int, bool) {
	values := make([]int, len(names))
	for i, name := range names {
		number, ok := json.Get(name).(model.Number)
		if !ok {
			return nil, false
		}
		values[i] = int(number)
	}
	return values, true
}
