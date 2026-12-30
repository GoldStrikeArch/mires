package transform

import (
	"strconv"

	"matrix/prosemirror/src/model"
)

// Transform is a document with the steps that made it from an earlier one.
type Transform struct {
	Doc     *model.Node
	Steps   []Step
	Docs    []*model.Node // The documents before each step.
	Mapping *Mapping
}

func NewTransform(doc *model.Node) *Transform { return &Transform{Doc: doc, Mapping: newMapping()} }

func (tr *Transform) DocChanged() bool { return len(tr.Steps) > 0 }

// Step applies a step that must not fail.
func (tr *Transform) Step(step Step) error {
	result, err := tr.MaybeStep(step)
	if err == nil && result.Failed != nil {
		return &model.Error{Kind: model.TransformError, Message: *result.Failed}
	}
	return err
}

// MaybeStep applies a step, or leaves the document as it is when the step fails.
func (tr *Transform) MaybeStep(step Step) (StepResult, error) {
	result, err := step.Apply(tr.Doc)
	if err == nil && result.Failed == nil {
		tr.Docs = append(tr.Docs, tr.Doc)
		tr.Steps = append(tr.Steps, step)
		tr.Mapping.appendMap(step.StepMap(), noMirror)
		tr.Doc = result.Doc
	}
	return result, err
}

// ChangedRange returns the smallest range of the current document that covers all changes.
func (tr *Transform) ChangedRange() (from, to int, ok bool) {
	from, to = pastEnd, -pastEnd
	for i, stepMap := range tr.Mapping.Maps {
		if i > 0 {
			from, to = stepMap.Map(from, 1), stepMap.Map(to, -1)
		}
		for _, changed := range stepMap.ChangedRanges() {
			from, to = min(from, changed.NewStart), max(to, changed.NewEnd)
		}
	}
	return from, to, from != pastEnd
}

// Replace replaces a range by the parts of a slice that fit there.
func (tr *Transform) Replace(from, to int, slice *model.Slice) error {
	step, err := newReplaceStep(tr.Doc, from, to, slice)
	if step == nil || err != nil {
		return err
	}
	return tr.Step(step)
}

func (tr *Transform) ReplaceWith(from, to int, node *model.Node) error {
	return tr.Replace(from, to, model.ClosedSlice(model.NewFragment(node)))
}

func (tr *Transform) Delete(from, to int) error { return tr.Replace(from, to, model.EmptySlice) }

func (tr *Transform) Insert(pos int, node *model.Node) error { return tr.ReplaceWith(pos, pos, node) }

func (tr *Transform) SetNodeAttribute(pos int, attr string, value model.Value) error {
	return tr.Step(&AttrStep{pos, attr, value})
}

func (tr *Transform) SetDocAttribute(attr string, value model.Value) error {
	return tr.Step(&DocAttrStep{attr, value})
}

func (tr *Transform) AddNodeMark(pos int, mark *model.Mark) error {
	return tr.Step(&NodeMarkStep{AddMark, pos, mark})
}

func (tr *Transform) RemoveNodeMark(pos int, mark *model.Mark) error {
	return tr.Step(&NodeMarkStep{RemoveMark, pos, mark})
}

// RemoveNodeMarkType removes all marks of a type from a node, the last first.
func (tr *Transform) RemoveNodeMarkType(pos int, t *model.MarkType) error {
	node, err := tr.Doc.NodeAt(pos)
	if err != nil {
		return err
	}
	if node == nil {
		return model.NewRangeError("No node at position ", strconv.Itoa(pos))
	}
	for i := len(node.Marks) - 1; i >= 0; i-- {
		if mark := node.Marks[i]; mark.Type == t {
			if err := tr.RemoveNodeMark(pos, mark); err != nil {
				return err
			}
		}
	}
	return nil
}
