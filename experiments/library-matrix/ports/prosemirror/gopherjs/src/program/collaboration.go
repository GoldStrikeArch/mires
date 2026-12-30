package program

import (
	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/transform"
)

// compress merges the steps that can be merged with the one before them.
func compress(steps []transform.Step) []transform.Step {
	var compressed []transform.Step
	for _, step := range steps {
		if last := len(compressed) - 1; last >= 0 {
			if merged := compressed[last].Merge(step); merged != nil {
				compressed[last] = merged
				continue
			}
		}
		compressed = append(compressed, step)
	}
	return compressed
}

// rebase moves the steps of one author over those of another, as prosemirror-collab does: undo them,
// apply the other steps, and apply what is left of them after mapping. A step mirrors the map that
// undid it.
func rebase(entries []entry, over []transform.Step, tr *transform.Transform) ([]transform.Step, error) {
	if _, err := replay(tr, entries, len(entries), backward); err != nil {
		return nil, err
	}
	for _, step := range over {
		if err := tr.Step(step); err != nil {
			return nil, err
		}
	}
	var rebased []transform.Step
	for i, e := range entries {
		mapFrom := len(entries) - i
		mapped := e.step.Map(tr.Mapping.Slice(mapFrom))
		if mapped == nil {
			continue
		}
		result, err := tr.MaybeStep(mapped)
		if err != nil {
			return nil, err
		}
		if result.Failed == nil {
			tr.Mapping.SetMirror(mapFrom-1, len(tr.Steps)-1)
			rebased = append(rebased, mapped)
		}
	}
	return rebased, nil
}

// Round tells what one round of concurrent editing did.
type Round struct {
	First, Sent, Second int
	Rebased             []transform.Step
	Cursor              int
	Doc                 *model.Node
	Summary             Summary
	Equal               bool // Whether both authors have the same document.
}

// transmit sends steps through their JSON form.
func transmit(schema *model.Schema, steps []transform.Step) ([]transform.Step, error) {
	received := make([]transform.Step, len(steps))
	for i, step := range steps {
		parsed, err := transform.StepFromJSON(schema, step.JSON())
		if err != nil {
			return nil, err
		}
		received[i] = parsed
	}
	return received, nil
}

// collaborate lets two authors edit the same document, and rebases the second one's steps over the
// first one's.
func (e *editing) collaborate(base *model.Node, burst int) (*Round, error) {
	first, second := newAuthor(base), newAuthor(base)
	for i := 0; i < burst; i++ {
		e.edit(first)
	}
	for i := 0; i < burst; i++ {
		e.edit(second)
	}
	sent, err := transmit(e.content.schema, compress(first.steps()))
	if err != nil {
		return nil, err
	}
	tr := transform.NewTransform(second.doc)
	rebased, err := rebase(second.log, sent, tr)
	if err != nil {
		return nil, err
	}
	received := transform.NewTransform(first.doc)
	for _, step := range rebased {
		e.hash.step(step)
		if err := received.Step(step); err != nil {
			return nil, err
		}
	}
	summary, err := summarize(tr.Doc)
	if err != nil {
		return nil, err
	}
	return &Round{
		First: len(first.log), Sent: len(sent), Second: len(second.log), Rebased: rebased,
		Cursor: tr.Mapping.Map(second.cursor, 1), Doc: tr.Doc, Summary: summary, Equal: received.Doc.Equal(tr.Doc),
	}, nil
}
