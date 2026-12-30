// Package program is the seeded session of libraries/prosemirror/program.mjs: an author's random
// edits, a long undo and redo run, and rounds of collaborative editing.
package program

import (
	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/transform"
)

type Input struct {
	Seed, Salt    int
	Blocks, Edits int
	Undo          int
	Rounds, Burst int
	Expressions   []string
	Probe         bool
}

// Summary identifies a document.
type Summary struct {
	Size, ChildCount int
	Hash, TextHash   int32
}

// Difference holds where two documents start to differ, and where they end to in each of them. It is
// nil for equal documents.
type Difference struct{ Start, EndA, EndB int }

type Output struct {
	Expressions, Probes []model.Text
	Phases              []Summary
	Operations          []Tally
	Log, Done, Undone   int
	Differences         [3]*Difference
	Restored            [2]bool
	Rounds              []*Round
	Hash                int32
	Start, Edited       *model.Node
	Middle, Shared      *model.Node
	History             []transform.Step
	Rejections          []model.Text
}

func summarize(doc *model.Node) (Summary, error) {
	if err := doc.Check(); err != nil {
		return Summary{}, err
	}
	var hash, textHash hasher
	hash.node(doc)
	size := doc.Content.Size
	textHash.text(doc.Content.TextBetween(0, size, "\n", "\ufffc"))
	return Summary{size, doc.Content.ChildCount(), int32(hash), int32(textHash)}, nil
}

func difference(a, b *model.Node) *Difference {
	start := a.Content.DiffStart(b.Content, 0)
	if start < 0 {
		return nil
	}
	endA, endB := a.Content.DiffEnd(b.Content, a.Content.Size, b.Content.Size)
	return &Difference{start, endA, endB}
}

// automata describes the automaton of each content expression, or why it is not valid.
func automata(schema *model.Schema, expressions []string) []model.Text {
	texts := make([]model.Text, len(expressions))
	for i, source := range expressions {
		match, err := model.ParseContentExpression(source, schema)
		if err != nil {
			texts[i] = messageOf(err)
		} else {
			texts[i] = model.NewText(match.String())
		}
	}
	return texts
}

// Run returns an error only for a bug in the library, as all errors that input can cause are part of
// the output.
func Run(input Input) (*Output, error) {
	schema, err := model.NewSchema(nodeSpecs, markSpecs)
	if err != nil {
		return nil, err
	}
	c := &content{schema, newRandom(input.Seed), newRandom(input.Seed + input.Salt)}
	e := newEditing(c)
	output := &Output{Expressions: automata(schema, input.Expressions)}
	start := c.document(input.Blocks)
	if err := output.addPhase(start); err != nil {
		return nil, err
	}
	if input.Probe {
		output.Probes = c.probe(start)
	}

	a := newAuthor(start)
	for i := 0; i < input.Edits; i++ {
		e.edit(a)
	}
	edited := a.doc
	if err := output.addPhase(edited); err != nil {
		return nil, err
	}
	saved, err := schema.NodeFromJSON(edited.JSON())
	if err != nil {
		return nil, err
	}

	tr := transform.NewTransform(edited)
	undone, err := replay(tr, a.done, input.Undo, backward)
	if err != nil {
		return nil, err
	}
	middle := tr.Doc
	if err := output.addPhase(middle); err != nil {
		return nil, err
	}
	if _, err := replay(tr, undone, len(undone), forward); err != nil {
		return nil, err
	}

	shared := tr.Doc
	for i := 0; i < input.Rounds; i++ {
		round, err := e.collaborate(shared, input.Burst)
		if err != nil {
			return nil, err
		}
		shared = round.Doc
		output.Rounds = append(output.Rounds, round)
	}

	output.Operations = e.tallies
	output.Log, output.Done, output.Undone = len(a.log), len(a.done), len(undone)
	output.History = compress(a.steps())
	output.Differences = [3]*Difference{difference(start, edited), difference(edited, middle), difference(edited, shared)}
	output.Restored = [2]bool{saved.Equal(edited), tr.Doc.Equal(edited)}
	output.Hash = int32(e.hash)
	output.Start, output.Edited, output.Middle, output.Shared = start, edited, middle, shared
	output.Rejections = e.rejections
	return output, nil
}

func (o *Output) addPhase(doc *model.Node) error {
	summary, err := summarize(doc)
	o.Phases = append(o.Phases, summary)
	return err
}
