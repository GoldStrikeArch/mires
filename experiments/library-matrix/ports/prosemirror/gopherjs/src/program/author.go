package program

import (
	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/transform"
)

// entry is a step with the step that undoes it.
type entry struct{ step, inverted transform.Step }

// author is one user's copy of the document, with a log of all steps and a history of what can be
// undone and redone.
type author struct {
	doc          *model.Node
	cursor       int
	anchors      [4]int
	log          []entry
	done, undone []entry
}

func newAuthor(doc *model.Node) *author { return &author{doc: doc} }

// steps returns the steps of the log.
func (a *author) steps() []transform.Step {
	steps := make([]transform.Step, len(a.log))
	for i, e := range a.log {
		steps[i] = e.step
	}
	return steps
}

type direction int

const (
	backward direction = iota
	forward
)

// replay applies up to count entries from the top of a history, and returns them in that order.
func replay(tr *transform.Transform, history []entry, count int, d direction) ([]entry, error) {
	var replayed []entry
	for i := len(history) - 1; i >= 0 && len(replayed) < count; i-- {
		step := history[i].step
		if d == backward {
			step = history[i].inverted
		}
		if err := tr.Step(step); err != nil {
			return nil, err
		}
		replayed = append(replayed, history[i])
	}
	return replayed, nil
}

// operation is a kind of edit with its weight, in percent. Undo and redo have no command.
type operation struct {
	weight  int
	command func(*content, *transform.Transform, choice) error
}

var operations = []operation{
	{26, (*content).typeText},
	{12, (*content).backspace},
	{6, (*content).deleteRange},
	{10, (*content).toggleMark},
	{8, (*content).split},
	{6, (*content).join},
	{5, (*content).wrap},
	{5, (*content).lift},
	{5, (*content).setBlockType},
	{5, (*content).paste},
	{3, (*content).insertNode},
	{3, (*content).setAttrs},
	{1, (*content).nodeMark},
	{1, (*content).move},
	{2, (*content).raw},
	{weight: 1},
	{weight: 1},
}

const undo = 15

// Tally counts how the edits of one operation ended.
type Tally struct{ Applied, Idle, Rejected int }

// editing makes random edits, and keeps the hash and the tallies of the session.
type editing struct {
	content    *content
	hash       hasher
	tallies    []Tally
	rejections []model.Text
}

func newEditing(c *content) *editing {
	return &editing{content: c, tallies: make([]Tally, len(operations))}
}

func (e *editing) edit(a *author) {
	random := e.content.shape
	roll, kind := random.below(100), 0
	for roll >= operations[kind].weight {
		roll -= operations[kind].weight
		kind++
	}
	jump, at, span, far, pick := random.next(), random.next(), random.next(), random.next(), random.below(0x10000)
	ch := choice{span: span, far: far, pick: pick}
	if jump < 0.2 {
		ch.from = known(anywhere(a.doc, at))
	} else {
		near := a.cursor + int(at*41) - 20
		if near > a.doc.Content.Size {
			near = a.doc.Content.Size
		}
		if near < 0 {
			near = 0
		}
		ch.from = known(settle(a.doc, near))
	}
	ch.to = known(after(a.doc, ch.from, span*span*24))

	applied, err := e.perform(a, kind, ch)
	tally := &e.tallies[kind]
	switch {
	case err != nil:
		tally.Rejected++
		message := messageOf(err)
		e.hash.text(message)
		e.rejections = append(e.rejections, message)
	case applied:
		tally.Applied++
	default:
		tally.Idle++
	}
}

func (e *editing) perform(a *author, kind int, ch choice) (applied bool, err error) {
	tr := transform.NewTransform(a.doc)
	if kind >= undo {
		return e.travel(a, tr, kind == undo, ch)
	}
	if err := operations[kind].command(e.content, tr, ch); err != nil || !tr.DocChanged() {
		return false, err
	}
	entries, err := e.commit(a, tr, ch.from)
	if err != nil {
		return false, err
	}
	a.done = append(a.done, entries...)
	a.undone = nil
	return true, nil
}

// travel moves a run of entries from one history to the other.
func (e *editing) travel(a *author, tr *transform.Transform, undoing bool, ch choice) (bool, error) {
	source, target, d := &a.undone, &a.done, forward
	if undoing {
		source, target, d = &a.done, &a.undone, backward
	}
	entries, err := replay(tr, *source, 1+ch.pick%16, d)
	if err != nil {
		return false, err
	}
	if _, err := e.commit(a, tr, ch.from); err != nil {
		return false, err
	}
	*source = (*source)[:len(*source)-len(entries)]
	*target = append(*target, entries...)
	return len(entries) > 0, nil
}

// validate checks the content of all nodes in a range. The library checks the nodes along the edges
// of a replacement only: when it closes an open node of a slice, the result can have invalid content,
// and undoing that step would fail later.
func validate(doc *model.Node, from, to int) error {
	var failure error
	doc.NodesBetween(from, to, func(node *model.Node, _ int, _ *model.Node) bool {
		if failure == nil {
			failure = node.Type.CheckContent(node.Content)
		}
		return failure == nil
	})
	return failure
}

func (e *editing) commit(a *author, tr *transform.Transform, from int) ([]entry, error) {
	rangeFrom, rangeTo, changed := tr.ChangedRange()
	if changed {
		if err := validate(tr.Doc, rangeFrom, rangeTo); err != nil {
			return nil, err
		}
	}
	entries := make([]entry, len(tr.Steps))
	for i, step := range tr.Steps {
		inverted, err := step.Invert(tr.Docs[i])
		if err != nil {
			return nil, err
		}
		entries[i] = entry{step, inverted}
	}
	for _, added := range entries {
		e.hash.step(added.step)
		e.hash.step(added.inverted)
	}
	a.log = append(a.log, entries...)
	composed := transform.EmptyMap
	for _, stepMap := range tr.Mapping.Maps {
		composed = composed.Compose(stepMap)
	}
	for _, r := range composed.ChangedRanges() {
		e.hash.mix(r.OldStart, r.OldEnd, r.NewStart, r.NewEnd)
	}
	for i, pos := range a.anchors {
		result := tr.Mapping.MapResult(pos, i%2*2-1)
		e.hash.mix(result.Pos, deletionFlags(result))
		a.anchors[i] = result.Pos
		if result.Deleted() {
			a.anchors[i] = from
		}
	}
	a.cursor = from
	if changed {
		a.cursor = rangeTo
	}
	e.hash.mix(tr.Mapping.Invert().Map(a.cursor, -1), tr.Doc.Content.Size)
	a.doc = tr.Doc
	return entries, nil
}

func deletionFlags(result *transform.MapResult) int {
	flags := 0
	for i, set := range []bool{result.Deleted(), result.DeletedBefore(), result.DeletedAfter(), result.DeletedAcross()} {
		if set {
			flags |= 1 << uint(i)
		}
	}
	return flags
}
