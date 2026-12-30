package transform

import (
	"strings"

	"matrix/prosemirror/src/model"
)

// AddMark adds a mark to the inline content of a range.
func (tr *Transform) AddMark(from, to int, mark *model.Mark) error {
	var added []*MarkStep
	tr.Doc.NodesBetween(from, to, func(node *model.Node, pos int, parent *model.Node) bool {
		if node.Type.IsInline() && !mark.IsInSet(node.Marks) && parent.Type.AllowsMarkType(mark.Type) {
			added = pushMarkStep(added, AddMark, max(pos, from), min(pos+node.Size(), to), mark)
		}
		return true
	})
	return tr.markSteps(added)
}

func (tr *Transform) markSteps(steps []*MarkStep) error {
	for _, step := range steps {
		if err := tr.Step(step); err != nil {
			return err
		}
	}
	return nil
}

// markSelection chooses marks: those equal to mark, those of a type, or all without either.
type markSelection struct {
	mark     *model.Mark
	markType *model.MarkType
}

func (s markSelection) of(set []*model.Mark) []*model.Mark {
	var selected []*model.Mark
	for _, mark := range set {
		if (s.mark == nil || mark.Equal(s.mark)) && (s.markType == nil || mark.Type == s.markType) {
			selected = append(selected, mark)
		}
	}
	return selected
}

func (tr *Transform) RemoveMark(from, to int, mark *model.Mark) error {
	return tr.removeMarks(from, to, markSelection{mark: mark})
}

func (tr *Transform) RemoveMarkType(from, to int, t *model.MarkType) error {
	return tr.removeMarks(from, to, markSelection{markType: t})
}

func (tr *Transform) RemoveAllMarks(from, to int) error {
	return tr.removeMarks(from, to, markSelection{})
}

// removeMarks makes one step of a run of nodes with the same mark.
func (tr *Transform) removeMarks(from, to int, selection markSelection) error {
	var steps []*MarkStep
	var last []int // The number of the last node of each run.
	count := 0
	tr.Doc.NodesBetween(from, to, func(node *model.Node, pos int, _ *model.Node) bool {
		if !node.Type.IsInline() || !node.Type.IsAtom() {
			return true
		}
		count++
		end := min(pos+node.Size(), to)
		for _, mark := range selection.of(node.Marks) {
			run := -1
			for i, step := range steps {
				if last[i] == count-1 && mark.Equal(step.Mark) {
					run = i
				}
			}
			if run >= 0 {
				steps[run].To = end
				last[run] = count
			} else {
				steps = append(steps, &MarkStep{RemoveMark, max(pos, from), end, mark})
				last = append(last, count)
			}
		}
		return true
	})
	return tr.markSteps(steps)
}

// clearIncompatible removes what a node of type t cannot hold from the node at pos, whose content is
// to match from match on.
func (tr *Transform) clearIncompatible(pos int, t *model.NodeType, match *model.ContentMatch, clearNewlines bool) error {
	node, err := tr.Doc.NodeAt(pos)
	if err != nil {
		return err
	}
	var replacements []*ReplaceStep
	start := pos + 1
	for _, child := range node.Content.Children {
		end := start + child.Size()
		if next := match.MatchType(child.Type); next == nil {
			replacements = append(replacements, &ReplaceStep{From: start, To: end, Slice: model.EmptySlice})
		} else {
			match = next
			for _, mark := range child.Marks {
				if !t.AllowsMarkType(mark.Type) {
					if err := tr.Step(&MarkStep{RemoveMark, start, end, mark}); err != nil {
						return err
					}
				}
			}
			if clearNewlines && child.IsText() && !t.KeepsWhitespace() {
				if replacements, err = appendNewlineSteps(replacements, start, child, t); err != nil {
					return err
				}
			}
		}
		start = end
	}
	if !match.ValidEnd {
		fill := match.FillBefore(model.EmptyFragment, true, 0)
		if err := tr.Replace(start, start, model.ClosedSlice(fill)); err != nil {
			return err
		}
	}
	for i := len(replacements) - 1; i >= 0; i-- {
		if err := tr.Step(replacements[i]); err != nil {
			return err
		}
	}
	return nil
}

// appendNewlineSteps replaces each line break in a text node by a space, with CR LF as one.
func appendNewlineSteps(steps []*ReplaceStep, start int, node *model.Node, t *model.NodeType) ([]*ReplaceStep, error) {
	var space *model.Slice
	string := node.Text.String()
	units := 0
	for i, char := range string {
		from := units
		units += model.UnitCount(char)
		if char == '\r' && strings.HasPrefix(string[i+1:], "\n") {
			continue
		}
		if char != '\n' && char != '\r' {
			continue
		}
		if char == '\n' && i > 0 && string[i-1] == '\r' {
			from--
		}
		if space == nil {
			text, err := t.Schema.Text(model.NewText(" "), t.AllowedMarks(node.Marks))
			if err != nil {
				return nil, err
			}
			space = model.ClosedSlice(model.NewFragment(text))
		}
		steps = append(steps, &ReplaceStep{From: start + from, To: start + units, Slice: space})
	}
	return steps, nil
}
