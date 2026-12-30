package transform

import "matrix/prosemirror/src/model"

// targetDepth is a depth that ReplaceRange can replace. With covers it is the whole node at that
// depth, and otherwise the part from before that node up to the end of the range.
type targetDepth struct {
	depth  int
	covers bool
}

func indexOfTarget(targets []targetDepth, wanted targetDepth) int {
	for i, target := range targets {
		if target == wanted {
			return i
		}
	}
	return -1
}

// targetDepths returns the depths to try, and the index of the one to start with.
func targetDepths(start, end *model.ResolvedPos) (targets []targetDepth, preferred int) {
	first := targetDepth{start.Depth + 1, false}
	targets = append(targets, first)
	covered := coveredDepths(start, end)
	// The document itself cannot be replaced.
	if last := len(covered) - 1; last >= 0 && covered[last] == 0 {
		covered = covered[:last]
	}
	for _, depth := range covered {
		targets = append(targets, targetDepth{depth, true})
	}
	// Prefer a covered depth that is not outside of a defining node, and add the depths that start is
	// at the start of.
	pos := start.Pos - 1
	for d := start.Depth; d > 0; d-- {
		spec := &start.Node(d).Type.Spec
		if spec.Defining || spec.DefiningAsContext || spec.Isolating {
			break
		}
		if whole := (targetDepth{d, true}); indexOfTarget(targets, whole) >= 0 {
			first = whole
		} else if start.MustBefore(d) == pos {
			targets = append(targets, targetDepth{})
			copy(targets[2:], targets[1:])
			targets[1] = targetDepth{d, false}
		}
		pos--
	}
	return targets, indexOfTarget(targets, first)
}

func definesContent(t *model.NodeType) bool { return t.Spec.Defining || t.Spec.DefiningForContent }

// ReplaceRange replaces a range the way a user expects from a paste, which may cover more than the
// given range.
func (tr *Transform) ReplaceRange(from, to int, slice *model.Slice) error {
	if slice.Size() == 0 {
		return tr.DeleteRange(from, to)
	}
	start, err := tr.Doc.Resolve(from)
	if err != nil {
		return err
	}
	end, err := tr.Doc.Resolve(to)
	if err != nil {
		return err
	}
	if fitsTrivially(start, end, slice) {
		return tr.Step(&ReplaceStep{From: from, To: to, Slice: slice})
	}
	targets, preferred := targetDepths(start, end)

	// The first nodes at each depth of the slice; the last can be nil.
	var leftNodes []*model.Node
	content := slice.Content
	for i := 0; i <= slice.OpenStart; i++ {
		node := content.FirstChild()
		leftNodes = append(leftNodes, node)
		if node != nil {
			content = node.Content
		}
	}
	// Cover the defining textblocks directly above, possibly past a textblock that is not defining.
	preferredDepth := slice.OpenStart
	outer := start.Node(targets[preferred].depth - 1)
	for d := preferredDepth - 1; d >= 0; d-- {
		defines := definesContent(leftNodes[d].Type)
		if defines && !leftNodes[d].SameMarkup(outer) {
			preferredDepth = d
		} else if defines || !leftNodes[d].Type.IsTextblock() {
			break
		}
	}

	// Try each depth of the slice at each target, starting with the preferred ones.
	for j := slice.OpenStart; j >= 0; j-- {
		openDepth := (j + preferredDepth + 1) % (slice.OpenStart + 1)
		insert := leftNodes[openDepth]
		if insert == nil {
			continue
		}
		for i := range targets {
			target := targets[(i+preferred)%len(targets)]
			index := start.Index(target.depth - 1)
			if !start.Node(target.depth-1).CanReplaceWith(index, index, insert.Type, insert.Marks) {
				continue
			}
			if target.covers {
				to = end.MustAfter(target.depth)
			}
			closed := closeFragment(slice.Content, 0, slice.OpenStart, openDepth, nil)
			return tr.Replace(start.MustBefore(target.depth), to,
				&model.Slice{Content: closed, OpenStart: openDepth, OpenEnd: slice.OpenEnd})
		}
	}

	startSteps := len(tr.Steps)
	for i := len(targets) - 1; i >= 0; i-- {
		if err := tr.Replace(from, to, slice); err != nil {
			return err
		}
		if len(tr.Steps) > startSteps {
			break
		}
		if targets[i].covers {
			from, to = start.MustBefore(targets[i].depth), end.MustAfter(targets[i].depth)
		}
	}
	return nil
}

func closeFragment(fragment *model.Fragment, depth, oldOpen, newOpen int, parent *model.Node) *model.Fragment {
	if depth < oldOpen {
		first := fragment.FirstChild()
		fragment = fragment.ReplaceChild(0, first.Copy(closeFragment(first.Content, depth+1, oldOpen, newOpen, first)))
	}
	if depth > newOpen {
		match := parent.ContentMatchAt(0)
		start := match.FillBefore(fragment, false, 0).Append(fragment)
		end := match.MatchFragment(start, 0, start.ChildCount())
		fragment = start.Append(end.FillBefore(model.EmptyFragment, true, 0))
	}
	return fragment
}

// ReplaceRangeWith replaces a range by a node, which goes next to its parent when from is at the edge
// of it.
func (tr *Transform) ReplaceRangeWith(from, to int, node *model.Node) error {
	if node.Type.IsBlock && from == to {
		at, err := tr.Doc.Resolve(from)
		if err != nil {
			return err
		}
		if at.Parent().Content.Size > 0 {
			point, ok, err := InsertPoint(tr.Doc, from, node.Type)
			if err != nil {
				return err
			}
			if ok {
				from, to = point, point
			}
		}
	}
	return tr.ReplaceRange(from, to, model.ClosedSlice(model.NewFragment(node)))
}

// DeleteRange deletes a range, and the nodes around it that it covers.
func (tr *Transform) DeleteRange(from, to int) error {
	start, err := tr.Doc.Resolve(from)
	if err != nil {
		return err
	}
	end, err := tr.Doc.Resolve(to)
	if err != nil {
		return err
	}

	// From the start of one textblock to the start of another: move out of the start of both.
	if start.Parent().Type.IsTextblock() && end.Parent().Type.IsTextblock() &&
		start.Start(start.Depth) != end.Start(end.Depth) && start.ParentOffset == 0 && end.ParentOffset == 0 {
		shared := start.SharedDepth(to)
		if !isolatedBelow(start, shared) && !isolatedBelow(end, shared) {
			from, to = moveBeforeStart(start), moveBeforeStart(end)
			if start, err = tr.Doc.Resolve(from); err != nil {
				return err
			}
			if end, err = tr.Doc.Resolve(to); err != nil {
				return err
			}
		}
	}

	covered := coveredDepths(start, end)
	for i, depth := range covered {
		last := i == len(covered)-1
		if last && depth == 0 || start.Node(depth).Type.ContentMatch.ValidEnd {
			return tr.Delete(start.Start(depth), end.End(depth))
		}
		if depth > 0 && (last || start.Node(depth-1).CanReplace(start.Index(depth-1), end.IndexAfter(depth-1), model.EmptyFragment)) {
			return tr.Delete(start.MustBefore(depth), end.MustAfter(depth))
		}
	}
	for d := 1; d <= start.Depth && d <= end.Depth; d++ {
		if from-start.Start(d) == start.Depth-d && to > start.End(d) && end.End(d)-to != end.Depth-d &&
			start.Start(d-1) == end.Start(d-1) &&
			start.Node(d-1).CanReplace(start.Index(d-1), end.Index(d-1), model.EmptyFragment) {
			return tr.Delete(start.MustBefore(d), to)
		}
	}
	return tr.Delete(from, to)
}

func isolatedBelow(pos *model.ResolvedPos, shared int) bool {
	for d := pos.Depth; d > shared; d-- {
		if pos.Node(d).Type.Spec.Isolating {
			return true
		}
	}
	return false
}

// moveBeforeStart returns the position before the outermost node that pos is at the start of.
func moveBeforeStart(at *model.ResolvedPos) int {
	pos := at.Pos
	for d := at.Depth; d > 0 && pos == at.Start(d); d-- {
		pos = at.MustBefore(d)
	}
	return pos
}

// coveredDepths returns the depths at which the range covers the whole content of the nodes.
func coveredDepths(from, to *model.ResolvedPos) []int {
	var covered []int
	for d := min(from.Depth, to.Depth); d >= 0; d-- {
		start := from.Start(d)
		if start < from.Pos-(from.Depth-d) || to.End(d) > to.Pos+(to.Depth-d) ||
			from.Node(d).Type.Spec.Isolating || to.Node(d).Type.Spec.Isolating {
			break
		}
		if start == to.Start(d) ||
			d == from.Depth && d == to.Depth && from.Parent().Type.InlineContent && to.Parent().Type.InlineContent &&
				d > 0 && to.Start(d-1) == start-1 {
			covered = append(covered, d)
		}
	}
	return covered
}
