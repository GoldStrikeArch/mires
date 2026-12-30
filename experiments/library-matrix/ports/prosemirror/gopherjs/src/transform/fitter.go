package transform

import "matrix/prosemirror/src/model"

// newReplaceStep returns the step that replaces a range by the parts of a slice that fit there, or
// nil if nothing changes.
func newReplaceStep(doc *model.Node, from, to int, slice *model.Slice) (Step, error) {
	if from == to && slice.Size() == 0 {
		return nil, nil
	}
	start, err := doc.Resolve(from)
	if err != nil {
		return nil, err
	}
	end, err := doc.Resolve(to)
	if err != nil {
		return nil, err
	}
	if fitsTrivially(start, end, slice) {
		return &ReplaceStep{From: from, To: to, Slice: slice}, nil
	}
	return newFitter(start, end, slice).fit()
}

func fitsTrivially(from, to *model.ResolvedPos, slice *model.Slice) bool {
	return slice.OpenStart == 0 && slice.OpenEnd == 0 && from.Start(from.Depth) == to.Start(to.Depth) &&
		from.Parent().CanReplace(from.ParentIndex(), to.ParentIndex(), slice.Content)
}

// openNode is an open node on the edge that content is placed at, and what it accepts next.
type openNode struct {
	nodeType *model.NodeType
	match    *model.ContentMatch
}

// fitter places the content of a slice into the gap between two positions. The content of each node
// that is open on the left can be placed on its own: frontier holds the open nodes at the end of
// what has been placed, starting with the ancestors of from, and is at last joined to to. What does
// not fit yet stays in unplaced; there, more nodes are opened, or dropped if that does not help.
type fitter struct {
	from, to *model.ResolvedPos
	frontier []*openNode
	placed   *model.Fragment
	unplaced *model.Slice
}

func newFitter(from, to *model.ResolvedPos, slice *model.Slice) *fitter {
	f := &fitter{from: from, to: to, placed: model.EmptyFragment, unplaced: slice}
	for i := 0; i <= from.Depth; i++ {
		node := from.Node(i)
		f.frontier = append(f.frontier, &openNode{node.Type, node.ContentMatchAt(from.IndexAfter(i))})
	}
	for i := from.Depth; i > 0; i-- {
		f.placed = model.NewFragment(from.Node(i).Copy(f.placed))
	}
	return f
}

func (f *fitter) depth() int { return len(f.frontier) - 1 }

func (f *fitter) fit() (Step, error) {
	for f.unplaced.Size() > 0 {
		if place := f.findFittable(); place != nil {
			if err := f.placeNodes(place); err != nil {
				return nil, err
			}
		} else if !f.openMore() {
			f.dropNode()
		}
	}
	// Inline content after both the frontier and to has to move into the frontier's textblock. The
	// step is then a ReplaceAroundStep, and the fitting goes on to the end of the textblock around to.
	moveInline, moves, err := f.mustMoveInline()
	if err != nil {
		return nil, err
	}
	placedSize := f.placed.Size - f.depth() - f.from.Depth
	target := f.to
	if moves {
		if target, err = f.from.Doc().Resolve(moveInline); err != nil {
			return nil, err
		}
	}
	end, err := f.close(target)
	if end == nil || err != nil {
		return nil, err
	}

	// Drop the nodes around the content that are open on both sides.
	slice := &model.Slice{Content: f.placed, OpenStart: f.from.Depth, OpenEnd: end.Depth}
	for slice.OpenStart > 0 && slice.OpenEnd > 0 && slice.Content.ChildCount() == 1 {
		slice.Content = slice.Content.FirstChild().Content
		slice.OpenStart--
		slice.OpenEnd--
	}
	if moves {
		return &ReplaceAroundStep{
			From:    f.from.Pos,
			To:      moveInline,
			GapFrom: f.to.Pos,
			GapTo:   f.to.End(f.to.Depth),
			Slice:   slice,
			Insert:  placedSize,
		}, nil
	}
	if slice.Size() > 0 || f.from.Pos != f.to.Pos {
		return &ReplaceStep{From: f.from.Pos, To: end.Pos, Slice: slice}, nil
	}
	return nil, nil
}

// fittable is a place in the frontier for the content at a depth of the slice.
type fittable struct {
	sliceDepth, frontierDepth int
	parent                    *model.Node
	inject                    *model.Fragment   // Nodes to put before the content, or nil.
	wrap                      []*model.NodeType // Nodes to put around the content.
}

// findFittable tries to wrap content only when there is no place without it.
func (f *fitter) findFittable() *fittable {
	if place := f.findPlace(f.unisolatedDepth(), false); place != nil {
		return place
	}
	return f.findPlace(f.unplaced.OpenStart, true)
}

// unisolatedDepth tells how deep the slice can be entered without breaking an isolating node.
func (f *fitter) unisolatedDepth() int {
	content, openEnd := f.unplaced.Content, f.unplaced.OpenEnd
	for depth := 0; depth < f.unplaced.OpenStart; depth++ {
		node := content.FirstChild()
		if content.ChildCount() > 1 {
			openEnd = 0
		}
		if node.Type.Spec.Isolating && openEnd <= depth {
			return depth
		}
		content = node.Content
	}
	return f.unplaced.OpenStart
}

func (f *fitter) findPlace(startDepth int, wrapping bool) *fittable {
	for sliceDepth := startDepth; sliceDepth >= 0; sliceDepth-- {
		var parent *model.Node
		fragment := f.unplaced.Content
		if sliceDepth > 0 {
			parent = contentAt(f.unplaced.Content, sliceDepth-1).FirstChild()
			fragment = parent.Content
		}
		first := fragment.FirstChild()
		for frontierDepth := f.depth(); frontierDepth >= 0; frontierDepth-- {
			open := f.frontier[frontierDepth]
			place := &fittable{sliceDepth: sliceDepth, frontierDepth: frontierDepth, parent: parent}
			if open.fits(place, first, wrapping) {
				return place
			}
			// When the parent itself would fit here, its content does not belong further up.
			if parent != nil && open.match.MatchType(parent.Type) != nil {
				break
			}
		}
	}
	return nil
}

// fits reports whether content that starts with first can go into the open node, and sets what has
// to be added to the place for that.
func (n *openNode) fits(place *fittable, first *model.Node, wrapping bool) bool {
	if wrapping {
		if first == nil {
			return false
		}
		types, ok := n.match.FindWrapping(first.Type)
		place.wrap = types
		return ok
	}
	if first == nil {
		return place.parent != nil && n.nodeType.CompatibleContent(place.parent.Type)
	}
	if n.match.MatchType(first.Type) != nil {
		return true
	}
	place.inject = n.match.FillBefore(model.NewFragment(first), false, 0)
	return place.inject != nil
}

func (f *fitter) openMore() bool {
	content, openStart, openEnd := f.unplaced.Content, f.unplaced.OpenStart, f.unplaced.OpenEnd
	if openDepth(content, false) <= openStart {
		return false
	}
	if f.unplaced.Size() > 1 && openDepth(content, true) > openEnd {
		openEnd++
	}
	f.unplaced = &model.Slice{Content: content, OpenStart: openStart + 1, OpenEnd: openEnd}
	return true
}

// openDepth counts the nodes that can be opened along one side of a fragment.
func openDepth(fragment *model.Fragment, atEnd bool) int {
	for depth := 0; ; depth++ {
		child := fragment.FirstChild()
		if atEnd {
			child = fragment.LastChild()
		}
		if child == nil || child.Type.IsAtom() {
			return depth
		}
		fragment = child.Content
	}
}

func (f *fitter) dropNode() {
	content, openStart, openEnd := f.unplaced.Content, f.unplaced.OpenStart, f.unplaced.OpenEnd
	inner := contentAt(content, openStart)
	if inner.ChildCount() <= 1 && openStart > 0 {
		if content.Size-openStart <= openStart+inner.Size {
			openEnd = openStart - 1
		}
		openStart--
	}
	f.unplaced = &model.Slice{Content: dropFromFragment(content, openStart, 1), OpenStart: openStart, OpenEnd: openEnd}
}

// placeNodes moves content from the slice to the frontier, and closes the frontier node when that is
// complete.
func (f *fitter) placeNodes(place *fittable) error {
	for f.depth() > place.frontierDepth {
		f.closeFrontierNode()
	}
	for _, t := range place.wrap {
		if err := f.openFrontierNode(t, nil, model.EmptyFragment); err != nil {
			return err
		}
	}
	slice := f.unplaced
	fragment := slice.Content
	if place.parent != nil {
		fragment = place.parent.Content
	}
	openStart := slice.OpenStart - place.sliceDepth
	open := f.frontier[place.frontierDepth]
	var added []*model.Node
	if place.inject != nil {
		added = append(added, place.inject.Children...)
		open.match = open.match.MatchFragment(place.inject, 0, place.inject.ChildCount())
	}
	// How many nodes stay open at the end of the fragment: zero for the parent only, less for nothing.
	openEndCount := fragment.Size + place.sliceDepth - (slice.Content.Size - slice.OpenEnd)
	taken := 0
	for taken < fragment.ChildCount() {
		next := fragment.Child(taken)
		match := open.match.MatchType(next.Type)
		if match == nil {
			break
		}
		taken++
		if taken > 1 || openStart == 0 || next.Content.Size > 0 { // Drop empty open nodes.
			open.match = match
			start, end := 0, -1
			if taken == 1 {
				start = openStart
			}
			if taken == fragment.ChildCount() {
				end = openEndCount
			}
			added = append(added, closeNodeStart(next.WithMarks(open.nodeType.AllowedMarks(next.Marks)), start, end))
		}
	}
	toEnd := taken == fragment.ChildCount()
	if !toEnd {
		openEndCount = -1
	}
	f.placed = addToFragment(f.placed, place.frontierDepth, model.NewFragment(added...))

	// A node that was moved as a whole and is not open closes its frontier node.
	if toEnd && openEndCount < 0 && place.parent != nil && place.parent.Type == f.frontier[f.depth()].nodeType && f.depth() > 0 {
		f.closeFrontierNode()
	}
	if len(added) > 0 {
		node := added[len(added)-1]
		for i := 0; node != nil && i < openEndCount; i++ {
			f.frontier = append(f.frontier, &openNode{node.Type, node.ContentMatchAt(node.Content.ChildCount())})
			node = node.Content.LastChild()
		}
	}

	switch depth := place.sliceDepth; {
	case !toEnd:
		f.unplaced = &model.Slice{Content: dropFromFragment(slice.Content, depth, taken), OpenStart: depth, OpenEnd: slice.OpenEnd}
	case depth == 0:
		f.unplaced = model.EmptySlice
	default:
		openEnd := depth - 1
		if openEndCount < 0 {
			openEnd = slice.OpenEnd
		}
		f.unplaced = &model.Slice{Content: dropFromFragment(slice.Content, depth-1, 1), OpenStart: depth - 1, OpenEnd: openEnd}
	}
	return nil
}

// mustMoveInline returns where the inline content after to ends, if it has to move into the
// frontier's textblock.
func (f *fitter) mustMoveInline() (after int, moves bool, err error) {
	top := f.frontier[f.depth()]
	if !f.to.Parent().Type.IsTextblock() || !top.nodeType.IsTextblock() ||
		top.fitContentAfter(f.to, f.to.Depth, false) == nil {
		return 0, false, nil
	}
	if f.to.Depth == f.depth() {
		level, err := f.findCloseLevel(f.to)
		if err != nil || level != nil && level.depth == f.depth() {
			return 0, false, err
		}
	}
	depth := f.to.Depth
	after = f.to.MustAfter(depth)
	for depth > 1 && after == f.to.End(depth-1) {
		depth--
		after++
	}
	return after, true, nil
}

// closeLevel is a depth at which the frontier can be joined to a position, what to add there, and
// the position to go on from.
type closeLevel struct {
	depth int
	fit   *model.Fragment
	move  *model.ResolvedPos
}

// findCloseLevel returns nil when the frontier cannot be joined.
func (f *fitter) findCloseLevel(to *model.ResolvedPos) (*closeLevel, error) {
	for i := min(f.depth(), to.Depth); i >= 0; i-- {
		dropInner := i < to.Depth && to.End(i+1) == to.Pos+to.Depth-(i+1)
		fit := f.frontier[i].fitContentAfter(to, i, dropInner)
		if fit == nil || !f.closesAbove(to, i) {
			continue
		}
		if !dropInner {
			return &closeLevel{i, fit, to}, nil
		}
		move, err := to.Doc().Resolve(to.MustAfter(i + 1))
		return &closeLevel{i, fit, move}, err
	}
	return nil, nil
}

// closesAbove reports whether nothing has to be added to the nodes above a depth.
func (f *fitter) closesAbove(to *model.ResolvedPos, depth int) bool {
	for d := depth - 1; d >= 0; d-- {
		if fit := f.frontier[d].fitContentAfter(to, d, true); fit == nil || fit.ChildCount() > 0 {
			return false
		}
	}
	return true
}

// close joins the frontier to a position, and returns the position that the step goes up to, or nil.
func (f *fitter) close(to *model.ResolvedPos) (*model.ResolvedPos, error) {
	level, err := f.findCloseLevel(to)
	if level == nil || err != nil {
		return nil, err
	}
	for f.depth() > level.depth {
		f.closeFrontierNode()
	}
	if level.fit.ChildCount() > 0 {
		f.placed = addToFragment(f.placed, level.depth, level.fit)
	}
	to = level.move
	for depth := level.depth + 1; depth <= to.Depth; depth++ {
		node := to.Node(depth)
		added := node.Type.ContentMatch.FillBefore(node.Content, true, to.Index(depth))
		if err := f.openFrontierNode(node.Type, node.Attrs, added); err != nil {
			return nil, err
		}
	}
	return to, nil
}

func (f *fitter) openFrontierNode(t *model.NodeType, attrs *model.Object, content *model.Fragment) error {
	top := f.frontier[f.depth()]
	// While closing there may be no match, as the fitted content was not counted; nothing reads it then.
	top.match = top.match.MatchType(t)
	node, err := t.Create(attrs, content, nil)
	if err != nil {
		return err
	}
	f.placed = addToFragment(f.placed, f.depth(), model.NewFragment(node))
	f.frontier = append(f.frontier, &openNode{t, t.ContentMatch})
	return nil
}

func (f *fitter) closeFrontierNode() {
	open := f.frontier[f.depth()]
	f.frontier = f.frontier[:f.depth()]
	if added := open.match.FillBefore(model.EmptyFragment, true, 0); added.ChildCount() > 0 {
		f.placed = addToFragment(f.placed, len(f.frontier), added)
	}
}

func dropFromFragment(fragment *model.Fragment, depth, count int) *model.Fragment {
	if depth == 0 {
		return fragment.CutByIndex(count, fragment.ChildCount())
	}
	first := fragment.FirstChild()
	return fragment.ReplaceChild(0, first.Copy(dropFromFragment(first.Content, depth-1, count)))
}

func addToFragment(fragment *model.Fragment, depth int, content *model.Fragment) *model.Fragment {
	if depth == 0 {
		return fragment.Append(content)
	}
	last := fragment.LastChild()
	return fragment.ReplaceChild(fragment.ChildCount()-1, last.Copy(addToFragment(last.Content, depth-1, content)))
}

func contentAt(fragment *model.Fragment, depth int) *model.Fragment {
	for ; depth > 0; depth-- {
		fragment = fragment.FirstChild().Content
	}
	return fragment
}

// closeNodeStart fills in what is missing before the content of the nodes that are open at the start.
func closeNodeStart(node *model.Node, openStart, openEnd int) *model.Node {
	if openStart <= 0 {
		return node
	}
	content := node.Content
	if openStart > 1 {
		innerEnd := 0
		if content.ChildCount() == 1 {
			innerEnd = openEnd - 1
		}
		content = content.ReplaceChild(0, closeNodeStart(content.FirstChild(), openStart-1, innerEnd))
	}
	match := node.Type.ContentMatch
	content = match.FillBefore(content, false, 0).Append(content)
	if openEnd <= 0 {
		end := match.MatchFragment(content, 0, content.ChildCount())
		content = content.Append(end.FillBefore(model.EmptyFragment, true, 0))
	}
	return node.Copy(content)
}

// fitContentAfter returns what to add to the open node so that the content of to at a depth can
// follow, or nil. With after it is only what comes after the child that to is in.
func (n *openNode) fitContentAfter(to *model.ResolvedPos, depth int, after bool) *model.Fragment {
	node, index := to.Node(depth), to.Index(depth)
	if after {
		index = to.IndexAfter(depth)
	}
	if index == node.Content.ChildCount() && !n.nodeType.CompatibleContent(node.Type) {
		return nil
	}
	fit := n.match.FillBefore(node.Content, true, index)
	if fit != nil {
		for _, child := range node.Content.Children[index:] {
			if !n.nodeType.AllowsMarks(child.Marks) {
				return nil
			}
		}
	}
	return fit
}
