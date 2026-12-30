package transform

import "matrix/prosemirror/src/model"

// NodeSpecifier says which node to make. Without attributes it gets the defaults.
type NodeSpecifier struct {
	Type  *model.NodeType
	Attrs *model.Object
}

func (tr *Transform) replaceAround(from, to, gapFrom, gapTo int, slice *model.Slice, insert int) error {
	return tr.Step(&ReplaceAroundStep{from, to, gapFrom, gapTo, slice, insert, true})
}

func canCut(node *model.Node, start, end int) bool {
	count := node.Content.ChildCount()
	return (start == 0 || node.CanReplace(start, count, model.EmptyFragment)) &&
		(end == count || node.CanReplace(0, end, model.EmptyFragment))
}

// LiftTarget returns the depth that the content of a range can be lifted to.
func LiftTarget(r *model.NodeRange) (depth int, ok bool) {
	content := r.Parent().Content.CutByIndex(r.StartIndex(), r.EndIndex())
	contentBefore, contentAfter := 0, 0
	for depth := r.Depth; ; depth-- {
		node := r.From.Node(depth)
		index, endIndex := r.From.Index(depth)+contentBefore, r.To.IndexAfter(depth)-contentAfter
		if depth < r.Depth && node.CanReplace(index, endIndex, content) {
			return depth, true
		}
		if depth == 0 || node.Type.Spec.Isolating || !canCut(node, index, endIndex) {
			return 0, false
		}
		if index > 0 {
			contentBefore = 1
		}
		if endIndex < node.Content.ChildCount() {
			contentAfter = 1
		}
	}
}

// Lift moves the content of a range out of its parents up to depth target, splitting them where
// needed.
func (tr *Transform) Lift(r *model.NodeRange, target int) error {
	gapStart, gapEnd := r.Start(), r.End()
	start, end := gapStart, gapEnd
	before, openStart := model.EmptyFragment, 0
	splitting := false
	for d := r.Depth; d > target; d-- {
		if splitting || r.From.Index(d) > 0 {
			splitting = true
			before = model.NewFragment(r.From.Node(d).Copy(before))
			openStart++
		} else {
			start--
		}
	}
	after, openEnd := model.EmptyFragment, 0
	splitting = false
	for d := r.Depth; d > target; d-- {
		if splitting || r.To.MustAfter(d+1) < r.To.End(d) {
			splitting = true
			after = model.NewFragment(r.To.Node(d).Copy(after))
			openEnd++
		} else {
			end++
		}
	}
	slice := &model.Slice{Content: before.Append(after), OpenStart: openStart, OpenEnd: openEnd}
	return tr.replaceAround(start, end, gapStart, gapEnd, slice, before.Size-openStart)
}

// FindWrapping returns the wrappers that let a node of type t be put around a range, including that
// node, or nil.
func FindWrapping(r *model.NodeRange, t *model.NodeType, attrs *model.Object) []NodeSpecifier {
	around, ok := findWrappingOutside(r, t)
	if !ok {
		return nil
	}
	inside, ok := findWrappingInside(r, t)
	if !ok {
		return nil
	}
	var wrappers []NodeSpecifier
	for _, outer := range around {
		wrappers = append(wrappers, NodeSpecifier{Type: outer})
	}
	wrappers = append(wrappers, NodeSpecifier{t, attrs})
	for _, inner := range inside {
		wrappers = append(wrappers, NodeSpecifier{Type: inner})
	}
	return wrappers
}

func findWrappingOutside(r *model.NodeRange, t *model.NodeType) ([]*model.NodeType, bool) {
	parent, start := r.Parent(), r.StartIndex()
	around, ok := parent.ContentMatchAt(start).FindWrapping(t)
	if !ok {
		return nil, false
	}
	outer := t
	if len(around) > 0 {
		outer = around[0]
	}
	return around, parent.CanReplaceWith(start, r.EndIndex(), outer, nil)
}

func findWrappingInside(r *model.NodeRange, t *model.NodeType) ([]*model.NodeType, bool) {
	content := r.Parent().Content
	inside, ok := t.ContentMatch.FindWrapping(content.Child(r.StartIndex()).Type)
	if !ok {
		return nil, false
	}
	last := t
	if len(inside) > 0 {
		last = inside[len(inside)-1]
	}
	match := last.ContentMatch.MatchFragment(content, r.StartIndex(), r.EndIndex())
	return inside, match != nil && match.ValidEnd
}

// Wrap puts nodes around a range, the outermost first.
func (tr *Transform) Wrap(r *model.NodeRange, wrappers []NodeSpecifier) error {
	content := model.EmptyFragment
	for i := len(wrappers) - 1; i >= 0; i-- {
		t := wrappers[i].Type
		if content.Size > 0 {
			if match := t.ContentMatch.MatchFragment(content, 0, content.ChildCount()); match == nil || !match.ValidEnd {
				return model.NewRangeError("Wrapper type given to Transform.wrap does not form valid content of its parent wrapper")
			}
		}
		node, err := t.Create(wrappers[i].Attrs, content, nil)
		if err != nil {
			return err
		}
		content = model.NewFragment(node)
	}
	start, end := r.Start(), r.End()
	return tr.replaceAround(start, end, start, end, model.ClosedSlice(content), len(wrappers))
}

// linebreakChange says what happens to line breaks when content moves between nodes that treat them
// differently.
type linebreakChange int

const (
	keepLinebreaks linebreakChange = iota
	nodesToNewlines
	newlinesToNodes
)

func linebreaksInto(t *model.NodeType) linebreakChange {
	replacement := t.Schema.LinebreakReplacement
	if replacement == nil {
		return keepLinebreaks
	}
	supported := t.ContentMatch.MatchType(replacement) != nil
	switch {
	case t.KeepsWhitespace() && !supported:
		return nodesToNewlines
	case !t.KeepsWhitespace() && supported:
		return newlinesToNodes
	}
	return keepLinebreaks
}

// SetBlockType changes the textblocks in a range to another type of textblock.
func (tr *Transform) SetBlockType(from, to int, t *model.NodeType, attrs *model.Object) error {
	if !t.IsTextblock() {
		return model.NewRangeError("Type given to setBlockType should be a textblock")
	}
	mapFrom := len(tr.Steps)
	var failure error
	tr.Doc.NodesBetween(from, to, func(node *model.Node, pos int, _ *model.Node) bool {
		if failure != nil || !node.Type.IsTextblock() || node.HasMarkup(t, attrs, nil) {
			return failure == nil
		}
		changes, err := canChangeType(tr.Doc, tr.Mapping.Slice(mapFrom).Map(pos, 1), t)
		if err == nil && changes {
			err = tr.changeBlockType(node, pos, t, attrs, mapFrom)
		}
		failure = err
		return err == nil && !changes
	})
	return failure
}

func (tr *Transform) changeBlockType(node *model.Node, pos int, t *model.NodeType, attrs *model.Object, mapFrom int) error {
	linebreaks := linebreaksInto(t)
	if linebreaks == nodesToNewlines {
		if err := tr.replaceLinebreaks(node, pos, mapFrom); err != nil {
			return err
		}
	}
	start := tr.Mapping.Slice(mapFrom).Map(pos, 1)
	if err := tr.clearIncompatible(start, t, t.ContentMatch, linebreaks == keepLinebreaks); err != nil {
		return err
	}
	mapping := tr.Mapping.Slice(mapFrom)
	updated, err := t.Create(attrs, model.EmptyFragment, node.Marks)
	if err != nil {
		return err
	}
	if err := tr.replaceMarkup(mapping.Map(pos, 1), mapping.Map(pos+node.Size(), 1), updated); err != nil {
		return err
	}
	if linebreaks == newlinesToNodes {
		return tr.replaceNewlines(node, pos, mapFrom)
	}
	return nil
}

// replaceMarkup puts the content between two positions in updated, instead of in the node that it is
// in.
func (tr *Transform) replaceMarkup(start, end int, updated *model.Node) error {
	return tr.replaceAround(start, end, start+1, end-1, model.ClosedSlice(model.NewFragment(updated)), 1)
}

// replaceNewlines puts line break nodes in place of the newlines in a node.
func (tr *Transform) replaceNewlines(node *model.Node, pos, mapFrom int) error {
	offset := pos + 1
	for _, child := range node.Content.Children {
		start := offset
		offset += child.Size()
		for _, char := range child.Text.String() {
			at := start
			start += model.UnitCount(char)
			if char != '\n' && char != '\r' {
				continue
			}
			from := tr.Mapping.Slice(mapFrom).Map(at, 1)
			linebreak, err := node.Type.Schema.LinebreakReplacement.Create(nil, model.EmptyFragment, nil)
			if err != nil {
				return err
			}
			if err := tr.ReplaceWith(from, from+1, linebreak); err != nil {
				return err
			}
		}
	}
	return nil
}

// replaceLinebreaks puts newlines in place of the line break nodes in a node.
func (tr *Transform) replaceLinebreaks(node *model.Node, pos, mapFrom int) error {
	offset := pos + 1
	for _, child := range node.Content.Children {
		if child.Type == child.Type.Schema.LinebreakReplacement {
			start := tr.Mapping.Slice(mapFrom).Map(offset, 1)
			newline, err := node.Type.Schema.Text(model.NewText("\n"), nil)
			if err != nil {
				return err
			}
			if err := tr.ReplaceWith(start, start+1, newline); err != nil {
				return err
			}
		}
		offset += child.Size()
	}
	return nil
}

func canChangeType(doc *model.Node, pos int, t *model.NodeType) (bool, error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return false, err
	}
	index := at.ParentIndex()
	return at.Parent().CanReplaceWith(index, index+1, t, nil), nil
}

// SetNodeMarkup changes the type and attributes of the node at pos.
func (tr *Transform) SetNodeMarkup(pos int, t *model.NodeType, attrs *model.Object) error {
	node, err := tr.Doc.NodeAt(pos)
	if err != nil {
		return err
	}
	if node == nil {
		return model.NewRangeError("No node at given position")
	}
	updated, err := t.Create(attrs, model.EmptyFragment, node.Marks)
	if err != nil {
		return err
	}
	if node.IsLeaf() {
		return tr.ReplaceWith(pos, pos+node.Size(), updated)
	}
	if !t.ValidContent(node.Content) {
		return model.NewRangeError("Invalid content for node type ", t.Name)
	}
	return tr.replaceMarkup(pos, pos+node.Size(), updated)
}

// typeAfter returns the specifier for a level of a split, or nil to keep the type.
func typeAfter(typesAfter []*NodeSpecifier, level int) *NodeSpecifier {
	if level < 0 || level >= len(typesAfter) {
		return nil
	}
	return typesAfter[level]
}

func (s *NodeSpecifier) typeOr(t *model.NodeType) *model.NodeType {
	if s != nil {
		return s.Type
	}
	return t
}

// CanSplit reports whether the node at pos can be split levels levels up. typesAfter holds the types
// that the parts after the split get, the outermost first.
func CanSplit(doc *model.Node, pos, levels int, typesAfter []*NodeSpecifier) (bool, error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return false, err
	}
	base := at.Depth - levels
	if base < 0 {
		return false, nil
	}
	parent, index := at.Parent(), at.ParentIndex()
	count := parent.Content.ChildCount()
	innerType := typeAfter(typesAfter, len(typesAfter)-1).typeOr(parent.Type)
	if parent.Type.Spec.Isolating || !parent.CanReplace(index, count, model.EmptyFragment) ||
		!innerType.ValidContent(parent.Content.CutByIndex(index, count)) {
		return false, nil
	}
	for d, i := at.Depth-1, levels-2; d > base; d, i = d-1, i-1 {
		node, index := at.Node(d), at.Index(d)
		if node.Type.Spec.Isolating {
			return false, nil
		}
		count := node.Content.ChildCount()
		rest := node.Content.CutByIndex(index, count)
		if override := typeAfter(typesAfter, i+1); override != nil {
			first, err := override.Type.Create(override.Attrs, model.EmptyFragment, nil)
			if err != nil {
				return false, err
			}
			rest = rest.ReplaceChild(0, first)
		}
		after := typeAfter(typesAfter, i).typeOr(node.Type)
		if !node.CanReplace(index+1, count, model.EmptyFragment) || !after.ValidContent(rest) {
			return false, nil
		}
	}
	index = at.IndexAfter(base)
	baseType := typeAfter(typesAfter, 0).typeOr(at.Node(base + 1).Type)
	return at.Node(base).CanReplaceWith(index, index, baseType, nil), nil
}

// Split splits the node at pos and levels-1 nodes around it.
func (tr *Transform) Split(pos, levels int, typesAfter []*NodeSpecifier) error {
	at, err := tr.Doc.Resolve(pos)
	if err != nil {
		return err
	}
	before, after := model.EmptyFragment, model.EmptyFragment
	for d, i := at.Depth, levels-1; i >= 0; d, i = d-1, i-1 {
		node := at.Node(d)
		before = model.NewFragment(node.Copy(before))
		second := node.Copy(after)
		if specifier := typeAfter(typesAfter, i); specifier != nil {
			if second, err = specifier.Type.Create(specifier.Attrs, after, nil); err != nil {
				return err
			}
		}
		after = model.NewFragment(second)
	}
	slice := &model.Slice{Content: before.Append(after), OpenStart: levels, OpenEnd: levels}
	return tr.Step(&ReplaceStep{pos, pos, slice, true})
}

// CanJoin reports whether the blocks before and after pos can be joined.
func CanJoin(doc *model.Node, pos int) (bool, error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return false, err
	}
	index := at.ParentIndex()
	return joinable(at.NodeBefore(), at.NodeAfter()) && at.Parent().CanReplace(index, index+1, model.EmptyFragment), nil
}

func joinable(a, b *model.Node) bool {
	return a != nil && b != nil && !a.IsLeaf() && canAppendWithLinebreaks(a, b)
}

// canAppendWithLinebreaks matches line break nodes as the text that they would become.
func canAppendWithLinebreaks(a, b *model.Node) bool {
	match := a.ContentMatchAt(a.Content.ChildCount())
	schema := a.Type.Schema
	for _, child := range b.Content.Children {
		if child.Type == schema.LinebreakReplacement {
			match = match.MatchType(schema.TextType())
		} else {
			match = match.MatchType(child.Type)
		}
		if match == nil || !a.Type.AllowsMarks(child.Marks) {
			return false
		}
	}
	return match.ValidEnd
}

// JoinPoint returns the nearest position at or above pos where two blocks that are not textblocks can
// be joined: before the ancestors, or with after set after them.
func JoinPoint(doc *model.Node, pos int, after bool) (point int, ok bool, err error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return 0, false, err
	}
	for d := at.Depth; ; d-- {
		var first, second *model.Node
		node, index := at.Node(d), at.Index(d)
		switch {
		case d == at.Depth:
			first, second = at.NodeBefore(), at.NodeAfter()
		case after:
			first = at.Node(d + 1)
			index++
			second = node.Content.MaybeChild(index)
		default:
			first, second = node.Content.MaybeChild(index-1), at.Node(d+1)
		}
		if first != nil && !first.Type.IsTextblock() && joinable(first, second) &&
			node.CanReplace(index, index+1, model.EmptyFragment) {
			return pos, true, nil
		}
		if d == 0 {
			return 0, false, nil
		}
		if after {
			pos = at.MustAfter(d)
		} else {
			pos = at.MustBefore(d)
		}
	}
}

// Join joins the blocks around pos.
func (tr *Transform) Join(pos int) error {
	before, err := tr.Doc.Resolve(pos - 1)
	if err != nil {
		return err
	}
	parent := before.Parent()
	t := parent.Type
	linebreaks := keepLinebreaks
	mapFrom := len(tr.Steps)
	if t.InlineContent {
		linebreaks = linebreaksInto(t)
		if linebreaks == nodesToNewlines {
			after, err := tr.Doc.Resolve(pos + 1)
			if err != nil {
				return err
			}
			if err := tr.replaceLinebreaks(after.Parent(), after.MustBefore(after.Depth), mapFrom); err != nil {
				return err
			}
		}
		match := parent.ContentMatchAt(before.ParentIndex())
		if err := tr.clearIncompatible(pos, t, match, linebreaks == keepLinebreaks); err != nil {
			return err
		}
	}
	mapping := tr.Mapping.Slice(mapFrom)
	start := mapping.Map(pos-1, 1)
	if err := tr.Step(&ReplaceStep{start, mapping.Map(pos+1, -1), model.EmptySlice, true}); err != nil {
		return err
	}
	if linebreaks != newlinesToNodes {
		return nil
	}
	full, err := tr.Doc.Resolve(start)
	if err != nil {
		return err
	}
	return tr.replaceNewlines(full.Parent(), full.MustBefore(full.Depth), len(tr.Steps))
}

// InsertPoint returns a position near pos where a node of type t can be inserted, searching upwards at
// the edge of parents.
func InsertPoint(doc *model.Node, pos int, t *model.NodeType) (point int, ok bool, err error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return 0, false, err
	}
	if index := at.ParentIndex(); at.Parent().CanReplaceWith(index, index, t, nil) {
		return pos, true, nil
	}
	if at.ParentOffset == 0 {
		for d := at.Depth - 1; d >= 0; d-- {
			index := at.Index(d)
			if at.Node(d).CanReplaceWith(index, index, t, nil) {
				return at.MustBefore(d + 1), true, nil
			}
			if index > 0 {
				return 0, false, nil
			}
		}
	}
	if at.ParentOffset == at.Parent().Content.Size {
		for d := at.Depth - 1; d >= 0; d-- {
			index := at.IndexAfter(d)
			if at.Node(d).CanReplaceWith(index, index, t, nil) {
				return at.MustAfter(d + 1), true, nil
			}
			if index < at.Node(d).Content.ChildCount() {
				return 0, false, nil
			}
		}
	}
	return 0, false, nil
}

// DropPoint returns where a dropped slice goes: the closest position around pos that accepts it, if
// necessary wrapped.
func DropPoint(doc *model.Node, pos int, slice *model.Slice) (point int, ok bool, err error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return 0, false, err
	}
	if slice.Content.Size == 0 {
		return pos, true, nil
	}
	content := contentAt(slice.Content, slice.OpenStart)
	passes := 1
	if slice.OpenStart == 0 && slice.Size() > 0 {
		passes = 2
	}
	for pass := 1; pass <= passes; pass++ {
		for d := at.Depth; d >= 0; d-- {
			node, index := at.Node(d), at.Index(d)
			insertAfter := d < at.Depth && at.Pos*2 > at.Start(d+1)+at.End(d+1)
			if insertAfter {
				index++
			}
			// The other side is only tried without wrapping.
			sides := 1
			if d < at.Depth {
				sides = 2
			}
			for side := 0; side < sides; side++ {
				if side == 1 {
					if insertAfter {
						index--
					} else {
						index++
					}
					insertAfter = !insertAfter
				}
				if !acceptsDrop(node, index, content, pass == 2) {
					continue
				}
				switch {
				case d == at.Depth:
					return at.Pos, true, nil
				case insertAfter:
					return at.MustAfter(d + 1), true, nil
				}
				return at.MustBefore(d + 1), true, nil
			}
		}
	}
	return 0, false, nil
}

func acceptsDrop(node *model.Node, index int, content *model.Fragment, wrapped bool) bool {
	if !wrapped {
		return node.CanReplace(index, index, content)
	}
	wrapping, ok := node.ContentMatchAt(index).FindWrapping(content.FirstChild().Type)
	return ok && len(wrapping) > 0 && node.CanReplaceWith(index, index, wrapping[0], nil)
}
