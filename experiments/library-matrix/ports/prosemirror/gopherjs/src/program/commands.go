package program

import (
	"strconv"

	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/transform"
)

// choice holds the random choices of one edit.
type choice struct {
	from, to  int
	span, far float64
	pick      int
}

// settle never splits a surrogate pair, like the selections an editor gets from the browser.
func settle(doc *model.Node, pos int) (int, error) {
	at, err := doc.Resolve(pos)
	if err != nil {
		return 0, err
	}
	if offset := at.TextOffset(); offset > 0 {
		if at.Parent().Content.Child(at.ParentIndex()).Text.SplitsPair(offset) {
			return pos - 1, nil
		}
	}
	return pos, nil
}

func after(doc *model.Node, from int, distance float64) (int, error) {
	pos := from + int(distance)
	if pos > doc.Content.Size {
		pos = doc.Content.Size
	}
	return settle(doc, pos)
}

func anywhere(doc *model.Node, at float64) (int, error) {
	return settle(doc, int(at*float64(doc.Content.Size+1)))
}

func inTextblock(doc *model.Node, pos int) (bool, error) {
	at, err := doc.Resolve(pos)
	return err == nil && at.Parent().Type.InlineContent, err
}

// copyRange returns an empty slice unless the range starts and ends in textblocks, as a text
// selection does.
func copyRange(doc *model.Node, from, to int, includeParents bool) (*model.Slice, error) {
	for _, pos := range []int{from, to} {
		if inside, err := inTextblock(doc, pos); !inside {
			return model.EmptySlice, err
		}
	}
	return doc.Slice(from, to, includeParents)
}

// The commands: what the user does. Each edits the transform, or leaves it alone when it does not
// apply.

func (c *content) typeText(tr *transform.Transform, ch choice) error {
	at, err := tr.Doc.Resolve(ch.from)
	if err != nil {
		return err
	}
	parent := at.Parent().Type
	text := c.write(1+ch.pick%20, parent.Spec.Code)
	if !parent.InlineContent {
		return tr.Insert(ch.from, c.node("paragraph", nil, c.text(text, nil)))
	}
	end := ch.from
	if ch.pick%4 == 0 {
		end = ch.to
	}
	return tr.ReplaceWith(ch.from, end, c.text(text, at.Marks()))
}

func (c *content) backspace(tr *transform.Transform, ch choice) error {
	return tr.Delete(ch.from, ch.to)
}

func (c *content) deleteRange(tr *transform.Transform, ch choice) error {
	end, err := after(tr.Doc, ch.to, ch.far*ch.far*120)
	if err != nil {
		return err
	}
	return tr.DeleteRange(ch.from, end)
}

func (c *content) toggleMark(tr *transform.Transform, ch choice) error {
	var mark *model.Mark
	switch ch.pick % 6 {
	case 0:
		mark = c.link(ch.pick)
	case 1:
		mark = c.comment(ch.pick)
	case 2:
		mark = c.mark("em")
	case 3:
		mark = c.mark("strong")
	case 4:
		mark = c.mark("code")
	default:
		return tr.RemoveAllMarks(ch.from, ch.to)
	}
	switch {
	case !tr.Doc.RangeHasMark(ch.from, ch.to, mark.Type):
		return tr.AddMark(ch.from, ch.to, mark)
	case ch.pick&64 != 0:
		return tr.RemoveMarkType(ch.from, ch.to, mark.Type)
	}
	return tr.RemoveMark(ch.from, ch.to, mark)
}

func (c *content) split(tr *transform.Transform, ch choice) error {
	at, err := tr.Doc.Resolve(ch.from)
	if err != nil {
		return err
	}
	levels := 1 + ch.pick%2
	var typesAfter []*transform.NodeSpecifier
	if at.ParentOffset == at.Parent().Content.Size && at.Parent().Type == c.nodeType("heading") {
		typesAfter = make([]*transform.NodeSpecifier, levels)
		typesAfter[levels-1] = &transform.NodeSpecifier{Type: c.nodeType("paragraph")}
	}
	if can, err := transform.CanSplit(tr.Doc, ch.from, levels, typesAfter); !can {
		return err
	}
	return tr.Split(ch.from, levels, typesAfter)
}

func (c *content) join(tr *transform.Transform, ch choice) error {
	if ch.pick%3 != 0 {
		point, ok, err := transform.JoinPoint(tr.Doc, ch.from, ch.pick&8 != 0)
		if !ok {
			return err
		}
		return tr.Join(point)
	}
	at, err := tr.Doc.Resolve(ch.from)
	if err != nil || at.Depth == 0 {
		return err
	}
	before := at.MustBefore(at.Depth)
	if can, err := transform.CanJoin(tr.Doc, before); !can {
		return err
	}
	return tr.Join(before)
}

func blockRange(doc *model.Node, ch choice, accept func(*model.Node) bool) (*model.NodeRange, error) {
	from, err := doc.Resolve(ch.from)
	if err != nil {
		return nil, err
	}
	to, err := doc.Resolve(ch.to)
	if err != nil {
		return nil, err
	}
	return from.BlockRange(to, accept), nil
}

func (c *content) wrap(tr *transform.Transform, ch choice) error {
	r, err := blockRange(tr.Doc, ch, nil)
	if r == nil {
		return err
	}
	var wrapping []transform.NodeSpecifier
	switch ch.pick % 3 {
	case 0:
		wrapping = transform.FindWrapping(r, c.nodeType("blockquote"), nil)
	case 1:
		wrapping = transform.FindWrapping(r, c.nodeType("bullet_list"), nil)
	default:
		wrapping = transform.FindWrapping(r, c.nodeType("ordered_list"), numberAttrs("order", 1+ch.pick%9))
	}
	if wrapping == nil {
		return nil
	}
	return tr.Wrap(r, wrapping)
}

func (c *content) lift(tr *transform.Transform, ch choice) error {
	var accept func(*model.Node) bool
	if ch.pick%4 == 0 {
		listItem := c.nodeType("list_item")
		accept = func(node *model.Node) bool {
			first := node.Content.FirstChild()
			return first != nil && first.Type == listItem
		}
	}
	r, err := blockRange(tr.Doc, ch, accept)
	if r == nil {
		return err
	}
	target, ok := transform.LiftTarget(r)
	if !ok {
		return nil
	}
	return tr.Lift(r, target)
}

func (c *content) setBlockType(tr *transform.Transform, ch choice) error {
	switch ch.pick % 3 {
	case 0:
		return tr.SetBlockType(ch.from, ch.to, c.nodeType("paragraph"), nil)
	case 1:
		return tr.SetBlockType(ch.from, ch.to, c.nodeType("heading"), numberAttrs("level", 1+ch.pick%4))
	}
	return tr.SetBlockType(ch.from, ch.to, c.nodeType("code_block"), nil)
}

func (c *content) paste(tr *transform.Transform, ch choice) error {
	start, err := anywhere(tr.Doc, ch.far)
	if err != nil {
		return err
	}
	end, err := after(tr.Doc, start, ch.span*160)
	if err != nil {
		return err
	}
	slice, err := copyRange(tr.Doc, start, end, ch.pick%8 == 0)
	if err != nil || slice.Size() == 0 {
		return err
	}
	if ch.pick&16 != 0 {
		return tr.Replace(ch.from, ch.to, slice)
	}
	return tr.ReplaceRange(ch.from, ch.to, slice)
}

func (c *content) insertNode(tr *transform.Transform, ch choice) error {
	var node *model.Node
	switch ch.pick % 4 {
	case 0:
		node = c.node("horizontal_rule", nil)
	case 1:
		node = c.image()
	case 2:
		node = c.nodeType("table").CreateAndFill()
	default:
		node = c.node("heading", numberAttrs("level", 2), c.text(c.write(5, false), nil))
	}
	end := ch.from
	if ch.pick&16 != 0 {
		end = ch.to
	}
	return tr.ReplaceRangeWith(ch.from, end, node)
}

func (c *content) setAttrs(tr *transform.Transform, ch choice) error {
	at, err := tr.Doc.Resolve(ch.from)
	if err != nil {
		return err
	}
	value := 1 + ch.pick%9
	heading, orderedList := c.nodeType("heading"), c.nodeType("ordered_list")
	depth := at.Depth
	for depth > 0 && at.Node(depth).Type != heading && at.Node(depth).Type != orderedList {
		depth--
	}
	switch {
	case depth > 0:
		pos, attr, other := at.MustBefore(depth), "order", "bullet_list"
		if at.Node(depth).Type == heading {
			attr, other = "level", "paragraph"
		}
		if ch.pick&16 != 0 {
			return tr.SetNodeAttribute(pos, attr, model.Number(value))
		}
		return tr.SetNodeMarkup(pos, c.nodeType(other), nil)
	case at.Depth > 0 && ch.pick&32 != 0:
		return tr.SetNodeMarkup(at.MustBefore(at.Depth), heading, numberAttrs("level", value))
	case ch.pick&64 != 0:
		return tr.SetDocAttribute("version", model.Number(value))
	}
	return tr.SetDocAttribute("version", model.Str("x"+strconv.Itoa(value)))
}

// findImage returns the first image in the 400 positions from a position on.
func (c *content) findImage(doc *model.Node, from int) (found int, ok bool) {
	image := c.nodeType("image")
	end := from + 400
	if end > doc.Content.Size {
		end = doc.Content.Size
	}
	doc.NodesBetween(from, end, func(node *model.Node, pos int, _ *model.Node) bool {
		if !ok && pos >= from && node.Type == image {
			found, ok = pos, true
		}
		return !ok
	})
	return found, ok
}

func (c *content) nodeMark(tr *transform.Transform, ch choice) error {
	pos, ok := c.findImage(tr.Doc, ch.from)
	if !ok {
		return nil
	}
	mark := c.mark("em")
	if ch.pick%3 != 0 {
		mark = c.comment(ch.pick)
	}
	node, err := tr.Doc.NodeAt(pos)
	switch {
	case err != nil:
		return err
	case !mark.IsInSet(node.Marks):
		return tr.AddNodeMark(pos, mark)
	case ch.pick&64 != 0:
		return tr.RemoveNodeMarkType(pos, mark.Type)
	}
	return tr.RemoveNodeMark(pos, mark)
}

func (c *content) move(tr *transform.Transform, ch choice) error {
	slice, err := copyRange(tr.Doc, ch.from, ch.to, false)
	if err != nil {
		return err
	}
	target, err := anywhere(tr.Doc, ch.far)
	if err != nil || slice.Size() == 0 {
		return err
	}
	point, ok, err := transform.DropPoint(tr.Doc, target, slice)
	if err != nil {
		return err
	}
	if !ok {
		point = target
	}
	if err := tr.DeleteRange(ch.from, ch.to); err != nil {
		return err
	}
	pos := tr.Mapping.Map(point, 1)
	if slice.OpenStart == 0 && slice.OpenEnd == 0 && slice.Content.ChildCount() == 1 {
		return tr.ReplaceRangeWith(pos, pos, slice.Content.FirstChild())
	}
	return tr.ReplaceRange(pos, pos, slice)
}

// raw applies steps that no command has checked, as a faulty or malicious peer would send them.
func (c *content) raw(tr *transform.Transform, ch choice) error {
	structure := ch.pick&16 != 0
	switch ch.pick % 4 {
	case 0:
		start, err := anywhere(tr.Doc, ch.far)
		if err != nil {
			return err
		}
		end, err := after(tr.Doc, start, 30)
		if err != nil {
			return err
		}
		slice, err := tr.Doc.Slice(start, end, false)
		if err != nil {
			return err
		}
		return tr.Step(&transform.ReplaceStep{From: ch.from, To: ch.to, Slice: slice, Structure: structure})
	case 1:
		end, err := after(tr.Doc, ch.to, ch.far*40)
		if err != nil {
			return err
		}
		quote := known(c.nodeType("blockquote").Create(nil, model.EmptyFragment, nil))
		return tr.Step(&transform.ReplaceAroundStep{
			From: ch.from, To: end, GapFrom: ch.from, GapTo: ch.to,
			Slice: model.ClosedSlice(model.NewFragment(quote)), Insert: 1, Structure: structure,
		})
	case 2:
		at, err := tr.Doc.Resolve(ch.from)
		if err != nil {
			return err
		}
		levels := 1 + (ch.pick>>4)%3
		if levels > at.Depth {
			levels = at.Depth
		}
		return tr.Split(ch.from, levels, nil)
	}
	node, err := tr.Doc.NodeAt(ch.from)
	if err != nil {
		return err
	}
	if node == nil || node.IsText() || node.Type == c.nodeType("heading") {
		return tr.Step(&transform.AttrStep{Pos: ch.from, Attr: "level", Value: model.Str("x")})
	}
	return nil
}
