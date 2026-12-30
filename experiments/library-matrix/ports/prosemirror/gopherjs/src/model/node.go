package model

import "strings"

// Node is a node of a document tree. It never changes.
type Node struct {
	Type    *NodeType
	Attrs   *Object
	Marks   []*Mark
	Content *Fragment
	Text    Text // Empty for all nodes but text.

	positions positionCache
}

func (n *Node) IsText() bool { return n.Type.IsText }
func (n *Node) IsLeaf() bool { return n.Type.IsLeaf() }

// Size counts the positions that the node takes up in its parent.
func (n *Node) Size() int {
	if n.IsText() {
		return n.Text.Len()
	}
	if n.IsLeaf() {
		return 1
	}
	return 2 + n.Content.Size
}

func (n *Node) Equal(other *Node) bool {
	return n == other || n.SameMarkup(other) && n.Text.Equal(other.Text) && n.Content.Equal(other.Content)
}

func (n *Node) SameMarkup(other *Node) bool {
	return n.HasMarkup(other.Type, other.Attrs, other.Marks)
}

// HasMarkup compares with the default attributes when attrs is nil.
func (n *Node) HasMarkup(t *NodeType, attrs *Object, marks []*Mark) bool {
	if attrs == nil {
		attrs = t.defaultAttrs
	}
	return n.Type == t && n.Attrs.Equal(attrs) && SameMarkSet(n.Marks, marks)
}

// Copy returns the node with other content.
func (n *Node) Copy(content *Fragment) *Node {
	if n.Content == content {
		return n
	}
	return &Node{Type: n.Type, Attrs: n.Attrs, Marks: n.Marks, Content: content}
}

// WithMarks returns the node with other marks.
func (n *Node) WithMarks(marks []*Mark) *Node {
	if identical(n.Marks, marks) {
		return n
	}
	return &Node{Type: n.Type, Attrs: n.Attrs, Marks: marks, Content: n.Content, Text: n.Text}
}

func identical(a, b []*Mark) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func (n *Node) withText(text Text) *Node {
	return &Node{Type: n.Type, Attrs: n.Attrs, Marks: n.Marks, Content: n.Content, Text: text}
}

// cut takes positions that are relative to the start of the node, and can be outside of it.
func (n *Node) cut(from, to int) *Node {
	if n.IsText() {
		from, to = max(0, from), min(n.Text.Len(), to)
		if from == 0 && to == n.Text.Len() {
			return n
		}
		return n.withText(n.Text.cut(from, to))
	}
	return n.Copy(n.Content.Cut(max(0, from-1), min(n.Content.Size, to-1)))
}

// Slice cuts out the part of the document between two positions.
func (n *Node) Slice(from, to int, includeParents bool) (*Slice, error) {
	if from == to {
		return EmptySlice, nil
	}
	start, err := n.Resolve(from)
	if err != nil {
		return nil, err
	}
	end, err := n.Resolve(to)
	if err != nil {
		return nil, err
	}
	depth := 0
	if !includeParents {
		depth = start.SharedDepth(to)
	}
	offset := start.Start(depth)
	content := start.Node(depth).Content.Cut(from-offset, to-offset)
	return &Slice{content, start.Depth - depth, end.Depth - depth}, nil
}

// NodesBetween visits the descendants of n between two positions.
func (n *Node) NodesBetween(from, to int, visit Visitor) { n.Content.NodesBetween(from, to, visit, 0, n) }

// NodeAt returns the node after a position, or nil.
func (n *Node) NodeAt(pos int) (*Node, error) {
	for {
		index, offset, err := n.Content.findIndex(pos)
		if err != nil {
			return nil, err
		}
		child := n.Content.MaybeChild(index)
		if child == nil || offset == pos || child.IsText() {
			return child, nil
		}
		n = child
		pos -= offset + 1
	}
}

func (n *Node) RangeHasMark(from, to int, t *MarkType) bool {
	found := false
	if to > from {
		n.NodesBetween(from, to, func(node *Node, _ int, _ *Node) bool {
			if t.IsInSet(node.Marks) {
				found = true
			}
			return !found
		})
	}
	return found
}

// ContentMatchAt returns the state of the content match after the first index children.
func (n *Node) ContentMatchAt(index int) *ContentMatch {
	match := n.Type.ContentMatch.MatchFragment(n.Content, 0, index)
	if match == nil {
		panic("prosemirror: ContentMatchAt called on a node with invalid content")
	}
	return match
}

// CanReplace reports whether the children between two indices can be replaced.
func (n *Node) CanReplace(from, to int, replacement *Fragment) bool {
	match := n.ContentMatchAt(from).MatchFragment(replacement, 0, len(replacement.Children))
	return n.endsValidly(match, to) && n.Type.allowsContentMarks(replacement)
}

// CanReplaceWith is CanReplace for a node of the given type.
func (n *Node) CanReplaceWith(from, to int, t *NodeType, marks []*Mark) bool {
	return n.Type.AllowsMarks(marks) && n.endsValidly(n.ContentMatchAt(from).MatchType(t), to)
}

// endsValidly continues a match with the children from index on.
func (n *Node) endsValidly(match *ContentMatch, index int) bool {
	if match != nil {
		match = match.MatchFragment(n.Content, index, len(n.Content.Children))
	}
	return match != nil && match.ValidEnd
}

// Check returns an error when the node or one below it breaks the schema.
func (n *Node) Check() error {
	if err := n.Type.CheckContent(n.Content); err != nil {
		return err
	}
	if err := n.Type.attributes.check(n.Type.Name, "node", n.Attrs); err != nil {
		return err
	}
	var set []*Mark
	for _, mark := range n.Marks {
		if err := mark.Type.attributes.check(mark.Type.Name, "mark", mark.Attrs); err != nil {
			return err
		}
		set = mark.AddToSet(set)
	}
	if !SameMarkSet(set, n.Marks) {
		var names []string
		for _, mark := range n.Marks {
			names = append(names, mark.Type.Name)
		}
		return NewRangeError("Invalid collection of marks for node ", n.Type.Name, ": ", strings.Join(names, ","))
	}
	for _, child := range n.Content.Children {
		if err := child.Check(); err != nil {
			return err
		}
	}
	return nil
}

// Describe describes the node for people.
func (n *Node) Describe() Text { return NewText(n.describe()) }

func (n *Node) describe() string {
	name := n.Type.Name
	if n.IsText() {
		name = quote(n.Text.String())
	} else if n.Content.Size > 0 {
		name += "(" + n.Content.describeInner() + ")"
	}
	for i := len(n.Marks) - 1; i >= 0; i-- {
		name = n.Marks[i].Type.Name + "(" + name + ")"
	}
	return name
}
