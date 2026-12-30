package model

import (
	"strconv"
	"strings"
)

// Fragment is the persistent list of a node's children. Size counts the positions in it.
type Fragment struct {
	Children []*Node
	Size     int
}

var EmptyFragment = &Fragment{}

func newFragment(children []*Node) *Fragment {
	size := 0
	for _, child := range children {
		size += child.Size()
	}
	return &Fragment{children, size}
}

// NewFragment joins adjacent text nodes with the same marks.
func NewFragment(nodes ...*Node) *Fragment {
	if len(nodes) == 0 {
		return EmptyFragment
	}
	joined := make([]*Node, 0, len(nodes))
	for _, node := range nodes {
		joined = appendNode(joined, node)
	}
	return newFragment(joined)
}

// appendNode adds a node, or joins it with the text at the end.
func appendNode(nodes []*Node, node *Node) []*Node {
	if last := len(nodes) - 1; last >= 0 && node.IsText() && node.SameMarkup(nodes[last]) {
		nodes[last] = nodes[last].withText(nodes[last].Text.concat(node.Text))
		return nodes
	}
	return append(nodes, node)
}

func (f *Fragment) ChildCount() int       { return len(f.Children) }
func (f *Fragment) Child(index int) *Node { return f.Children[index] }
func (f *Fragment) FirstChild() *Node     { return f.MaybeChild(0) }
func (f *Fragment) LastChild() *Node      { return f.MaybeChild(len(f.Children) - 1) }

// MaybeChild returns nil when there is no such child.
func (f *Fragment) MaybeChild(index int) *Node {
	if index < 0 || index >= len(f.Children) {
		return nil
	}
	return f.Children[index]
}

// Append joins the text at the end of f with the text at the start of other.
func (f *Fragment) Append(other *Fragment) *Fragment {
	if other.Size == 0 {
		return f
	}
	if f.Size == 0 {
		return other
	}
	children := make([]*Node, 0, len(f.Children)+len(other.Children))
	children = append(children, f.Children...)
	children = appendNode(children, other.Children[0])
	return &Fragment{append(children, other.Children[1:]...), f.Size + other.Size}
}

func (f *Fragment) Cut(from, to int) *Fragment {
	if from == 0 && to == f.Size {
		return f
	}
	if to <= from {
		return EmptyFragment
	}
	var children []*Node
	size := 0
	for i, pos := 0, 0; pos < to; i++ {
		child := f.Children[i]
		end := pos + child.Size()
		if end > from {
			if pos < from || end > to {
				child = child.cut(from-pos, to-pos)
			}
			children = append(children, child)
			size += child.Size()
		}
		pos = end
	}
	return &Fragment{children, size}
}

func (f *Fragment) CutByIndex(from, to int) *Fragment {
	if from == to {
		return EmptyFragment
	}
	if from == 0 && to == len(f.Children) {
		return f
	}
	return newFragment(f.Children[from:to:to])
}

func (f *Fragment) ReplaceChild(index int, node *Node) *Fragment {
	current := f.Children[index]
	if current == node {
		return f
	}
	children := make([]*Node, len(f.Children))
	copy(children, f.Children)
	children[index] = node
	return &Fragment{children, f.Size + node.Size() - current.Size()}
}

func (f *Fragment) Equal(other *Fragment) bool {
	if len(f.Children) != len(other.Children) {
		return false
	}
	for i, child := range f.Children {
		if !child.Equal(other.Children[i]) {
			return false
		}
	}
	return true
}

// findIndex returns the index of the child at or after pos, and where it starts.
func (f *Fragment) findIndex(pos int) (index, offset int, err error) {
	if pos == 0 {
		return 0, pos, nil
	}
	if pos == f.Size {
		return len(f.Children), pos, nil
	}
	if pos > f.Size || pos < 0 {
		message := NewText("Position " + strconv.Itoa(pos) + " outside of fragment (")
		return 0, 0, &Error{RangeError, message.concat(f.Text()).concat(NewText(")"))}
	}
	for i, start := 0, 0; ; i++ {
		end := start + f.Children[i].Size()
		if end == pos {
			return i + 1, end, nil
		}
		if end > pos {
			return i, start, nil
		}
		start = end
	}
}

// NodesBetween calls visit with each node in a range, its position and its parent, which is nil for
// the top nodes of a fragment. The children of a node are visited only if it returns true. nodeStart
// is where the fragment starts.
func (f *Fragment) NodesBetween(from, to int, visit Visitor, nodeStart int, parent *Node) {
	for i, pos := 0, 0; pos < to; i++ {
		child := f.Children[i]
		end := pos + child.Size()
		if end > from && visit(child, nodeStart+pos, parent) && child.Content.Size > 0 {
			start := pos + 1
			child.Content.NodesBetween(max(0, from-start), min(child.Content.Size, to-start), visit, nodeStart+start, child)
		}
		pos = end
	}
}

// Visitor looks at a node, and says whether to visit its children.
type Visitor func(node *Node, pos int, parent *Node) bool

// Text describes the fragment for people.
func (f *Fragment) Text() Text { return NewText("<" + f.describeInner() + ">") }

func (f *Fragment) describeInner() string {
	children := make([]string, len(f.Children))
	for i, child := range f.Children {
		children[i] = child.describe()
	}
	return strings.Join(children, ", ")
}

// TextBetween collects the text in a range, with a separator between blocks.
func (f *Fragment) TextBetween(from, to int, blockSeparator, leafText string) Text {
	var text strings.Builder
	first := true
	f.NodesBetween(from, to, func(node *Node, pos int, _ *Node) bool {
		part := ""
		if node.IsText() {
			part = node.Text.cut(max(from, pos)-pos, min(node.Text.Len(), to-pos)).String()
		} else if node.IsLeaf() {
			part = leafText
		}
		if node.Type.IsBlock && (node.IsLeaf() && part != "" || node.Type.IsTextblock()) && blockSeparator != "" {
			if first {
				first = false
			} else {
				text.WriteString(blockSeparator)
			}
		}
		text.WriteString(part)
		return true
	}, 0, nil)
	return NewText(text.String())
}
