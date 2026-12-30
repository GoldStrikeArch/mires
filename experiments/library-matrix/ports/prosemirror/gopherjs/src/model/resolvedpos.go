package model

import (
	"strconv"
	"strings"
)

// ResolvedPos is a position with the nodes around it.
type ResolvedPos struct {
	Pos          int
	Depth        int
	ParentOffset int
	path         []pathLevel
}

// pathLevel is an ancestor of a position, the index of the child it points at, and where that
// child starts.
type pathLevel struct {
	node          *Node
	index, offset int
}

// positionCache holds the last positions that were resolved in a document. Upstream keeps it in a
// WeakMap; here it is a part of the node, and lives exactly as long.
type positionCache struct {
	resolved []*ResolvedPos
	oldest   int
}

const positionCacheSize = 12

// Resolve returns the position with the nodes around it.
func (n *Node) Resolve(pos int) (*ResolvedPos, error) {
	cache := &n.positions
	for _, known := range cache.resolved {
		if known.Pos == pos {
			return known, nil
		}
	}
	resolved, err := n.resolveUncached(pos)
	if err != nil {
		return nil, err
	}
	if len(cache.resolved) < positionCacheSize {
		cache.resolved = append(cache.resolved, resolved)
	} else {
		cache.resolved[cache.oldest] = resolved
	}
	cache.oldest = (cache.oldest + 1) % positionCacheSize
	return resolved, nil
}

func (n *Node) resolveUncached(pos int) (*ResolvedPos, error) {
	if pos < 0 || pos > n.Content.Size {
		return nil, NewRangeError("Position ", strconv.Itoa(pos), " out of range")
	}
	var path []pathLevel
	node, start, parentOffset := n, 0, pos
	for {
		index, offset, err := node.Content.findIndex(parentOffset)
		if err != nil {
			return nil, err
		}
		path = append(path, pathLevel{node, index, start + offset})
		rest := parentOffset - offset
		if rest == 0 {
			break
		}
		child := node.Content.Children[index]
		if child.IsText() {
			break
		}
		node = child
		parentOffset = rest - 1
		start += offset + 1
	}
	return &ResolvedPos{pos, len(path) - 1, parentOffset, path}, nil
}

func (r *ResolvedPos) Doc() *Node           { return r.path[0].node }
func (r *ResolvedPos) Parent() *Node        { return r.path[r.Depth].node }
func (r *ResolvedPos) Node(depth int) *Node { return r.path[depth].node }
func (r *ResolvedPos) Index(depth int) int  { return r.path[depth].index }
func (r *ResolvedPos) ParentIndex() int     { return r.path[r.Depth].index }

// TextOffset is the distance to the start of the text node that the position is in.
func (r *ResolvedPos) TextOffset() int { return r.Pos - r.path[r.Depth].offset }

// IndexAfter is the index after the position in the ancestor at a depth.
func (r *ResolvedPos) IndexAfter(depth int) int {
	if depth == r.Depth && r.TextOffset() == 0 {
		return r.path[depth].index
	}
	return r.path[depth].index + 1
}

// Start is where the content of the ancestor at a depth starts.
func (r *ResolvedPos) Start(depth int) int {
	if depth == 0 {
		return 0
	}
	return r.path[depth-1].offset + 1
}

// End is where the content of the ancestor at a depth ends.
func (r *ResolvedPos) End(depth int) int { return r.Start(depth) + r.Node(depth).Content.Size }

// Before is the position before the ancestor at a depth. Depth+1 stands for the position itself.
func (r *ResolvedPos) Before(depth int) (int, error) {
	if depth == 0 {
		return 0, NewRangeError("There is no position before the top-level node")
	}
	if depth == r.Depth+1 {
		return r.Pos, nil
	}
	return r.path[depth-1].offset, nil
}

// After is the position after the ancestor at a depth. Depth+1 stands for the position itself.
func (r *ResolvedPos) After(depth int) (int, error) {
	if depth == 0 {
		return 0, NewRangeError("There is no position after the top-level node")
	}
	if depth == r.Depth+1 {
		return r.Pos, nil
	}
	return r.path[depth-1].offset + r.path[depth].node.Size(), nil
}

// MustBefore is Before for a depth that is known to be above zero.
func (r *ResolvedPos) MustBefore(depth int) int { return must(r.Before(depth)) }

// MustAfter is After for a depth that is known to be above zero.
func (r *ResolvedPos) MustAfter(depth int) int { return must(r.After(depth)) }

func must(pos int, err error) int {
	if err != nil {
		panic(err)
	}
	return pos
}

// NodeAfter returns the node after the position, or nil. In a text node it is the rest of it.
func (r *ResolvedPos) NodeAfter() *Node {
	child := r.Parent().Content.MaybeChild(r.ParentIndex())
	if offset := r.TextOffset(); offset > 0 {
		return child.cut(offset, child.Size())
	}
	return child
}

// NodeBefore returns the node before the position, or nil.
func (r *ResolvedPos) NodeBefore() *Node {
	content := r.Parent().Content
	if offset := r.TextOffset(); offset > 0 {
		return content.Child(r.ParentIndex()).cut(0, offset)
	}
	return content.MaybeChild(r.ParentIndex() - 1)
}

// Marks returns the marks that text typed here gets.
func (r *ResolvedPos) Marks() []*Mark {
	content, index := r.Parent().Content, r.ParentIndex()
	if content.Size == 0 {
		return nil
	}
	if r.TextOffset() > 0 {
		return content.Child(index).Marks
	}
	main, other := content.MaybeChild(index-1), content.MaybeChild(index)
	if main == nil {
		main, other = other, nil
	}
	var marks []*Mark
	for _, mark := range main.Marks {
		if !mark.Type.Spec.NotInclusive || other != nil && mark.IsInSet(other.Marks) {
			marks = append(marks, mark)
		}
	}
	return marks
}

// SharedDepth is the depth of the deepest ancestor that pos is also in.
func (r *ResolvedPos) SharedDepth(pos int) int {
	for depth := r.Depth; depth > 0; depth-- {
		if r.Start(depth) <= pos && r.End(depth) >= pos {
			return depth
		}
	}
	return 0
}

func (r *ResolvedPos) String() string {
	var levels []string
	for i := 1; i <= r.Depth; i++ {
		levels = append(levels, r.Node(i).Type.Name+"_"+strconv.Itoa(r.Index(i-1)))
	}
	return strings.Join(levels, "/") + ":" + strconv.Itoa(r.ParentOffset)
}

// NodeRange is a flat range of siblings between two positions, at a depth that both share.
type NodeRange struct {
	From, To *ResolvedPos
	Depth    int
}

func (r *NodeRange) Start() int      { return r.From.MustBefore(r.Depth + 1) }
func (r *NodeRange) End() int        { return r.To.MustAfter(r.Depth + 1) }
func (r *NodeRange) Parent() *Node   { return r.From.Node(r.Depth) }
func (r *NodeRange) StartIndex() int { return r.From.Index(r.Depth) }
func (r *NodeRange) EndIndex() int   { return r.To.IndexAfter(r.Depth) }

// BlockRange returns the range around two positions in the closest ancestor that accept allows, or
// nil. As upstream, accept only counts when the positions are in order; nil allows all nodes.
func (r *ResolvedPos) BlockRange(other *ResolvedPos, accept func(*Node) bool) *NodeRange {
	if other.Pos < r.Pos {
		return other.BlockRange(r, nil)
	}
	depth := r.Depth
	if r.Parent().Type.InlineContent || r.Pos == other.Pos {
		depth--
	}
	for ; depth >= 0; depth-- {
		if other.Pos <= r.End(depth) && (accept == nil || accept(r.Node(depth))) {
			return &NodeRange{r, other, depth}
		}
	}
	return nil
}
