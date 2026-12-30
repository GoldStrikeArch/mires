package model

// Replace returns the document with a range replaced by a slice. Nodes that are open on both sides
// of an edge are joined.
func (n *Node) Replace(from, to int, slice *Slice) (*Node, error) {
	start, err := n.Resolve(from)
	if err != nil {
		return nil, err
	}
	end, err := n.Resolve(to)
	if err != nil {
		return nil, err
	}
	if slice.OpenStart > start.Depth {
		return nil, newError(ReplaceError, "Inserted content deeper than insertion position")
	}
	if start.Depth-slice.OpenStart != end.Depth-slice.OpenEnd {
		return nil, newError(ReplaceError, "Inconsistent open depths")
	}
	return replaceOuter(start, end, slice, 0)
}

func replaceOuter(from, to *ResolvedPos, slice *Slice, depth int) (*Node, error) {
	index, node := from.Index(depth), from.Node(depth)
	if index == to.Index(depth) && depth < from.Depth-slice.OpenStart {
		inner, err := replaceOuter(from, to, slice, depth+1)
		if err != nil {
			return nil, err
		}
		return node.Copy(node.Content.ReplaceChild(index, inner)), nil
	}
	if slice.Content.Size == 0 {
		content, err := replaceTwoWay(from, to, depth)
		if err != nil {
			return nil, err
		}
		return closeNode(node, content)
	}
	if slice.OpenStart == 0 && slice.OpenEnd == 0 && from.Depth == depth && to.Depth == depth {
		content := node.Content.Cut(0, from.ParentOffset).Append(slice.Content)
		return closeNode(node, content.Append(node.Content.Cut(to.ParentOffset, node.Content.Size)))
	}
	start, end, err := prepareSlice(slice, from)
	if err != nil {
		return nil, err
	}
	content, err := replaceThreeWay(from, start, end, to, depth)
	if err != nil {
		return nil, err
	}
	return closeNode(node, content)
}

func checkJoin(main, sub *Node) error {
	if !sub.Type.CompatibleContent(main.Type) {
		return newError(ReplaceError, "Cannot join ", sub.Type.Name, " onto ", main.Type.Name)
	}
	return nil
}

func joinable(before, after *ResolvedPos, depth int) (*Node, error) {
	node := before.Node(depth)
	return node, checkJoin(node, after.Node(depth))
}

func closeNode(node *Node, content *Fragment) (*Node, error) {
	if !node.Type.ValidContent(content) {
		return nil, newError(ReplaceError, "Invalid content for node ", node.Type.Name)
	}
	return node.Copy(content), nil
}

// appendRange adds the children of the node at a depth that are after start and before end. Either
// can be nil.
func appendRange(target []*Node, start, end *ResolvedPos, depth int) []*Node {
	at := end
	if at == nil {
		at = start
	}
	node := at.Node(depth)
	startIndex, endIndex := 0, len(node.Content.Children)
	if end != nil {
		endIndex = end.Index(depth)
	}
	if start != nil {
		startIndex = start.Index(depth)
		if start.Depth > depth {
			startIndex++
		} else if start.TextOffset() > 0 {
			target = appendNode(target, start.NodeAfter())
			startIndex++
		}
	}
	for i := startIndex; i < endIndex; i++ {
		target = appendNode(target, node.Content.Children[i])
	}
	if end != nil && end.Depth == depth && end.TextOffset() > 0 {
		target = appendNode(target, end.NodeBefore())
	}
	return target
}

// appendTwoWay adds the join of the nodes at a depth.
func appendTwoWay(target []*Node, node *Node, from, to *ResolvedPos, depth int) ([]*Node, error) {
	content, err := replaceTwoWay(from, to, depth)
	if err != nil {
		return nil, err
	}
	closed, err := closeNode(node, content)
	if err != nil {
		return nil, err
	}
	return appendNode(target, closed), nil
}

func replaceTwoWay(from, to *ResolvedPos, depth int) (*Fragment, error) {
	content := appendRange(nil, nil, from, depth)
	if from.Depth > depth {
		node, err := joinable(from, to, depth+1)
		if err != nil {
			return nil, err
		}
		if content, err = appendTwoWay(content, node, from, to, depth+1); err != nil {
			return nil, err
		}
	}
	return newFragment(appendRange(content, to, nil, depth)), nil
}

func replaceThreeWay(from, start, end, to *ResolvedPos, depth int) (*Fragment, error) {
	var openStart, openEnd *Node
	var err error
	if from.Depth > depth {
		if openStart, err = joinable(from, start, depth+1); err != nil {
			return nil, err
		}
	}
	if to.Depth > depth {
		if openEnd, err = joinable(end, to, depth+1); err != nil {
			return nil, err
		}
	}
	content := appendRange(nil, nil, from, depth)
	if openStart != nil && openEnd != nil && start.Index(depth) == end.Index(depth) {
		if err := checkJoin(openStart, openEnd); err != nil {
			return nil, err
		}
		inner, err := replaceThreeWay(from, start, end, to, depth+1)
		if err != nil {
			return nil, err
		}
		closed, err := closeNode(openStart, inner)
		if err != nil {
			return nil, err
		}
		content = appendNode(content, closed)
	} else {
		if openStart != nil {
			if content, err = appendTwoWay(content, openStart, from, start, depth+1); err != nil {
				return nil, err
			}
		}
		content = appendRange(content, start, end, depth)
		if openEnd != nil {
			if content, err = appendTwoWay(content, openEnd, end, to, depth+1); err != nil {
				return nil, err
			}
		}
	}
	return newFragment(appendRange(content, to, nil, depth)), nil
}

// prepareSlice wraps the slice in the ancestors it goes into, so that its ends resolve to the same
// depths.
func prepareSlice(slice *Slice, along *ResolvedPos) (start, end *ResolvedPos, err error) {
	extra := along.Depth - slice.OpenStart
	node := along.Node(extra).Copy(slice.Content)
	for i := extra - 1; i >= 0; i-- {
		node = along.Node(i).Copy(NewFragment(node))
	}
	if start, err = node.resolveUncached(slice.OpenStart + extra); err != nil {
		return nil, nil, err
	}
	end, err = node.resolveUncached(node.Content.Size - slice.OpenEnd - extra)
	return start, end, err
}
