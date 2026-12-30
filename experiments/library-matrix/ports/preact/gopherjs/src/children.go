package main

import (
	"cmp"
	"strings"
)

// diff/children.js

// firstDOM returns the first DOM node of the children from start on, or of what follows the component.
func (v *vnode) firstDOM(start int) domNode {
	for index := start; index < len(v.children); index++ {
		if child := v.children[index]; child != nil && child.dom != nil {
			return child.dom
		}
	}
	if v.isDOM() {
		return nil
	}
	return v.domSibling()
}

func (v *vnode) domSibling() domNode {
	if v.parent == nil {
		return nil
	}
	return v.parent.firstDOM(v.index + 1)
}

func at(children []*vnode, index int) *vnode {
	if index < 0 || index >= len(children) {
		return nil
	}
	return children[index]
}

func diffChildren(
	parentDOM domNode, rendered child, parent, oldParent *vnode, context contextMap, namespace namespace,
	commit *commit, oldDOM domNode,
) (domNode, error) {
	var oldChildren []*vnode
	if oldParent != nil {
		oldChildren = oldParent.children
	}
	oldDOM, err := constructNewChildren(parent, rendered, oldChildren, oldDOM)
	if err != nil {
		return nil, err
	}

	var firstDOM domNode
	for index, child := range parent.children {
		if child == nil {
			continue
		}
		old := at(oldChildren, child.index)
		child.index = index
		result, err := diff(parentDOM, child, old, context, namespace, commit, oldDOM)
		if err != nil {
			return nil, err
		}

		var oldRef ref
		var previousDOM domNode
		if old != nil {
			oldRef, previousDOM = old.ref, old.dom
		}
		if oldRef != child.ref {
			if oldRef != nil {
				if err := applyRef(oldRef, nil, child, old); err != nil {
					return nil, err
				}
			}
			if child.ref != nil {
				commit.refs = append(commit.refs, refUpdate{child.ref, child.dom, child})
			}
		}
		if firstDOM == nil {
			firstDOM = child.dom
		}

		isInPlace := !child.isDOM() && child.original != 0 && oldDOM != nil && oldDOM == previousDOM
		switch {
		case child.needsInsertion && !isInPlace:
			oldDOM = insert(child, oldDOM, parentDOM, old == nil || old.original == 0)
		case !child.isDOM():
			oldDOM = result
		default:
			oldDOM = nextAfter(child.dom)
		}
		if old != nil && old.parent != nil {
			old.parent, old.dom = nil, nil
		}
		child.needsInsertion, child.isLISCandidate = false, false
	}
	parent.dom = firstDOM
	return oldDOM, nil
}

// toVNode returns the vnode of a child: a new one for text, a list or a vnode that is already in use.
func toVNode(item child) *vnode {
	switch item := item.(type) {
	case text:
		return createVNode(textNode(item), nil, nil)
	case children:
		return createVNode(&componentElement{fragmentType, &fragmentProps{item}}, nil, nil)
	case *vnode:
		return item.fresh()
	default:
		return nil
	}
}

// constructNewChildren matches the children with the old ones and marks those to insert or move. The
// skew follows how far insertions and removals have shifted the old positions.
func constructNewChildren(parent *vnode, rendered child, oldChildren []*vnode, oldDOM domNode) (domNode, error) {
	items, ok := rendered.(children)
	if !ok {
		items = children{rendered}
	}
	parent.children = make([]*vnode, len(items))
	remaining := len(oldChildren)
	skew := 0
	hasMoved := false

	for index, item := range items {
		child := toVNode(item)
		if child == nil {
			continue
		}
		parent.children[index] = child
		skewedIndex := index + skew
		child.parent = parent
		child.depth = parent.depth + 1
		child.index = findMatchingIndex(child, oldChildren, skewedIndex, remaining)
		old := at(oldChildren, child.index)
		if child.index != -1 {
			remaining--
		}
		if old != nil {
			old.isMatched = true
		}

		if old == nil || old.original == 0 {
			if child.index == -1 {
				skew += cmp.Compare(len(oldChildren), len(items))
			}
			child.needsInsertion = child.isDOM()
			continue
		}
		child.isLISCandidate = true
		switch distance := child.index - skewedIndex; distance {
		case -1, 0, 1:
			skew += distance
		default:
			skew -= cmp.Compare(distance, 0)
			hasMoved = true
		}
	}
	if hasMoved {
		markMoves(parent.children)
	}

	if remaining > 0 {
		for _, old := range oldChildren {
			if old == nil || old.isMatched {
				continue
			}
			if old.dom == oldDOM {
				oldDOM = old.domSibling()
			}
			if err := unmount(old, old, false); err != nil {
				return nil, err
			}
		}
	}
	return oldDOM, nil
}

// markMoves keeps a longest increasing run of old positions in place; the other matched children move.
func markMoves(children []*vnode) {
	var tails []int
	lengths := make([]int, len(children))
	for index, child := range children {
		if child == nil || !child.isLISCandidate {
			continue
		}
		low, high := 0, len(tails)
		for low < high {
			middle := (low + high) >> 1
			if tails[middle] < child.index {
				low = middle + 1
			} else {
				high = middle
			}
		}
		if low == len(tails) {
			tails = append(tails, child.index)
		} else {
			tails[low] = child.index
		}
		lengths[index] = low + 1
	}
	length := len(tails)
	for index := len(children) - 1; index >= 0; index-- {
		switch lengths[index] {
		case 0:
		case length:
			length--
		default:
			children[index].needsInsertion = true
		}
	}
}

func findMatchingIndex(child *vnode, oldChildren []*vnode, skewedIndex, remaining int) int {
	candidate := at(oldChildren, skewedIndex)
	if candidate == nil && child.key == nil && skewedIndex >= 0 && skewedIndex < len(oldChildren) {
		return skewedIndex
	}
	if child.matches(candidate) {
		return skewedIndex
	}
	unmatched := 0
	if candidate != nil && !candidate.isMatched {
		unmatched = 1
	}
	if remaining > unmatched {
		for index := min(skewedIndex, len(oldChildren)) - 1; index >= 0; index-- {
			if child.matches(oldChildren[index]) {
				return index
			}
		}
		for index := max(skewedIndex+1, 0); index < len(oldChildren); index++ {
			if child.matches(oldChildren[index]) {
				return index
			}
		}
	}
	return -1
}

func (v *vnode) matches(old *vnode) bool {
	return old != nil && !old.isMatched && old.key == v.key && old.kind.hasTypeOf(v.kind)
}

// insert puts the DOM of the vnode before oldDOM and returns the node that follows it.
func insert(vnode *vnode, oldDOM domNode, parentDOM domNode, isMounting bool) domNode {
	if !vnode.isDOM() {
		for _, child := range vnode.children {
			if child != nil {
				child.parent = vnode
				oldDOM = insert(child, oldDOM, parentDOM, false)
			}
		}
		return oldDOM
	}
	if oldDOM != nil && parentOf(oldDOM) == nil {
		oldDOM = vnode.domSibling()
		if oldDOM != nil && parentOf(oldDOM) == nil {
			oldDOM = nil
		}
	}
	dom, next := vnode.dom, oldDOM
	for next != nil && isComment(next) {
		next = nextAfter(next)
	}
	if dom != next {
		if !isMounting && has(parentDOM, "moveBefore") && parentOf(dom) != nil {
			parentDOM.Call("moveBefore", dom, oldDOM)
		} else {
			parentDOM.Call("insertBefore", dom, oldDOM)
		}
	}
	// Comments belong to the server's markup, except those that open a streamed part.
	following := nextAfter(dom)
	for following != nil && isComment(following) && !strings.HasPrefix(following.Get("data").String(), "$s") {
		following = nextAfter(following)
	}
	return following
}
