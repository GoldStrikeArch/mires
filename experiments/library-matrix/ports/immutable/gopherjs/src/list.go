package main

// List.js of Immutable.js 5.2.1 for int32 values: a 32-way trie of fixed depth plus a tail node with
// the last one to 32 values. origin and capacity are the raw indices of the first value and of the
// end, so shifting and unshifting move the origin.

const maxListSize = 1073741824

// vnode is `VNode`: a branch holds children and a leaf holds values. The slices may be shorter than
// 32. A leaf slot outside the list's bounds holds 0, which nothing reads.
type vnode struct {
	leaf     bool
	owner    *ownerID
	children []*vnode
	values   []int32
}

func newBranch(owner *ownerID, children []*vnode) *vnode {
	return &vnode{owner: owner, children: children}
}

// A leaf has room for its 32 values, so that a mutation session appends in place.
func newLeaf(owner *ownerID, values []int32) *vnode {
	copied := make([]int32, len(values), trieSize)
	copy(copied, values)
	return &vnode{leaf: true, owner: owner, values: copied}
}

func (n *vnode) isEmpty() bool { return len(n.children) == 0 && len(n.values) == 0 }

func (n *vnode) childAt(idx int32) *vnode {
	if n == nil || int(idx) >= len(n.children) {
		return nil
	}
	return n.children[idx]
}

// editableBranch is `editableVNode` on an inner level, with at least the given number of slots.
func editableBranch(n *vnode, owner *ownerID, slots int32) *vnode {
	if n == nil {
		return newBranch(owner, make([]*vnode, slots))
	}
	length := len(n.children)
	if int(slots) > length {
		length = int(slots)
	}
	if owner == nil || owner != n.owner {
		children := make([]*vnode, length)
		copy(children, n.children)
		return newBranch(owner, children)
	}
	for len(n.children) < length {
		n.children = append(n.children, nil)
	}
	return n
}

// editableLeaf is `editableVNode` on level 0, with at least the given number of slots.
func editableLeaf(n *vnode, owner *ownerID, slots int32) *vnode {
	if n == nil {
		n = newLeaf(owner, nil)
	} else if owner == nil || owner != n.owner {
		n = newLeaf(owner, n.values)
	}
	if int(slots) > len(n.values) {
		n.values = n.values[:slots]
	}
	return n
}

func (n *vnode) removeBefore(owner *ownerID, level, index int32) *vnode {
	if index&(1<<uint32(level+shiftStep)-1) == 0 || n.isEmpty() {
		return n
	}
	originIndex := slotAt(index, level)
	if n.leaf {
		if int(originIndex) >= len(n.values) {
			return newLeaf(owner, nil)
		}
		if originIndex == 0 {
			return n
		}
		editable := editableLeaf(n, owner, 0)
		for i := int32(0); i < originIndex; i++ {
			editable.values[i] = 0
		}
		return editable
	}
	if int(originIndex) >= len(n.children) {
		return newBranch(owner, nil)
	}
	removingFirst := originIndex == 0
	oldChild := n.children[originIndex]
	var newChild *vnode
	if oldChild != nil {
		newChild = oldChild.removeBefore(owner, level-shiftStep, index)
	}
	if removingFirst && (newChild == nil || newChild == oldChild) {
		return n
	}
	editable := editableBranch(n, owner, 0)
	for i := int32(0); i < originIndex; i++ {
		editable.children[i] = nil
	}
	if newChild != nil {
		editable.children[originIndex] = newChild
	}
	return editable
}

func (n *vnode) removeAfter(owner *ownerID, level, index int32) *vnode {
	if index == 1<<uint32(level+shiftStep) || n.isEmpty() {
		return n
	}
	sizeIndex := slotAt(index-1, level)
	if n.leaf {
		if int(sizeIndex) >= len(n.values) {
			return n
		}
		editable := editableLeaf(n, owner, 0)
		editable.values = editable.values[:sizeIndex+1]
		return editable
	}
	if int(sizeIndex) >= len(n.children) {
		return n
	}
	oldChild := n.children[sizeIndex]
	var newChild *vnode
	if oldChild != nil {
		newChild = oldChild.removeAfter(owner, level-shiftStep, index)
	}
	if newChild == oldChild && int(sizeIndex) == len(n.children)-1 {
		return n
	}
	editable := editableBranch(n, owner, 0)
	for i := int(sizeIndex) + 1; i < len(editable.children); i++ {
		editable.children[i] = nil
	}
	editable.children = editable.children[:sizeIndex+1]
	if newChild != nil {
		editable.children[sizeIndex] = newChild
	}
	return editable
}

// updateVNode returns the node itself when it held the value already.
func updateVNode(n *vnode, owner *ownerID, level, index, value int32, didAlter *ref) *vnode {
	idx := slotAt(index, level)
	if level > 0 {
		lower := n.childAt(idx)
		newLower := updateVNode(lower, owner, level-shiftStep, index, value, didAlter)
		if newLower == lower {
			return n
		}
		newNode := editableBranch(n, owner, idx+1)
		newNode.children[idx] = newLower
		return newNode
	}
	if n != nil && int(idx) < len(n.values) && n.values[idx] == value {
		return n
	}
	didAlter.set()
	newNode := editableLeaf(n, owner, idx+1)
	newNode.values[idx] = value
	return newNode
}

func tailOffset(size int32) int32 {
	if size < trieSize {
		return 0
	}
	return int32(uint32(size-1) >> shiftStep << shiftStep)
}

func resolveIndex(index, size int32) int32 {
	if index < 0 {
		return max(0, size+index)
	}
	return min(size, index)
}

// List is an immutable list, or a draft of one while it has an owner.
type List struct {
	size     int32
	origin   int32
	capacity int32
	level    int32
	root     *vnode
	tail     *vnode
	owner    *ownerID
	altered  bool
}

func makeList(origin, capacity, level int32, root, tail *vnode, owner *ownerID) *List {
	return &List{capacity - origin, origin, capacity, level, root, tail, owner, false}
}

func emptyList() *List { return makeList(0, 0, shiftStep, nil, nil, nil) }

// listNodeFor returns the leaf that holds the raw index, or nil for a region without one.
func (l *List) listNodeFor(rawIndex int32) *vnode {
	if rawIndex >= tailOffset(l.capacity) {
		return l.tail
	}
	if rawIndex >= 1<<uint32(l.level+shiftStep) {
		return nil
	}
	n := l.root
	for level := l.level; n != nil && level > 0; level -= shiftStep {
		n = n.childAt(slotAt(rawIndex, level))
	}
	return n
}

// wrapIndex counts a negative index from the end.
func (l *List) wrapIndex(index int32) int32 {
	if index < 0 {
		return l.size + index
	}
	return index
}

func (l *List) get(index, notSet int32) int32 {
	index = l.wrapIndex(index)
	if index < 0 || index >= l.size {
		return notSet
	}
	index += l.origin
	n := l.listNodeFor(index)
	if n == nil {
		return notSet
	}
	return n.values[index&mask]
}

func (l *List) set(index, value int32) *List {
	index = l.wrapIndex(index)
	if index >= l.size || index < 0 {
		draft := l.beginMutations()
		if index < 0 {
			draft.setBounds(index, 0, false).set(0, value)
		} else {
			draft.setBounds(0, index+1, true).set(index, value)
		}
		return l.endMutations(draft)
	}
	index += l.origin
	newTail := l.tail
	newRoot := l.root
	didAlter := &ref{}
	if index >= tailOffset(l.capacity) {
		newTail = updateVNode(newTail, l.owner, 0, index, value, didAlter)
	} else {
		newRoot = updateVNode(newRoot, l.owner, l.level, index, value, didAlter)
	}
	if !didAlter.value {
		return l
	}
	if l.owner != nil {
		l.root = newRoot
		l.tail = newTail
		l.altered = true
		return l
	}
	return makeList(l.origin, l.capacity, l.level, newRoot, newTail, nil)
}

func (l *List) push(value int32) *List {
	oldSize := l.size
	draft := l.beginMutations()
	draft.setBounds(0, oldSize+1, true)
	draft.set(oldSize, value)
	return l.endMutations(draft)
}

func (l *List) pop() *List { return l.setBounds(0, -1, true) }

func (l *List) unshift(value int32) *List {
	draft := l.beginMutations()
	draft.setBounds(-1, 0, false)
	draft.set(0, value)
	return l.endMutations(draft)
}

func (l *List) shift() *List { return l.setBounds(1, 0, false) }

func (l *List) slice(begin, end int32) *List {
	if (begin == 0 || begin <= -l.size) && end >= l.size {
		return l
	}
	return l.setBounds(resolveIndex(begin, l.size), resolveIndex(end, l.size), true)
}

func (l *List) clear() *List {
	if l.size == 0 {
		return l
	}
	if l.owner == nil {
		return emptyList()
	}
	l.size, l.origin, l.capacity = 0, 0, 0
	l.level = shiftStep
	l.root, l.tail = nil, nil
	l.altered = true
	return l
}

// setBounds is `setListBounds`: it moves the start by begin and, with hasEnd, sets the end, which is
// relative to the old end when it is negative.
func (l *List) setBounds(begin, end int32, hasEnd bool) *List {
	owner := l.owner
	if owner == nil {
		owner = &ownerID{}
	}
	oldOrigin := l.origin
	oldCapacity := l.capacity
	newOrigin := oldOrigin + begin
	newCapacity := oldCapacity
	if hasEnd {
		if end < 0 {
			newCapacity = oldCapacity + end
		} else {
			newCapacity = oldOrigin + end
		}
	}
	// `validateListBoundsRequest`: keep the bounds in the trie's 32-bit range.
	if newCapacity > maxListSize || newOrigin < -maxListSize || newCapacity-newOrigin > maxListSize {
		panic("Invalid List size: a List cannot hold more than 1073741824 (2 ** 30) values.")
	}
	if newOrigin == oldOrigin && newCapacity == oldCapacity {
		return l
	}
	// If it's going to end after it starts, it's empty.
	if newOrigin >= newCapacity {
		return l.clear()
	}

	newLevel := l.level
	newRoot := l.root

	// A new origin below zero needs a higher root, which shifts every raw index.
	offsetShift := int32(0)
	for newOrigin+offsetShift < 0 {
		var children []*vnode
		if newRoot != nil && !newRoot.isEmpty() {
			children = []*vnode{nil, newRoot}
		}
		newRoot = newBranch(owner, children)
		newLevel += shiftStep
		offsetShift += 1 << uint32(newLevel)
	}
	if offsetShift != 0 {
		newOrigin += offsetShift
		oldOrigin += offsetShift
		newCapacity += offsetShift
		oldCapacity += offsetShift
	}

	oldTailOffset := tailOffset(oldCapacity)
	newTailOffset := tailOffset(newCapacity)

	// A new size might need a higher root. From 2 ** 31 on, a level holds every size.
	for newLevel+shiftStep < 31 && newTailOffset >= 1<<uint32(newLevel+shiftStep) {
		var children []*vnode
		if newRoot != nil && !newRoot.isEmpty() {
			children = []*vnode{newRoot}
		}
		newRoot = newBranch(owner, children)
		newLevel += shiftStep
	}

	// Locate or create the new tail.
	oldTail := l.tail
	newTail := oldTail
	if newTailOffset < oldTailOffset {
		newTail = l.listNodeFor(newCapacity - 1)
	} else if newTailOffset > oldTailOffset {
		newTail = newLeaf(owner, nil)
	}

	// Merge the old tail into the trie.
	if oldTail != nil && newTailOffset > oldTailOffset && newOrigin < oldCapacity && !oldTail.isEmpty() {
		idx := slotAt(oldTailOffset, newLevel)
		newRoot = editableBranch(newRoot, owner, idx+1)
		n := newRoot
		for level := newLevel; level > shiftStep; level -= shiftStep {
			below := slotAt(oldTailOffset, level-shiftStep)
			child := editableBranch(n.children[idx], owner, below+1)
			n.children[idx] = child
			n, idx = child, below
		}
		n.children[idx] = oldTail
	}

	// If the size has been reduced, the tail may need a trim.
	if newCapacity < oldCapacity && newTail != nil {
		newTail = newTail.removeAfter(owner, 0, newCapacity)
	}

	if newOrigin >= newTailOffset {
		// The new origin is within the tail: no root is needed.
		newOrigin -= newTailOffset
		newCapacity -= newTailOffset
		newLevel = shiftStep
		newRoot = nil
		if newTail != nil {
			newTail = newTail.removeBefore(owner, 0, newOrigin)
		}
	} else if newOrigin > oldOrigin || newTailOffset < oldTailOffset {
		// The root has been trimmed: find the top node of what is left.
		offsetShift = 0
		for newRoot != nil {
			beginIndex := slotAt(newOrigin, newLevel)
			if beginIndex != int32(uint32(newTailOffset)>>uint32(newLevel)) {
				break
			}
			offsetShift += beginIndex << uint32(newLevel)
			newLevel -= shiftStep
			newRoot = newRoot.childAt(beginIndex)
		}
		// Trim the new sides of the new root.
		if newRoot != nil && newOrigin > oldOrigin {
			newRoot = newRoot.removeBefore(owner, newLevel, newOrigin-offsetShift)
		}
		if newRoot != nil && newTailOffset < oldTailOffset {
			newRoot = newRoot.removeAfter(owner, newLevel, newTailOffset-offsetShift)
		}
		newOrigin -= offsetShift
		newCapacity -= offsetShift
	}

	if l.owner != nil {
		l.size = newCapacity - newOrigin
		l.origin = newOrigin
		l.capacity = newCapacity
		l.level = newLevel
		l.root = newRoot
		l.tail = newTail
		l.altered = true
		return l
	}
	return makeList(newOrigin, newCapacity, newLevel, newRoot, newTail, nil)
}

func (l *List) ensureOwner(owner *ownerID) *List {
	if owner == l.owner {
		return l
	}
	if owner != nil {
		return makeList(l.origin, l.capacity, l.level, l.root, l.tail, owner)
	}
	if l.size == 0 {
		return emptyList()
	}
	l.owner = nil
	l.altered = false
	return l
}

// beginMutations and endMutations are the two halves of `withMutations`: the caller changes the
// draft in between, without a callback.
func (l *List) beginMutations() *List {
	if l.owner != nil {
		return l
	}
	return l.ensureOwner(&ownerID{})
}

func (l *List) endMutations(draft *List) *List {
	if draft.altered {
		return draft.ensureOwner(l.owner)
	}
	return l
}

// listIterator is the state of `iterateList` at one node: the closures of the original as a record.
type listIterator struct {
	list     *List
	node     *vnode
	level    int32
	offset   int32
	from, to int32
	values   *listIterator
}

func (l *List) iterator() *listIterator { return l.iterateNode(l.root, l.level, 0) }

func (l *List) iterateNode(n *vnode, level, offset int32) *listIterator {
	from := int32(0)
	if offset <= l.origin {
		from = (l.origin - offset) >> uint32(level)
	}
	if level == 0 {
		if offset == tailOffset(l.capacity) {
			n = l.tail
		}
		return &listIterator{l, n, level, offset, from, min(l.capacity-offset, trieSize), nil}
	}
	to := min((l.capacity-offset)>>uint32(level)+1, trieSize)
	return &listIterator{l, n, level, offset, from, to, nil}
}

// next moves to the next value and reports whether there is one. value reads it.
func (it *listIterator) next() bool {
	if it.level == 0 {
		it.from++
		return it.from <= it.to
	}
	for {
		if it.values != nil && it.values.next() {
			return true
		}
		if it.from == it.to {
			return false
		}
		idx := it.from
		it.from++
		it.values = it.list.iterateNode(it.node.childAt(idx), it.level-shiftStep, it.offset+idx<<uint32(it.level))
	}
}

func (it *listIterator) value() int32 {
	for it.level > 0 {
		it = it.values
	}
	return it.node.values[it.from-1]
}
