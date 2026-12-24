package main

// Map.js of Immutable.js 5.2.1 for int32 values: a persistent hash trie, 32 ways per level. An
// update copies the path to the changed leaf, except for nodes that the map's own mutation session
// created: those carry its owner and change in place.
//
// The node classes are one struct with a kind, and callbacks are type parameters, because GopherJS
// treats every call through an interface or a func value as one that may block, and compiles all
// its callers to slow resumable functions.

const (
	maxArrayMapSize           = 8
	maxBitmapIndexedSize      = 16
	minHashArrayMapSize       = 8
	minHashCollisionIndexSize = 16
)

type entry[K hashKey] struct {
	key   K
	value int32
}

type nodeKind int32

const (
	arrayMap      nodeKind = iota // entries
	bitmapIndexed                 // bitmap, nodes
	hashArrayMap                  // count, nodes with nil slots
	hashCollision                 // keyHash, entries, index
	valueNode                     // keyHash, entry
)

type node[K hashKey] struct {
	kind    nodeKind
	owner   *ownerID
	keyHash int32
	bitmap  int32
	count   int32
	entry   *entry[K]
	entries []*entry[K]
	nodes   []*node[K]
	// index holds entry positions by secondary hash, built on demand for a large collision node.
	index map[int32][]int32
}

func newArrayMap[K hashKey](owner *ownerID, entries []*entry[K]) *node[K] {
	return &node[K]{kind: arrayMap, owner: owner, entries: entries}
}

func newBitmapIndexed[K hashKey](owner *ownerID, bitmap int32, nodes []*node[K]) *node[K] {
	return &node[K]{kind: bitmapIndexed, owner: owner, bitmap: bitmap, nodes: nodes}
}

func newHashArrayMap[K hashKey](owner *ownerID, count int32, nodes []*node[K]) *node[K] {
	return &node[K]{kind: hashArrayMap, owner: owner, count: count, nodes: nodes}
}

func newHashCollision[K hashKey](owner *ownerID, keyHash int32, entries []*entry[K]) *node[K] {
	return &node[K]{kind: hashCollision, owner: owner, keyHash: keyHash, entries: entries}
}

func newValue[K hashKey](owner *ownerID, keyHash int32, e *entry[K]) *node[K] {
	return &node[K]{kind: valueNode, owner: owner, keyHash: keyHash, entry: e}
}

func (n *node[K]) isLeaf() bool { return n.kind == valueNode || n.kind == hashCollision }

func (n *node[K]) isEditableBy(owner *ownerID) bool { return owner != nil && owner == n.owner }

// scan returns the position of the key, or the number of entries.
func scan[K hashKey](entries []*entry[K], key K) int32 {
	for i, e := range entries {
		if e.key == key {
			return int32(i)
		}
	}
	return int32(len(entries))
}

func (n *node[K]) addPosition(key K, position int32) {
	secondary := key.hashCollision()
	n.index[secondary] = append(n.index[secondary], position)
}

// positionOf returns the position of the key in a collision node, or the number of entries. Reads
// and in-place updates build the index of a large node; a persistent update copies the entries
// anyway and does not.
func (n *node[K]) positionOf(key K, buildIndex bool) int32 {
	if n.index == nil && buildIndex && len(n.entries) >= minHashCollisionIndexSize {
		n.index = make(map[int32][]int32)
		for i, e := range n.entries {
			n.addPosition(e.key, int32(i))
		}
	}
	if n.index == nil {
		return scan(n.entries, key)
	}
	for _, position := range n.index[key.hashCollision()] {
		if n.entries[position].key == key {
			return position
		}
	}
	return int32(len(n.entries))
}

// find returns the entry of the key, or nil. The hash is computed when a node first needs it.
func (n *node[K]) find(shift, keyHash int32, hashed bool, key K) *entry[K] {
	switch n.kind {
	case arrayMap:
		if idx := scan(n.entries, key); int(idx) < len(n.entries) {
			return n.entries[idx]
		}
		return nil
	case bitmapIndexed:
		if !hashed {
			keyHash = key.hash()
		}
		bit := int32(1) << uint32(slotAt(keyHash, shift))
		if n.bitmap&bit == 0 {
			return nil
		}
		return n.nodes[popCount(n.bitmap&(bit-1))].find(shift+shiftStep, keyHash, true, key)
	case hashArrayMap:
		if !hashed {
			keyHash = key.hash()
		}
		child := n.nodes[slotAt(keyHash, shift)]
		if child == nil {
			return nil
		}
		return child.find(shift+shiftStep, keyHash, true, key)
	case hashCollision:
		if idx := n.positionOf(key, true); int(idx) < len(n.entries) {
			return n.entries[idx]
		}
		return nil
	default:
		if n.entry.key == key {
			return n.entry
		}
		return nil
	}
}

// change is what an update does to its key: it sets the value or removes the key.
type change[K hashKey] struct {
	key     K
	value   int32
	removed bool
}

func (c *change[K]) entry() *entry[K] { return &entry[K]{c.key, c.value} }

// isNoOp reports whether the current entry of the key, or nil, already is the result.
func (c *change[K]) isNoOp(current *entry[K]) bool {
	if current == nil {
		return c.removed
	}
	return !c.removed && current.value == c.value
}

// update returns the same node when nothing changed, and nil when nothing is left.
func (n *node[K]) update(owner *ownerID, shift, keyHash int32, hashed bool, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	switch n.kind {
	case arrayMap:
		return n.updateArrayMap(owner, c, didChangeSize, didAlter)
	case valueNode:
		return n.updateValue(owner, shift, c, didChangeSize, didAlter)
	}
	if !hashed {
		keyHash = c.key.hash()
	}
	switch n.kind {
	case bitmapIndexed:
		return n.updateBitmapIndexed(owner, shift, keyHash, c, didChangeSize, didAlter)
	case hashArrayMap:
		return n.updateHashArrayMap(owner, shift, keyHash, c, didChangeSize, didAlter)
	default:
		return n.updateHashCollision(owner, shift, keyHash, c, didChangeSize, didAlter)
	}
}

func (n *node[K]) updateArrayMap(owner *ownerID, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	entries := n.entries
	idx := scan(entries, c.key)
	exists := int(idx) < len(entries)
	var current *entry[K]
	if exists {
		current = entries[idx]
	}
	if c.isNoOp(current) {
		return n
	}
	didAlter.set()
	if c.removed || !exists {
		didChangeSize.set()
	}
	if c.removed && len(entries) == 1 {
		return nil
	}
	if !exists && len(entries) >= maxArrayMapSize {
		return createNodes(owner, entries, c)
	}
	if n.isEditableBy(owner) {
		n.entries = changeEntries(entries, idx, c)
		return n
	}
	return newArrayMap(owner, changeEntries(cloneEntries(entries), idx, c))
}

// changeEntries applies the change at the position. A removal moves the last entry into the gap.
func changeEntries[K hashKey](entries []*entry[K], idx int32, c *change[K]) []*entry[K] {
	last := len(entries) - 1
	switch {
	case c.removed:
		entries[idx] = entries[last]
		entries[last] = nil
		return entries[:last]
	case int(idx) <= last:
		entries[idx] = c.entry()
		return entries
	default:
		return append(entries, c.entry())
	}
}

// cloneEntries leaves room for one more entry.
func cloneEntries[K hashKey](entries []*entry[K]) []*entry[K] {
	clone := make([]*entry[K], len(entries), len(entries)+1)
	copy(clone, entries)
	return clone
}

func (n *node[K]) updateBitmapIndexed(owner *ownerID, shift, keyHash int32, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	frag := slotAt(keyHash, shift)
	bit := int32(1) << uint32(frag)
	bitmap := n.bitmap
	exists := bitmap&bit != 0
	if !exists && c.removed {
		return n
	}
	idx := popCount(bitmap & (bit - 1))
	nodes := n.nodes
	var child *node[K]
	if exists {
		child = nodes[idx]
	}
	newChild := updateNode(child, owner, shift+shiftStep, keyHash, c, didChangeSize, didAlter)
	if newChild == child {
		return n
	}
	if !exists && len(nodes) >= maxBitmapIndexedSize {
		return expandNodes(owner, nodes, bitmap, frag, newChild)
	}
	if exists && newChild == nil && len(nodes) == 2 && nodes[idx^1].isLeaf() {
		return nodes[idx^1]
	}
	if exists && newChild != nil && len(nodes) == 1 && newChild.isLeaf() {
		return newChild
	}
	isEditable := n.isEditableBy(owner)
	var newBitmap int32
	var newNodes []*node[K]
	switch {
	case !exists:
		newBitmap = bitmap | bit
		newNodes = spliceIn(nodes, idx, newChild, isEditable)
	case newChild == nil:
		newBitmap = bitmap ^ bit
		newNodes = spliceOut(nodes, idx, isEditable)
	default:
		newBitmap = bitmap
		newNodes = setAt(nodes, idx, newChild, isEditable)
	}
	if isEditable {
		n.bitmap = newBitmap
		n.nodes = newNodes
		return n
	}
	return newBitmapIndexed(owner, newBitmap, newNodes)
}

func (n *node[K]) updateHashArrayMap(owner *ownerID, shift, keyHash int32, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	idx := slotAt(keyHash, shift)
	nodes := n.nodes
	child := nodes[idx]
	if c.removed && child == nil {
		return n
	}
	newChild := updateNode(child, owner, shift+shiftStep, keyHash, c, didChangeSize, didAlter)
	if newChild == child {
		return n
	}
	newCount := n.count
	if child == nil {
		newCount++
	} else if newChild == nil {
		newCount--
		if newCount < minHashArrayMapSize {
			return packNodes(owner, nodes, newCount, idx)
		}
	}
	isEditable := n.isEditableBy(owner)
	newNodes := setAt(nodes, idx, newChild, isEditable)
	if isEditable {
		n.count = newCount
		return n
	}
	return newHashArrayMap(owner, newCount, newNodes)
}

func (n *node[K]) updateHashCollision(owner *ownerID, shift, keyHash int32, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	if keyHash != n.keyHash {
		if c.removed {
			return n
		}
		didAlter.set()
		didChangeSize.set()
		return mergeIntoNode(n, owner, shift, keyHash, c.entry())
	}
	entries := n.entries
	isEditable := n.isEditableBy(owner)
	idx := n.positionOf(c.key, isEditable)
	exists := int(idx) < len(entries)
	var current *entry[K]
	if exists {
		current = entries[idx]
	}
	if c.isNoOp(current) {
		return n
	}
	didAlter.set()
	if c.removed || !exists {
		didChangeSize.set()
	}
	if c.removed && len(entries) == 2 {
		return newValue(owner, keyHash, entries[idx^1])
	}
	if !isEditable {
		return newHashCollision(owner, keyHash, changeEntries(cloneEntries(entries), idx, c))
	}
	n.entries = changeEntries(entries, idx, c)
	if c.removed {
		// The removal moved an entry: drop the stale index.
		n.index = nil
	} else if !exists && n.index != nil {
		n.addPosition(c.key, idx)
	}
	return n
}

func (n *node[K]) updateValue(owner *ownerID, shift int32, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	keyMatch := c.key == n.entry.key
	var current *entry[K]
	if keyMatch {
		current = n.entry
	}
	if c.isNoOp(current) {
		return n
	}
	didAlter.set()
	if c.removed {
		didChangeSize.set()
		return nil
	}
	if keyMatch {
		if n.isEditableBy(owner) {
			n.entry.value = c.value
			return n
		}
		return newValue(owner, n.keyHash, c.entry())
	}
	didChangeSize.set()
	return mergeIntoNode(n, owner, shift, c.key.hash(), c.entry())
}

func updateNode[K hashKey](n *node[K], owner *ownerID, shift, keyHash int32, c *change[K], didChangeSize, didAlter *ref) *node[K] {
	if n != nil {
		return n.update(owner, shift, keyHash, true, c, didChangeSize, didAlter)
	}
	if c.removed {
		return nil
	}
	didAlter.set()
	didChangeSize.set()
	return newValue(owner, keyHash, c.entry())
}

func mergeIntoNode[K hashKey](n *node[K], owner *ownerID, shift, keyHash int32, e *entry[K]) *node[K] {
	if n.keyHash == keyHash {
		// Only a value node can meet its own hash here.
		return newHashCollision(owner, keyHash, []*entry[K]{n.entry, e})
	}
	idx1 := slotAt(n.keyHash, shift)
	idx2 := slotAt(keyHash, shift)
	var nodes []*node[K]
	if idx1 == idx2 {
		nodes = []*node[K]{mergeIntoNode(n, owner, shift+shiftStep, keyHash, e)}
	} else if added := newValue(owner, keyHash, e); idx1 < idx2 {
		nodes = []*node[K]{n, added}
	} else {
		nodes = []*node[K]{added, n}
	}
	return newBitmapIndexed(owner, 1<<uint32(idx1)|1<<uint32(idx2), nodes)
}

// createNodes replaces a full array map by a trie, built in place under one owner.
func createNodes[K hashKey](owner *ownerID, entries []*entry[K], c *change[K]) *node[K] {
	if owner == nil {
		owner = &ownerID{}
	}
	n := newValue(owner, c.key.hash(), c.entry())
	for _, e := range entries {
		n = n.update(owner, 0, 0, false, &change[K]{key: e.key, value: e.value}, nil, nil)
	}
	return n
}

func packNodes[K hashKey](owner *ownerID, nodes []*node[K], count, excluding int32) *node[K] {
	bitmap := int32(0)
	packed := make([]*node[K], 0, count)
	for i, n := range nodes {
		if n != nil && int32(i) != excluding {
			bitmap |= 1 << uint32(i)
			packed = append(packed, n)
		}
	}
	return newBitmapIndexed(owner, bitmap, packed)
}

func expandNodes[K hashKey](owner *ownerID, nodes []*node[K], bitmap, including int32, added *node[K]) *node[K] {
	count := int32(0)
	expanded := make([]*node[K], trieSize)
	bits := uint32(bitmap)
	for i := 0; bits != 0; i++ {
		if bits&1 != 0 {
			expanded[i] = nodes[count]
			count++
		}
		bits >>= 1
	}
	expanded[including] = added
	return newHashArrayMap(owner, count+1, expanded)
}

func popCount(x int32) int32 {
	x -= x >> 1 & 0x55555555
	x = x&0x33333333 + x>>2&0x33333333
	x = (x + x>>4) & 0x0f0f0f0f
	x += x >> 8
	x += x >> 16
	return x & 0x7f
}

func setAt[K hashKey](nodes []*node[K], idx int32, n *node[K], canEdit bool) []*node[K] {
	if !canEdit {
		clone := make([]*node[K], len(nodes))
		copy(clone, nodes)
		nodes = clone
	}
	nodes[idx] = n
	return nodes
}

func spliceIn[K hashKey](nodes []*node[K], idx int32, n *node[K], canEdit bool) []*node[K] {
	if canEdit && int(idx) == len(nodes) {
		return append(nodes, n)
	}
	longer := make([]*node[K], len(nodes)+1)
	copy(longer, nodes[:idx])
	longer[idx] = n
	copy(longer[idx+1:], nodes[idx:])
	return longer
}

func spliceOut[K hashKey](nodes []*node[K], idx int32, canEdit bool) []*node[K] {
	last := len(nodes) - 1
	if canEdit && int(idx) == last {
		nodes[last] = nil
		return nodes[:last]
	}
	shorter := make([]*node[K], last)
	copy(shorter, nodes[:idx])
	copy(shorter[idx:], nodes[idx+1:])
	return shorter
}

// visitor is a callback for every entry, a type parameter so that the call is direct.
type visitor[K hashKey] interface{ visit(key K, value int32) }

func iterate[K hashKey, V visitor[K]](n *node[K], v V) {
	switch n.kind {
	case arrayMap, hashCollision:
		for _, e := range n.entries {
			v.visit(e.key, e.value)
		}
	case bitmapIndexed, hashArrayMap:
		for _, child := range n.nodes {
			if child != nil {
				iterate(child, v)
			}
		}
	default:
		v.visit(n.entry.key, n.entry.value)
	}
}

// Map is an immutable map, or a draft of one while it has an owner.
type Map[K hashKey] struct {
	size    int32
	root    *node[K]
	owner   *ownerID
	altered bool
}

func (m *Map[K]) lookUp(key K) *entry[K] {
	if m.root == nil {
		return nil
	}
	return m.root.find(0, 0, false, key)
}

func (m *Map[K]) get(key K, notSet int32) int32 {
	if e := m.lookUp(key); e != nil {
		return e.value
	}
	return notSet
}

func (m *Map[K]) has(key K) bool { return m.lookUp(key) != nil }

func (m *Map[K]) set(key K, value int32) *Map[K] {
	return m.apply(&change[K]{key: key, value: value})
}

func (m *Map[K]) remove(key K) *Map[K] { return m.apply(&change[K]{key: key, removed: true}) }

// updater computes a new value, a type parameter so that the call is direct.
type updater interface{ update(value int32) int32 }

func updateKey[K hashKey, U updater](m *Map[K], key K, notSet int32, u U) *Map[K] {
	value := m.get(key, notSet)
	updated := u.update(value)
	if updated == value {
		return m
	}
	return m.set(key, updated)
}

// apply is `updateMap`.
func (m *Map[K]) apply(c *change[K]) *Map[K] {
	if m.root == nil {
		if c.removed {
			return m
		}
		return m.commit(1, newArrayMap(m.owner, []*entry[K]{c.entry()}))
	}
	didChangeSize := &ref{}
	didAlter := &ref{}
	newRoot := m.root.update(m.owner, 0, 0, false, c, didChangeSize, didAlter)
	if !didAlter.value {
		return m
	}
	newSize := m.size
	if didChangeSize.value {
		if c.removed {
			newSize--
		} else {
			newSize++
		}
	}
	return m.commit(newSize, newRoot)
}

func (m *Map[K]) commit(newSize int32, newRoot *node[K]) *Map[K] {
	if m.owner == nil {
		return &Map[K]{size: newSize, root: newRoot}
	}
	m.size = newSize
	m.root = newRoot
	m.altered = true
	return m
}

func (m *Map[K]) ensureOwner(owner *ownerID) *Map[K] {
	if owner == m.owner {
		return m
	}
	if owner != nil {
		return &Map[K]{size: m.size, root: m.root, owner: owner}
	}
	if m.size == 0 {
		return &Map[K]{}
	}
	m.owner = nil
	m.altered = false
	return m
}

// beginMutations and endMutations are the two halves of `withMutations`: the caller changes the
// draft in between, without a callback.
func (m *Map[K]) beginMutations() *Map[K] {
	if m.owner != nil {
		return m
	}
	return m.ensureOwner(&ownerID{})
}

func (m *Map[K]) endMutations(draft *Map[K]) *Map[K] {
	if draft.altered {
		return draft.ensureOwner(m.owner)
	}
	return m
}

func forEach[K hashKey, V visitor[K]](m *Map[K], v V) {
	if m.root != nil {
		iterate(m.root, v)
	}
}
