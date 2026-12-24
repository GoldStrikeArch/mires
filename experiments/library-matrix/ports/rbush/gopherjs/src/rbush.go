// rbush 4.0.1.
//
// Item and Node hold their box as four plain fields: an embedded Box would be a second object per
// record in GopherJS. The box functions therefore take the other box as four numbers.

package main

import "math"

// Box is a search window or a bounding box under construction.
type Box struct {
	minX, minY, maxX, maxY float64
}

// Item is one entry of the tree.
type Item struct {
	minX, minY, maxX, maxY float64
	id                     int
}

// Node holds items if it is a leaf and nodes otherwise; the other slice stays nil.
type Node struct {
	minX, minY, maxX, maxY float64
	height                 int
	leaf                   bool
	items                  []*Item
	nodes                  []*Node
}

var (
	inf    = math.Inf(1)
	negInf = math.Inf(-1)
)

func newLeaf(items []*Item) *Node {
	return &Node{inf, inf, negInf, negInf, 1, true, items, nil}
}

func newBranch(nodes []*Node, height int) *Node {
	return &Node{inf, inf, negInf, negInf, height, false, nil, nodes}
}

// Coordinates are never NaN or -0, so these agree with Math.min and Math.max; Go's math.Min and
// math.Max test for both on every call.
func minFloat(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}

func maxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func (a *Box) extend(minX, minY, maxX, maxY float64) {
	a.minX = minFloat(a.minX, minX)
	a.minY = minFloat(a.minY, minY)
	a.maxX = maxFloat(a.maxX, maxX)
	a.maxY = maxFloat(a.maxY, maxY)
}

func (a *Node) extend(b *Box) {
	a.minX = minFloat(a.minX, b.minX)
	a.minY = minFloat(a.minY, b.minY)
	a.maxX = maxFloat(a.maxX, b.maxX)
	a.maxY = maxFloat(a.maxY, b.maxY)
}

func (a *Box) area() float64 { return (a.maxX - a.minX) * (a.maxY - a.minY) }

func (a *Node) area() float64 { return (a.maxX - a.minX) * (a.maxY - a.minY) }

func (a *Box) margin() float64 { return (a.maxX - a.minX) + (a.maxY - a.minY) }

func enlargedArea(a *Box, b *Node) float64 {
	return (maxFloat(b.maxX, a.maxX) - minFloat(b.minX, a.minX)) *
		(maxFloat(b.maxY, a.maxY) - minFloat(b.minY, a.minY))
}

func intersectionArea(a, b *Box) float64 {
	minX := maxFloat(a.minX, b.minX)
	minY := maxFloat(a.minY, b.minY)
	maxX := minFloat(a.maxX, b.maxX)
	maxY := minFloat(a.maxY, b.maxY)

	return maxFloat(0, maxX-minX) * maxFloat(0, maxY-minY)
}

func (a *Box) contains(b *Node) bool {
	return a.minX <= b.minX && a.minY <= b.minY && b.maxX <= a.maxX && b.maxY <= a.maxY
}

func (a *Node) containsItem(b *Item) bool {
	return a.minX <= b.minX && a.minY <= b.minY && b.maxX <= a.maxX && b.maxY <= a.maxY
}

func (a *Box) intersects(minX, minY, maxX, maxY float64) bool {
	return minX <= a.maxX && minY <= a.maxY && maxX >= a.minX && maxY >= a.minY
}

// count returns the number of children.
func (a *Node) count() int {
	if a.leaf {
		return len(a.items)
	}
	return len(a.nodes)
}

// extendByChild extends the box by child i of node.
func (a *Box) extendByChild(node *Node, i int) {
	if node.leaf {
		child := node.items[i]
		a.extend(child.minX, child.minY, child.maxX, child.maxY)
	} else {
		child := node.nodes[i]
		a.extend(child.minX, child.minY, child.maxX, child.maxY)
	}
}

// distBBox returns the min bounding rectangle of node children from k to p-1.
func distBBox(node *Node, k, p int) *Box {
	dest := &Box{inf, inf, negInf, negInf}
	for i := k; i < p; i++ {
		dest.extendByChild(node, i)
	}
	return dest
}

// calcBBox calculates the node's bbox from bboxes of its children.
func calcBBox(node *Node) {
	bbox := distBBox(node, 0, node.count())
	node.minX = bbox.minX
	node.minY = bbox.minY
	node.maxX = bbox.maxX
	node.maxY = bbox.maxY
}

// sortItems and sortNodes are stable insertion sorts: a node has few children, and sort.SliceStable
// calls its comparator through a func value.
func sortItems(items []*Item, by axis) {
	for i := 1; i < len(items); i++ {
		item := items[i]
		j := i
		for j > 0 && compareItems(items[j-1], item, by) > 0 {
			items[j] = items[j-1]
			j--
		}
		items[j] = item
	}
}

func compareNodes(a, b *Node, by axis) float64 {
	if by == byMinX {
		return a.minX - b.minX
	}
	return a.minY - b.minY
}

func sortNodes(nodes []*Node, by axis) {
	for i := 1; i < len(nodes); i++ {
		node := nodes[i]
		j := i
		for j > 0 && compareNodes(nodes[j-1], node, by) > 0 {
			nodes[j] = nodes[j-1]
			j--
		}
		nodes[j] = node
	}
}

func sortChildren(node *Node, by axis) {
	if node.leaf {
		sortItems(node.items, by)
	} else {
		sortNodes(node.nodes, by)
	}
}

// RBush is the tree.
type RBush struct {
	maxEntries, minEntries int
	data                   *Node
}

func newRBush(maxEntries int) *RBush {
	// max entries in a node is 9 by default; min node fill is 40% for best performance
	maxEntries = maxInt(4, maxEntries)
	minEntries := maxInt(2, int(math.Ceil(float64(maxEntries)*0.4)))
	return &RBush{maxEntries, minEntries, newLeaf(nil)}
}

func (t *RBush) all() []*Item { return collect(t.data, nil) }

func (t *RBush) search(bbox *Box) []*Item {
	node := t.data
	var result []*Item

	if !bbox.intersects(node.minX, node.minY, node.maxX, node.maxY) {
		return result
	}

	var nodesToSearch []*Node

	for {
		if node.leaf {
			for _, child := range node.items {
				if bbox.intersects(child.minX, child.minY, child.maxX, child.maxY) {
					result = append(result, child)
				}
			}
		} else {
			for _, child := range node.nodes {
				if bbox.intersects(child.minX, child.minY, child.maxX, child.maxY) {
					if bbox.contains(child) {
						result = collect(child, result)
					} else {
						nodesToSearch = append(nodesToSearch, child)
					}
				}
			}
		}
		if len(nodesToSearch) == 0 {
			return result
		}
		node = nodesToSearch[len(nodesToSearch)-1]
		nodesToSearch = nodesToSearch[:len(nodesToSearch)-1]
	}
}

func (t *RBush) collides(bbox *Box) bool {
	node := t.data

	if !bbox.intersects(node.minX, node.minY, node.maxX, node.maxY) {
		return false
	}

	var nodesToSearch []*Node
	for {
		if node.leaf {
			for _, child := range node.items {
				if bbox.intersects(child.minX, child.minY, child.maxX, child.maxY) {
					return true
				}
			}
		} else {
			for _, child := range node.nodes {
				if bbox.intersects(child.minX, child.minY, child.maxX, child.maxY) {
					if bbox.contains(child) {
						return true
					}
					nodesToSearch = append(nodesToSearch, child)
				}
			}
		}
		if len(nodesToSearch) == 0 {
			return false
		}
		node = nodesToSearch[len(nodesToSearch)-1]
		nodesToSearch = nodesToSearch[:len(nodesToSearch)-1]
	}
}

func (t *RBush) load(data []*Item) {
	if len(data) == 0 {
		return
	}

	if len(data) < t.minEntries {
		for _, item := range data {
			t.insert(item)
		}
		return
	}

	// recursively build the tree with the given data from scratch using OMT algorithm
	node := t.build(append([]*Item(nil), data...), 0, len(data)-1, 0)

	if t.data.count() == 0 {
		// save as is if tree is empty
		t.data = node
	} else if t.data.height == node.height {
		// split root if trees have the same height
		t.splitRoot(t.data, node)
	} else {
		if t.data.height < node.height {
			// swap trees if inserted one is bigger
			t.data, node = node, t.data
		}

		// insert the small tree into the large tree at appropriate level
		t.insertNode(node, t.data.height-node.height-1)
	}
}

func (t *RBush) clear() { t.data = newLeaf(nil) }

// remove removes an item, found by identity.
func (t *RBush) remove(item *Item) {
	node := t.data
	var path []*Node
	var indexes []int
	var parent *Node
	i := 0
	goingUp := false

	// depth-first iterative tree traversal
	for node != nil || len(path) > 0 {
		if node == nil { // go up
			node = path[len(path)-1]
			path = path[:len(path)-1]
			parent = nil
			if len(path) > 0 {
				parent = path[len(path)-1]
			}
			i = indexes[len(indexes)-1]
			indexes = indexes[:len(indexes)-1]
			goingUp = true
		}

		if node.leaf { // check current node
			for index, child := range node.items {
				if child == item {
					// item found, remove the item and condense tree upwards
					copy(node.items[index:], node.items[index+1:])
					node.items = node.items[:len(node.items)-1]
					t.condense(append(path, node))
					return
				}
			}
		}

		if !goingUp && !node.leaf && node.containsItem(item) { // go down
			path = append(path, node)
			indexes = append(indexes, i)
			i = 0
			parent = node
			node = node.nodes[0]
		} else if parent != nil { // go right
			i++
			node = nil
			if i < len(parent.nodes) {
				node = parent.nodes[i]
			}
			goingUp = false
		} else {
			node = nil // nothing found
		}
	}
}

// collect appends all items under node to result.
func collect(node *Node, result []*Item) []*Item {
	var nodesToSearch []*Node
	for {
		if node.leaf {
			result = append(result, node.items...)
		} else {
			nodesToSearch = append(nodesToSearch, node.nodes...)
		}

		if len(nodesToSearch) == 0 {
			return result
		}
		node = nodesToSearch[len(nodesToSearch)-1]
		nodesToSearch = nodesToSearch[:len(nodesToSearch)-1]
	}
}

func (t *RBush) build(items []*Item, left, right, height int) *Node {
	n := right - left + 1

	if n <= t.maxEntries {
		// reached leaf level; return leaf
		node := newLeaf(append([]*Item(nil), items[left:right+1]...))
		calcBBox(node)
		return node
	}

	count := float64(n)
	m := float64(t.maxEntries)
	if height == 0 {
		// target height of the bulk-loaded tree
		height = int(math.Ceil(math.Log(count) / math.Log(m)))

		// target number of root entries to maximize storage utilization
		m = math.Ceil(count / math.Pow(m, float64(height-1)))
	}

	node := newBranch(nil, height)

	// split the items into M mostly square tiles

	n2 := int(math.Ceil(count / m))
	n1 := n2 * int(math.Ceil(math.Sqrt(m)))

	multiSelect(items, left, right, n1, byMinX)

	for i := left; i <= right; i += n1 {
		right2 := minInt(i+n1-1, right)

		multiSelect(items, i, right2, n2, byMinY)

		for j := i; j <= right2; j += n2 {
			right3 := minInt(j+n2-1, right2)

			// pack each entry recursively
			node.nodes = append(node.nodes, t.build(items, j, right3, height-1))
		}
	}

	calcBBox(node)

	return node
}

// chooseSubtree descends to level (or a leaf) and returns the path to the node it chose, which is
// the last one of the path.
func (t *RBush) chooseSubtree(bbox *Box, level int) []*Node {
	node := t.data
	var path []*Node
	for {
		path = append(path, node)

		if node.leaf || len(path)-1 == level {
			return path
		}

		minArea := inf
		minEnlargement := inf
		targetNode := node.nodes[0]

		for _, child := range node.nodes {
			area := child.area()
			enlargement := enlargedArea(bbox, child) - area

			// choose entry with the least area enlargement
			if enlargement < minEnlargement {
				minEnlargement = enlargement
				if area < minArea {
					minArea = area
				}
				targetNode = child
			} else if enlargement == minEnlargement {
				// otherwise choose one with the smallest area
				if area < minArea {
					minArea = area
					targetNode = child
				}
			}
		}

		node = targetNode
	}
}

func (t *RBush) insert(item *Item) {
	level := t.data.height - 1
	bbox := &Box{item.minX, item.minY, item.maxX, item.maxY}

	// find the best node for accommodating the item, saving all nodes along the path too
	insertPath := t.chooseSubtree(bbox, level)
	node := insertPath[len(insertPath)-1]

	// put the item into the node
	node.items = append(node.items, item)
	node.extend(bbox)

	t.settle(bbox, insertPath, level)
}

func (t *RBush) insertNode(item *Node, level int) {
	bbox := &Box{item.minX, item.minY, item.maxX, item.maxY}
	insertPath := t.chooseSubtree(bbox, level)
	node := insertPath[len(insertPath)-1]
	node.nodes = append(node.nodes, item)
	node.extend(bbox)
	t.settle(bbox, insertPath, level)
}

func (t *RBush) settle(bbox *Box, insertPath []*Node, level int) {
	// split on node overflow; propagate upwards if necessary
	for level >= 0 && insertPath[level].count() > t.maxEntries {
		t.split(insertPath, level)
		level--
	}

	// adjust bboxes along the insertion path
	for i := level; i >= 0; i-- {
		insertPath[i].extend(bbox)
	}
}

// split splits an overflowed node into two.
func (t *RBush) split(insertPath []*Node, level int) {
	node := insertPath[level]
	count := node.count()
	m := t.minEntries

	chooseSplitAxis(node, m, count)

	splitIndex := chooseSplitIndex(node, m, count)

	var newNode *Node
	if node.leaf {
		newNode = newLeaf(append([]*Item(nil), node.items[splitIndex:]...))
		node.items = node.items[:splitIndex]
	} else {
		newNode = newBranch(append([]*Node(nil), node.nodes[splitIndex:]...), node.height)
		node.nodes = node.nodes[:splitIndex]
	}

	calcBBox(node)
	calcBBox(newNode)

	if level > 0 {
		parent := insertPath[level-1]
		parent.nodes = append(parent.nodes, newNode)
	} else {
		t.splitRoot(node, newNode)
	}
}

func (t *RBush) splitRoot(node, newNode *Node) {
	// split root node
	t.data = newBranch([]*Node{node, newNode}, node.height+1)
	calcBBox(t.data)
}

func chooseSplitIndex(node *Node, m, count int) int {
	index := 0
	minOverlap := inf
	minArea := inf

	for i := m; i <= count-m; i++ {
		bbox1 := distBBox(node, 0, i)
		bbox2 := distBBox(node, i, count)

		overlap := intersectionArea(bbox1, bbox2)
		area := bbox1.area() + bbox2.area()

		// choose distribution with minimum overlap
		if overlap < minOverlap {
			minOverlap = overlap
			index = i

			if area < minArea {
				minArea = area
			}
		} else if overlap == minOverlap {
			// otherwise choose distribution with minimum area
			if area < minArea {
				minArea = area
				index = i
			}
		}
	}

	if index != 0 {
		return index
	}
	return count - m
}

// chooseSplitAxis sorts node children by the best axis for split.
func chooseSplitAxis(node *Node, m, count int) {
	xMargin := allDistMargin(node, m, count, byMinX)
	yMargin := allDistMargin(node, m, count, byMinY)

	// if total distributions margin value is minimal for x, sort by minX,
	// otherwise it's already sorted by minY
	if xMargin < yMargin {
		sortChildren(node, byMinX)
	}
}

// allDistMargin returns the total margin of all possible split distributions where each node is at
// least m full.
func allDistMargin(node *Node, m, count int, by axis) float64 {
	sortChildren(node, by)

	leftBBox := distBBox(node, 0, m)
	rightBBox := distBBox(node, count-m, count)
	margin := leftBBox.margin() + rightBBox.margin()

	for i := m; i < count-m; i++ {
		leftBBox.extendByChild(node, i)
		margin += leftBBox.margin()
	}

	for i := count - m - 1; i >= m; i-- {
		rightBBox.extendByChild(node, i)
		margin += rightBBox.margin()
	}

	return margin
}

// condense goes through the path, removing empty nodes and updating bboxes.
func (t *RBush) condense(path []*Node) {
	for i := len(path) - 1; i >= 0; i-- {
		node := path[i]
		if node.count() == 0 {
			if i > 0 {
				parent := path[i-1]
				for index, sibling := range parent.nodes {
					if sibling == node {
						copy(parent.nodes[index:], parent.nodes[index+1:])
						parent.nodes = parent.nodes[:len(parent.nodes)-1]
						break
					}
				}
			} else {
				t.clear()
			}
		} else {
			calcBBox(node)
		}
	}
}
