// The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (addAll, add), cover.js
// and quad.js. visit.js and visitAfter.js are loops in the forces: GopherJS compiles every
// function that calls a func value as a resumable one, which a callback per tree node cannot
// afford.

package main

import "math"

// Node is a simulation node. The simulation sets index, vx and vy when it takes the node.
type Node struct {
	index        int
	x, y, vx, vy float64
}

// Quad is a node of the tree: internal if it has children, a leaf otherwise. The forces annotate
// both: many-body writes x, y and value, collide writes r.
type Quad struct {
	children *[4]*Quad
	data     *Node
	next     *Quad
	x, y     float64
	value, r float64
}

// Frame is quad.js: a tree node and its bounds, on the stack of a traversal.
type Frame struct {
	node           *Quad
	x0, y0, x1, y1 float64
}

// Stack is the array d3 pushes frames to and pops them from. It keeps its length apart from the
// slice, because append and reslicing allocate a slice header in GopherJS.
type Stack struct {
	frames []*Frame
	length int
}

func (s *Stack) push(q *Frame) {
	if s.length < len(s.frames) {
		s.frames[s.length] = q
	} else {
		s.frames = append(s.frames, q)
	}
	s.length++
}

// pop returns nil when the stack is empty.
func (s *Stack) pop() *Frame {
	if s.length == 0 {
		return nil
	}
	s.length--
	return s.frames[s.length]
}

// Quadtree is quadtree.js. Its accessors are x and y, or x + vx and y + vy when predicted is set.
type Quadtree struct {
	predicted      bool
	x0, y0, x1, y1 float64
	root           *Quad
}

func (t *Quadtree) getX(d *Node) float64 {
	if t.predicted {
		return d.x + d.vx
	}
	return d.x
}

func (t *Quadtree) getY(d *Node) float64 {
	if t.predicted {
		return d.y + d.vy
	}
	return d.y
}

// quadrant is bottom << 1 | right.
func quadrant(right, bottom bool) int {
	i := 0
	if right {
		i = 1
	}
	if bottom {
		i += 2
	}
	return i
}

func (t *Quadtree) cover(x, y float64) {
	if x != x || y != y {
		return
	}
	x0, y0, x1, y1 := t.x0, t.y0, t.x1, t.y1
	if x0 != x0 {
		// Integer extents, so that doubling them later is exact.
		x0 = math.Floor(x)
		x1 = x0 + 1
		y0 = math.Floor(y)
		y1 = y0 + 1
	} else {
		z := x1 - x0
		if z == 0 {
			z = 1
		}
		node := t.root
		for x0 > x || x >= x1 || y0 > y || y >= y1 {
			i := quadrant(x < x0, y < y0)
			children := &[4]*Quad{nil, nil, nil, nil}
			children[i] = node
			node = &Quad{children: children}
			z *= 2
			switch i {
			case 0:
				x1 = x0 + z
				y1 = y0 + z
			case 1:
				x0 = x1 - z
				y1 = y0 + z
			case 2:
				x1 = x0 + z
				y0 = y1 - z
			case 3:
				x0 = x1 - z
				y0 = y1 - z
			}
		}
		if t.root != nil && t.root.children != nil {
			t.root = node
		}
	}
	t.x0 = x0
	t.y0 = y0
	t.x1 = x1
	t.y1 = y1
}

// place is parent ? parent[i] = quad : tree._root = quad.
func (t *Quadtree) place(parent *[4]*Quad, i int, quad *Quad) {
	if parent != nil {
		parent[i] = quad
	} else {
		t.root = quad
	}
}

func (t *Quadtree) add(x, y float64, d *Node) {
	if x != x || y != y {
		return
	}
	x0, y0, x1, y1 := t.x0, t.y0, t.x1, t.y1
	leaf := &Quad{data: d}
	node := t.root
	var parent *[4]*Quad
	i := 0

	// Find the existing leaf for the new point, or add it.
	for node != nil && node.children != nil {
		xm := (x0 + x1) / 2
		right := x >= xm
		if right {
			x0 = xm
		} else {
			x1 = xm
		}
		ym := (y0 + y1) / 2
		bottom := y >= ym
		if bottom {
			y0 = ym
		} else {
			y1 = ym
		}
		parent = node.children
		i = quadrant(right, bottom)
		node = parent[i]
	}
	if node == nil {
		t.place(parent, i, leaf)
		return
	}

	// Is the new point exactly coincident with the existing point?
	xp, yp := t.getX(node.data), t.getY(node.data)
	if x == xp && y == yp {
		leaf.next = node
		t.place(parent, i, leaf)
		return
	}

	// Otherwise, split the leaf node until the old and new point are separated.
	for {
		children := &[4]*Quad{nil, nil, nil, nil}
		t.place(parent, i, &Quad{children: children})
		parent = children
		xm := (x0 + x1) / 2
		right := x >= xm
		if right {
			x0 = xm
		} else {
			x1 = xm
		}
		ym := (y0 + y1) / 2
		bottom := y >= ym
		if bottom {
			y0 = ym
		} else {
			y1 = ym
		}
		i = quadrant(right, bottom)
		j := quadrant(xp >= xm, yp >= ym)
		if i != j {
			children[j] = node
			children[i] = leaf
			return
		}
	}
}

func (t *Quadtree) addAll(data []*Node) {
	n := len(data)
	xz := make([]float64, n)
	yz := make([]float64, n)
	x0, y0, x1, y1 := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)

	// Compute the points and their extent.
	for i, d := range data {
		x, y := t.getX(d), t.getY(d)
		if x != x || y != y {
			xz[i] = math.NaN()
			continue
		}
		xz[i] = x
		yz[i] = y
		if x < x0 {
			x0 = x
		}
		if x > x1 {
			x1 = x
		}
		if y < y0 {
			y0 = y
		}
		if y > y1 {
			y1 = y
		}
	}

	// If there were no (valid) points, abort.
	if x0 > x1 || y0 > y1 {
		return
	}

	// Expand the tree to cover the new points, then add them.
	t.cover(x0, y0)
	t.cover(x1, y1)
	for i, d := range data {
		t.add(xz[i], yz[i], d)
	}
}

func quadtree(nodes []*Node, predicted bool) *Quadtree {
	nan := math.NaN()
	tree := &Quadtree{predicted: predicted, x0: nan, y0: nan, x1: nan, y1: nan}
	tree.addAll(nodes)
	return tree
}

// start returns a stack that holds the root, if there is one.
func (t *Quadtree) start() *Stack {
	quads := &Stack{}
	if t.root != nil {
		quads.push(&Frame{t.root, t.x0, t.y0, t.x1, t.y1})
	}
	return quads
}

// descend is the end of the loop of visit: it pushes the children of an internal node, the first
// one last.
func (quads *Stack) descend(q *Frame) {
	children := q.node.children
	if children == nil {
		return
	}
	x0, y0, x1, y1 := q.x0, q.y0, q.x1, q.y1
	xm, ym := (x0+x1)/2, (y0+y1)/2
	if child := children[3]; child != nil {
		quads.push(&Frame{child, xm, ym, x1, y1})
	}
	if child := children[2]; child != nil {
		quads.push(&Frame{child, x0, ym, xm, y1})
	}
	if child := children[1]; child != nil {
		quads.push(&Frame{child, xm, y0, x1, ym})
	}
	if child := children[0]; child != nil {
		quads.push(&Frame{child, x0, y0, xm, ym})
	}
}

// after is the first loop of visitAfter. The caller pops the frames it returns and visits them:
// post-order, the reverse of the order in which a stack walk meets the nodes.
func (t *Quadtree) after() *Stack {
	quads := t.start()
	next := &Stack{}
	for q := quads.pop(); q != nil; q = quads.pop() {
		if children := q.node.children; children != nil {
			x0, y0, x1, y1 := q.x0, q.y0, q.x1, q.y1
			xm, ym := (x0+x1)/2, (y0+y1)/2
			if child := children[0]; child != nil {
				quads.push(&Frame{child, x0, y0, xm, ym})
			}
			if child := children[1]; child != nil {
				quads.push(&Frame{child, xm, y0, x1, ym})
			}
			if child := children[2]; child != nil {
				quads.push(&Frame{child, x0, ym, xm, y1})
			}
			if child := children[3]; child != nil {
				quads.push(&Frame{child, xm, ym, x1, y1})
			}
		}
		next.push(q)
	}
	return next
}
