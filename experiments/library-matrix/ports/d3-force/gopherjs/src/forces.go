// The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.

package main

import (
	"math"
	"strconv"
)

// Force is d3's force function and its initialize method.
type Force interface {
	initialize(nodes []*Node, random *Lcg)
	apply(alpha float64)
}

// ManyBody is manyBody.js.
type ManyBody struct {
	nodes                              []*Node
	random                             *Lcg
	strength                           float64
	strengths                          []float64
	distanceMin2, distanceMax2, theta2 float64
}

func manyBody(strength, theta, distanceMax float64) *ManyBody {
	return &ManyBody{strength: strength, distanceMin2: 1, distanceMax2: distanceMax * distanceMax, theta2: theta * theta}
}

func (f *ManyBody) initialize(nodes []*Node, random *Lcg) {
	f.nodes = nodes
	f.random = random
	f.strengths = make([]float64, len(nodes))
	for _, node := range nodes {
		f.strengths[node.index] = f.strength
	}
}

func (f *ManyBody) apply(alpha float64) {
	tree := quadtree(f.nodes, false)
	next := tree.after()
	for q := next.pop(); q != nil; q = next.pop() {
		f.accumulate(q.node)
	}
	for _, node := range f.nodes {
		quads := tree.start()
		for q := quads.pop(); q != nil; q = quads.pop() {
			if !f.attract(q.node, q.x0, q.x1, node, alpha) {
				quads.descend(q)
			}
		}
	}
}

func (f *ManyBody) accumulate(quad *Quad) {
	strength := 0.0
	if children := quad.children; children != nil {
		// For internal nodes, accumulate forces from child quadrants.
		weight, x, y := 0.0, 0.0, 0.0
		for i := 0; i < 4; i++ {
			q := children[i]
			if q == nil {
				continue
			}
			if c := math.Abs(q.value); c != 0 {
				strength += q.value
				weight += c
				x += c * q.x
				y += c * q.y
			}
		}
		quad.x = x / weight
		quad.y = y / weight
	} else {
		// For leaf nodes, accumulate forces from coincident quadrants.
		quad.x = quad.data.x
		quad.y = quad.data.y
		for q := quad; q != nil; q = q.next {
			strength += f.strengths[q.data.index]
		}
	}
	quad.value = strength
}

// attract is the visitor of force, d3's inner apply.
func (f *ManyBody) attract(quad *Quad, x1, x2 float64, node *Node, alpha float64) bool {
	value := quad.value
	if value == 0 {
		return true
	}

	x, y := quad.x-node.x, quad.y-node.y
	w := x2 - x1
	l := x*x + y*y

	// Apply the Barnes-Hut approximation if possible.
	// Limit forces for very close nodes; randomize direction if coincident.
	if w*w/f.theta2 < l {
		if l < f.distanceMax2 {
			if x == 0 {
				x = jiggle(f.random)
				l += x * x
			}
			if y == 0 {
				y = jiggle(f.random)
				l += y * y
			}
			if l < f.distanceMin2 {
				l = math.Sqrt(f.distanceMin2 * l)
			}
			node.vx += x * value * alpha / l
			node.vy += y * value * alpha / l
		}
		return true
	}

	// Otherwise, process points directly.
	if quad.children != nil || l >= f.distanceMax2 {
		return false
	}

	// Limit forces for very close nodes; randomize direction if coincident.
	if quad.data != node || quad.next != nil {
		if x == 0 {
			x = jiggle(f.random)
			l += x * x
		}
		if y == 0 {
			y = jiggle(f.random)
			l += y * y
		}
		if l < f.distanceMin2 {
			l = math.Sqrt(f.distanceMin2 * l)
		}
	}

	for q := quad; q != nil; q = q.next {
		if q.data != node {
			w := f.strengths[q.data.index] * alpha / l
			node.vx += x * w
			node.vy += y * w
		}
	}
	return false
}

// LinkIds is a link by node ids, as the caller gives it.
type LinkIds struct{ source, target int }

// ResolvedLink is a link whose ends are resolved: d3 replaces the ids in the link by the nodes.
type ResolvedLink struct {
	index          int
	source, target *Node
}

// Link is link.js.
type Link struct {
	ids                        []*LinkIds
	links                      []*ResolvedLink
	random                     *Lcg
	distance                   float64
	iterations                 int
	strengths, distances, bias []float64
}

func find(nodeByID map[int]*Node, id int) *Node {
	node := nodeByID[id]
	if node == nil {
		panic("node not found: " + strconv.Itoa(id))
	}
	return node
}

func (f *Link) initialize(nodes []*Node, random *Lcg) {
	f.random = random
	m := len(f.ids)
	nodeByID := make(map[int]*Node, len(nodes))
	for _, node := range nodes {
		nodeByID[node.index] = node
	}
	count := make([]int, len(nodes))
	f.links = make([]*ResolvedLink, m)
	for i, ids := range f.ids {
		link := &ResolvedLink{i, find(nodeByID, ids.source), find(nodeByID, ids.target)}
		f.links[i] = link
		count[link.source.index]++
		count[link.target.index]++
	}
	f.bias = make([]float64, m)
	for i, link := range f.links {
		source, target := count[link.source.index], count[link.target.index]
		f.bias[i] = float64(source) / float64(source+target)
	}
	f.strengths = make([]float64, m)
	for i, link := range f.links {
		least := count[link.source.index]
		if target := count[link.target.index]; target < least {
			least = target
		}
		f.strengths[i] = 1 / float64(least)
	}
	f.distances = make([]float64, m)
	for i := range f.links {
		f.distances[i] = f.distance
	}
}

func (f *Link) apply(alpha float64) {
	for k := 0; k < f.iterations; k++ {
		for i, link := range f.links {
			source, target := link.source, link.target
			x := target.x + target.vx - source.x - source.vx
			if x == 0 || x != x {
				x = jiggle(f.random)
			}
			y := target.y + target.vy - source.y - source.vy
			if y == 0 || y != y {
				y = jiggle(f.random)
			}
			l := math.Sqrt(x*x + y*y)
			l = (l - f.distances[i]) / l * alpha * f.strengths[i]
			x *= l
			y *= l
			b := f.bias[i]
			target.vx -= x * b
			target.vy -= y * b
			b = 1 - b
			source.vx += x * b
			source.vy += y * b
		}
	}
}

// Collide is collide.js.
type Collide struct {
	nodes      []*Node
	random     *Lcg
	radius     float64
	radii      []float64
	strength   float64
	iterations int
}

func (f *Collide) initialize(nodes []*Node, random *Lcg) {
	f.nodes = nodes
	f.random = random
	f.radii = make([]float64, len(nodes))
	for _, node := range nodes {
		f.radii[node.index] = f.radius
	}
}

func (f *Collide) prepare(quad *Quad) {
	if quad.data != nil {
		quad.r = f.radii[quad.data.index]
		return
	}
	quad.r = 0
	children := quad.children
	for i := 0; i < 4; i++ {
		if q := children[i]; q != nil && q.r > quad.r {
			quad.r = q.r
		}
	}
}

func (f *Collide) apply(alpha float64) {
	for k := 0; k < f.iterations; k++ {
		tree := quadtree(f.nodes, true)
		next := tree.after()
		for q := next.pop(); q != nil; q = next.pop() {
			f.prepare(q.node)
		}
		for _, node := range f.nodes {
			ri := f.radii[node.index]
			ri2 := ri * ri
			xi, yi := node.x+node.vx, node.y+node.vy
			quads := tree.start()
			for q := quads.pop(); q != nil; q = quads.pop() {
				quad := q.node
				rj := quad.r
				r := ri + rj
				if data := quad.data; data != nil {
					if data.index > node.index {
						f.separate(node, data, xi, yi, ri2, rj, r)
					}
				} else if !(q.x0 > xi+r || q.x1 < xi-r || q.y0 > yi+r || q.y1 < yi-r) {
					quads.descend(q)
				}
			}
		}
	}
}

// separate pushes two overlapping nodes apart: d3's inner apply for a leaf.
func (f *Collide) separate(node, data *Node, xi, yi, ri2, rj, r float64) {
	x := xi - data.x - data.vx
	y := yi - data.y - data.vy
	l := x*x + y*y
	if l < r*r {
		if x == 0 {
			x = jiggle(f.random)
			l += x * x
		}
		if y == 0 {
			y = jiggle(f.random)
			l += y * y
		}
		l = math.Sqrt(l)
		l = (r - l) / l * f.strength
		x *= l
		y *= l
		rj *= rj
		r = rj / (ri2 + rj)
		node.vx += x * r
		node.vy += y * r
		r = 1 - r
		data.vx -= x * r
		data.vy -= y * r
	}
}

// PositionX is x.js.
type PositionX struct {
	nodes         []*Node
	x, strength   float64
	strengths, xz []float64
}

func (f *PositionX) initialize(nodes []*Node, _ *Lcg) {
	f.nodes = nodes
	f.strengths = make([]float64, len(nodes))
	f.xz = make([]float64, len(nodes))
	for i := range nodes {
		f.xz[i] = f.x
		if f.x == f.x {
			f.strengths[i] = f.strength
		}
	}
}

func (f *PositionX) apply(alpha float64) {
	for i, node := range f.nodes {
		node.vx += (f.xz[i] - node.x) * f.strengths[i] * alpha
	}
}

// PositionY is y.js.
type PositionY struct {
	nodes         []*Node
	y, strength   float64
	strengths, yz []float64
}

func (f *PositionY) initialize(nodes []*Node, _ *Lcg) {
	f.nodes = nodes
	f.strengths = make([]float64, len(nodes))
	f.yz = make([]float64, len(nodes))
	for i := range nodes {
		f.yz[i] = f.y
		if f.y == f.y {
			f.strengths[i] = f.strength
		}
	}
}

func (f *PositionY) apply(alpha float64) {
	for i, node := range f.nodes {
		node.vy += (f.yz[i] - node.y) * f.strengths[i] * alpha
	}
}

// Center is center.js.
type Center struct {
	nodes          []*Node
	x, y, strength float64
}

func (f *Center) initialize(nodes []*Node, _ *Lcg) { f.nodes = nodes }

func (f *Center) apply(alpha float64) {
	n := float64(len(f.nodes))
	sx, sy := 0.0, 0.0
	for _, node := range f.nodes {
		sx += node.x
		sy += node.y
	}
	sx = (sx/n - f.x) * f.strength
	sy = (sy/n - f.y) * f.strength
	for _, node := range f.nodes {
		node.x -= sx
		node.y -= sy
	}
}
