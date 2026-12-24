// Graph of @dagrejs/graphlib 4: a directed or undirected (multi)graph keyed by string ids.

package main

// Edge is an edge; name is empty for an edge without one.
type Edge struct {
	v, w, name string
}

const (
	// rootParent is the name under which children lists the nodes without a parent.
	rootParent      = "\x00"
	edgeDelimiter   = "\x01"
	defaultEdgeName = "\x00"
)

type graphOptions struct {
	undirected, multigraph, compound bool
}

// Graph has a label of type G, node labels N and edge labels E.
type Graph[G, N, E any] struct {
	label                            G
	undirected, multigraph, compound bool
	// defaults gives the label of a node that is created without one; nil leaves the zero value.
	defaults *orderedMap[N]

	nodeLabels           *orderedMap[N]
	in, out              map[string]*orderedMap[*Edge]
	preds, sucs          map[string]*orderedMap[int]
	edgeObjs             *orderedMap[*Edge]
	edgeLabels           map[string]*edgeLabelBox[E]
	parents              map[string]string
	childSets            map[string]*orderedSet
	nodeCount, edgeCount int
}

// edgeLabelBox lets a lookup tell an absent label from a zero one.
type edgeLabelBox[E any] struct {
	label E
}

func newGraph[G, N, E any](label G, options graphOptions) *Graph[G, N, E] {
	g := &Graph[G, N, E]{
		label:      label,
		undirected: options.undirected,
		multigraph: options.multigraph,
		compound:   options.compound,
		nodeLabels: newOrderedMap[N](),
		in:         make(map[string]*orderedMap[*Edge]),
		out:        make(map[string]*orderedMap[*Edge]),
		preds:      make(map[string]*orderedMap[int]),
		sucs:       make(map[string]*orderedMap[int]),
		edgeObjs:   newOrderedMap[*Edge](),
		edgeLabels: make(map[string]*edgeLabelBox[E]),
		parents:    make(map[string]string),
		childSets:  make(map[string]*orderedSet),
	}
	if options.compound {
		g.childSets[rootParent] = newOrderedMap[none]()
	}
	return g
}

// --- nodes

func (g *Graph[G, N, E]) nodes() []string { return g.nodeLabels.keys() }

func (g *Graph[G, N, E]) sources() []string {
	var sources []string
	for _, v := range g.nodes() {
		if len(g.inEdges(v)) == 0 {
			sources = append(sources, v)
		}
	}
	return sources
}

func (g *Graph[G, N, E]) setNode(v string, label N) {
	if g.nodeLabels.has(v) {
		g.nodeLabels.set(v, label)
	} else {
		g.addNode(v, label)
	}
}

// ensureNode adds the node with the default label unless it exists.
func (g *Graph[G, N, E]) ensureNode(v string) {
	if g.nodeLabels.has(v) {
		return
	}
	var label N
	if g.defaults != nil {
		if e := g.defaults.find(v); e != nil {
			label = e.value
		}
	}
	g.addNode(v, label)
}

func (g *Graph[G, N, E]) addNode(v string, label N) {
	g.nodeLabels.set(v, label)
	if g.compound {
		g.parents[v] = rootParent
		g.childSets[v] = newOrderedMap[none]()
		g.childSets[rootParent].set(v, nil)
	}
	g.in[v] = newOrderedMap[*Edge]()
	g.preds[v] = newOrderedMap[int]()
	g.out[v] = newOrderedMap[*Edge]()
	g.sucs[v] = newOrderedMap[int]()
	g.nodeCount++
}

func (g *Graph[G, N, E]) node(v string) N { return g.nodeLabels.get(v) }

func (g *Graph[G, N, E]) hasNode(v string) bool { return g.nodeLabels.has(v) }

func (g *Graph[G, N, E]) removeNode(v string) {
	if !g.nodeLabels.has(v) {
		return
	}
	g.nodeLabels.delete(v)
	if g.compound {
		g.removeFromParentsChildList(v)
		delete(g.parents, v)
		for _, child := range g.children(v) {
			g.setParent(child, rootParent)
		}
		delete(g.childSets, v)
	}
	for _, id := range g.in[v].keys() {
		g.removeEdge(g.edgeObjs.get(id))
	}
	delete(g.in, v)
	delete(g.preds, v)
	for _, id := range g.out[v].keys() {
		g.removeEdge(g.edgeObjs.get(id))
	}
	delete(g.out, v)
	delete(g.sucs, v)
	g.nodeCount--
}

// --- hierarchy

func (g *Graph[G, N, E]) setParent(v, parent string) {
	if !g.compound {
		panic("Cannot set parent in a non-compound graph")
	}
	if parent != rootParent {
		for p := parent; p != ""; p = g.parent(p) {
			if p == v {
				panic("Setting " + parent + " as parent of " + v + " would create a cycle")
			}
		}
		g.ensureNode(parent)
	}
	g.ensureNode(v)
	g.removeFromParentsChildList(v)
	g.parents[v] = parent
	g.childSets[parent].set(v, nil)
}

func (g *Graph[G, N, E]) removeFromParentsChildList(v string) {
	g.childSets[g.parents[v]].delete(v)
}

// parent returns the parent of a node, or "" at the top level.
func (g *Graph[G, N, E]) parent(v string) string {
	if g.compound {
		if parent := g.parents[v]; parent != rootParent {
			return parent
		}
	}
	return ""
}

func (g *Graph[G, N, E]) children(v string) []string {
	if g.compound {
		if children := g.childSets[v]; children != nil {
			return children.keys()
		}
	} else if v == rootParent {
		return g.nodes()
	}
	return nil
}

// --- neighbours

func (g *Graph[G, N, E]) predecessors(v string) []string { return g.preds[v].keys() }

func (g *Graph[G, N, E]) successors(v string) []string { return g.sucs[v].keys() }

func (g *Graph[G, N, E]) neighbors(v string) []string {
	all := newOrderedMap[none]()
	for _, u := range g.predecessors(v) {
		all.set(u, nil)
	}
	for _, w := range g.successors(v) {
		all.set(w, nil)
	}
	return all.keys()
}

// next returns the nodes that a traversal goes to from v.
func (g *Graph[G, N, E]) next(v string) []string {
	if g.undirected {
		return g.neighbors(v)
	}
	return g.successors(v)
}

// --- edges

func (g *Graph[G, N, E]) edgeID(v, w, name string) string {
	if g.undirected && v > w {
		v, w = w, v
	}
	if name == "" {
		name = defaultEdgeName
	}
	return v + edgeDelimiter + w + edgeDelimiter + name
}

func (g *Graph[G, N, E]) edges() []*Edge { return g.edgeObjs.values() }

// setEdge sets the label of an edge; the name is empty for an edge without one.
func (g *Graph[G, N, E]) setEdge(v, w string, label E, name string) {
	id := g.edgeID(v, w, name)
	if box := g.edgeLabels[id]; box != nil {
		box.label = label
		return
	}
	if name != "" && !g.multigraph {
		panic("Cannot set a named edge when isMultigraph = false")
	}
	g.ensureNode(v)
	g.ensureNode(w)
	g.edgeLabels[id] = &edgeLabelBox[E]{label}
	if g.undirected && v > w {
		v, w = w, v
	}
	edge := &Edge{v, w, name}
	g.edgeObjs.set(id, edge)
	increment(g.preds[w], v)
	increment(g.sucs[v], w)
	g.in[w].set(id, edge)
	g.out[v].set(id, edge)
	g.edgeCount++
}

func increment(counts *orderedMap[int], key string) {
	if e := counts.find(key); e != nil {
		e.value++
	} else {
		counts.set(key, 1)
	}
}

func decrement(counts *orderedMap[int], key string) {
	e := counts.find(key)
	e.value--
	if e.value == 0 {
		counts.delete(key)
	}
}

func (g *Graph[G, N, E]) edge(e *Edge) E { return g.edgeLabels[g.edgeID(e.v, e.w, e.name)].label }

// findEdge returns the box with the label of the unnamed edge from v to w, or nil.
func (g *Graph[G, N, E]) findEdge(v, w string) *edgeLabelBox[E] {
	return g.edgeLabels[g.edgeID(v, w, "")]
}

func (g *Graph[G, N, E]) hasEdge(v, w string) bool { return g.findEdge(v, w) != nil }

func (g *Graph[G, N, E]) removeEdge(e *Edge) {
	id := g.edgeID(e.v, e.w, e.name)
	found := g.edgeObjs.find(id)
	if found == nil {
		return
	}
	v, w := found.value.v, found.value.w
	delete(g.edgeLabels, id)
	g.edgeObjs.delete(id)
	decrement(g.preds[w], v)
	decrement(g.sucs[v], w)
	g.in[w].delete(id)
	g.out[v].delete(id)
	g.edgeCount--
}

func (g *Graph[G, N, E]) inEdges(v string) []*Edge {
	if g.undirected {
		return g.nodeEdges(v)
	}
	return g.in[v].values()
}

func (g *Graph[G, N, E]) outEdges(v string) []*Edge {
	if g.undirected {
		return g.nodeEdges(v)
	}
	return g.out[v].values()
}

func (g *Graph[G, N, E]) nodeEdges(v string) []*Edge {
	all := newOrderedMap[*Edge]()
	for e := g.in[v].first; e != nil; e = e.next {
		all.set(e.key, e.value)
	}
	for e := g.out[v].first; e != nil; e = e.next {
		all.set(e.key, e.value)
	}
	return all.values()
}

// --- traversal

type frame struct {
	node      string
	neighbors []string
	next      int
}

// traversal is a depth-first walk with an explicit stack: a slice that never shrinks and its length.
type traversal[G, N, E any] struct {
	graph   *Graph[G, N, E]
	post    bool
	visited stringSet
	result  []string
	stack   []*frame
	depth   int
}

// traverse returns the nodes of the graph in pre-order or post-order from the starts.
func (g *Graph[G, N, E]) traverse(starts []string, post bool) []string {
	t := &traversal[G, N, E]{graph: g, post: post, visited: make(stringSet)}
	for _, start := range starts {
		if !g.hasNode(start) {
			panic("Graph does not have node: " + start)
		}
		if t.visited[start] {
			continue
		}
		t.enter(start)
		for t.depth > 0 {
			top := t.stack[t.depth-1]
			if top.next < len(top.neighbors) {
				w := top.neighbors[top.next]
				top.next++
				if !t.visited[w] {
					t.enter(w)
				}
			} else {
				t.depth--
				if post {
					t.result = append(t.result, top.node)
				}
			}
		}
	}
	return t.result
}

func (t *traversal[G, N, E]) enter(v string) {
	t.visited[v] = true
	if !t.post {
		t.result = append(t.result, v)
	}
	f := &frame{node: v, neighbors: t.graph.next(v)}
	if t.depth < len(t.stack) {
		t.stack[t.depth] = f
	} else {
		t.stack = append(t.stack, f)
	}
	t.depth++
}
