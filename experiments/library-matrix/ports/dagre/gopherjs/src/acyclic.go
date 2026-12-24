package main

// acyclicWalk finds the back edges of a depth-first walk.
type acyclicWalk struct {
	g              *LayoutGraph
	fas            []*Edge
	stack, visited stringSet
}

func (walk *acyclicWalk) dfs(v string) {
	if walk.visited[v] {
		return
	}
	walk.visited[v] = true
	walk.stack[v] = true
	for _, e := range walk.g.outEdges(v) {
		if walk.stack[e.w] {
			walk.fas = append(walk.fas, e)
		} else {
			walk.dfs(e.w)
		}
	}
	delete(walk.stack, v)
}

func dfsFas(g *LayoutGraph) []*Edge {
	walk := &acyclicWalk{g: g, stack: make(stringSet), visited: make(stringSet)}
	for _, v := range g.sources() {
		walk.dfs(v)
	}
	for _, v := range g.nodes() {
		walk.dfs(v)
	}
	return walk.fas
}

// makeAcyclic reverses the back edges.
func makeAcyclic(g *LayoutGraph, ids *Ids) {
	for _, e := range dfsFas(g) {
		label := g.edge(e)
		g.removeEdge(e)
		label.forwardName = e.name
		label.reversed = true
		g.setEdge(e.w, e.v, label, ids.unique("rev"))
	}
}

func undoAcyclic(g *LayoutGraph) {
	for _, e := range g.edges() {
		label := g.edge(e)
		if label.reversed {
			g.removeEdge(e)
			forwardName := label.forwardName
			label.reversed = false
			label.forwardName = ""
			g.setEdge(e.w, e.v, label, forwardName)
		}
	}
}
