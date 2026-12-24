package main

type lowLim struct {
	low, lim int
}

// parentDummyChains gives each dummy node the cluster that its edge crosses at that rank. In a flat
// graph the path between the end points is the root alone, and the walk along the chains finds no
// parent.
func parentDummyChains(g *LayoutGraph) {
	walk := &hierarchyWalk{g: g, result: make(map[string]*lowLim)}
	for _, v := range g.children(rootParent) {
		walk.dfs(v)
	}
	for _, v := range g.label.dummyChains {
		edgeObj := g.node(v).edgeObj
		path := findPath(g, walk.result, edgeObj.v, edgeObj.w)
		for v != edgeObj.w {
			node := g.node(v)
			for _, parent := range path {
				if parent != "" && node.hasRank {
					panic(clustersUnsupported)
				}
			}
			v = g.successors(v)[0]
		}
	}
}

// findPath returns the path from v to w through their lowest common ancestor; "" is the root.
func findPath(g *LayoutGraph, postorderNums map[string]*lowLim, v, w string) []string {
	var path []string
	vRange, wRange := postorderNums[v], postorderNums[w]
	low, lim := vRange.low, vRange.lim
	if wRange.low < low {
		low = wRange.low
	}
	if wRange.lim > lim {
		lim = wRange.lim
	}

	// Traverse up from v to find the lowest common ancestor.
	parent := v
	for {
		parent = g.parent(parent)
		path = append(path, parent)
		if parent == "" {
			break
		}
		if covering := postorderNums[parent]; covering.low <= low && lim <= covering.lim {
			break
		}
	}
	lca := parent

	// Traverse from w to the lowest common ancestor.
	var wPath []string
	for parent = g.parent(w); parent != lca; parent = g.parent(parent) {
		wPath = append(wPath, parent)
	}
	reverse(wPath)
	return append(path, wPath...)
}

// hierarchyWalk numbers the nodes in post-order over the hierarchy.
type hierarchyWalk struct {
	g      *LayoutGraph
	result map[string]*lowLim
	lim    int
}

func (walk *hierarchyWalk) dfs(v string) {
	low := walk.lim
	for _, child := range walk.g.children(v) {
		walk.dfs(child)
	}
	walk.result[v] = &lowLim{low, walk.lim}
	walk.lim++
}
