// Entry of the GopherJS port: the seeded program of libraries/dagre/reference.mjs. The input is read
// through *js.Object; the rows are slices that GopherJS converts to JS arrays.

package main

import (
	"math"
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

// generator is mulberry32, a seeded generator of [0, 1).
type generator struct {
	state uint32
}

func (g *generator) next() float64 {
	g.state += 0x6d2b79f5
	s := g.state
	t := (s ^ s>>15) * (1 | s)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (g *generator) int(n int) int { return int(math.Floor(g.next() * float64(n))) }

// mix is `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
func mix(hash int32, value float64) int32 {
	sum := float64(hash*31) + value
	if sum < 0 {
		sum = math.Ceil(sum)
	} else {
		sum = math.Floor(sum)
	}
	// The remainder has the sign of the sum, so it takes one step at most to the range of int32.
	sum = math.Mod(sum, 4294967296)
	if sum >= 2147483648 {
		sum -= 4294967296
	} else if sum < -2147483648 {
		sum += 4294967296
	}
	return int32(sum)
}

// options is the input of a run.
type options struct {
	seed, salt, graphs, nodes, window, dense, labels int
	rankdir                                          string
	nodesep, ranksep                                 float64
	detail                                           bool
}

func readOptions(input *js.Object) *options {
	return &options{
		seed:    input.Get("seed").Int(),
		salt:    input.Get("salt").Int(),
		graphs:  input.Get("graphs").Int(),
		nodes:   input.Get("nodes").Int(),
		window:  input.Get("window").Int(),
		dense:   input.Get("dense").Int(),
		labels:  input.Get("labels").Int(),
		rankdir: input.Get("rankdir").String(),
		nodesep: input.Get("nodesep").Float(),
		ranksep: input.Get("ranksep").Float(),
		detail:  input.Get("detail").Bool(),
	}
}

func nodeID(i int) string { return "n" + strconv.Itoa(i) }

func build(input *options, seed int) *LayoutGraph {
	shape := &generator{uint32(seed)}
	size := &generator{uint32(seed + input.salt)}
	graph := newGraph[*GraphLabel, *NodeLabel, *EdgeLabel](&GraphLabel{
		rankdir:   input.rankdir,
		nodesep:   input.nodesep,
		edgesep:   20,
		ranksep:   input.ranksep,
		marginx:   8,
		marginy:   8,
		rankalign: rankalignCenter,
		align:     alignNone,
	}, graphOptions{multigraph: true})
	for i := 0; i < input.nodes; i++ {
		width := 40 + math.Floor(size.next()*160)
		height := 24 + math.Floor(size.next()*40)
		graph.setNode(nodeID(i), &NodeLabel{width: width, height: height})
	}
	for i := 1; i < input.nodes; i++ {
		parents := 1
		if shape.int(100) < input.dense {
			parents = 2
		}
		for k := 0; k < parents; k++ {
			parent := i - 1 - shape.int(input.window)
			if parent < 0 {
				parent = 0
			}
			graph.setEdge(nodeID(parent), nodeID(i), randomEdgeLabel(input, shape, size), "e"+strconv.Itoa(k))
		}
		if odd := shape.int(100); odd < 3 {
			target := shape.int(i)
			graph.setEdge(nodeID(i), nodeID(target), randomEdgeLabel(input, shape, size), "back")
		} else if odd < 5 {
			graph.setEdge(nodeID(i), nodeID(i), randomEdgeLabel(input, shape, size), "self")
		}
	}
	return graph
}

func randomEdgeLabel(input *options, shape, size *generator) *EdgeLabel {
	label := newEdgeLabel()
	if shape.int(100) < input.labels {
		label.width = 20 + math.Floor(size.next()*60)
		label.height = 14
		label.minlen = 1 + shape.int(2)
		label.weight = float64(1 + shape.int(3))
		switch shape.int(3) {
		case 0:
			label.labelpos = labelposL
		case 1:
			label.labelpos = labelposC
		}
	} else {
		label.weight = float64(1 + shape.int(2))
	}
	return label
}

func run(object *js.Object) interface{} {
	input := readOptions(object)
	ids := &Ids{}
	out := []interface{}{}
	for g := 0; g < input.graphs; g++ {
		graph := build(input, input.seed+g)
		graph.label.previous = layout(graph, ids, &Options{})
		var hash int32
		points := 0
		sumX, sumY := 0.0, 0.0
		nodes, edges := []interface{}{}, []interface{}{}
		for _, v := range graph.nodes() {
			node := graph.node(v)
			hash = mix(mix(mix(mix(hash, node.x*64), node.y*64), float64(node.rank)), float64(node.order))
			if input.detail {
				nodes = append(nodes, []interface{}{v, node.x, node.y, node.rank, node.order})
			}
		}
		for _, e := range graph.edges() {
			edge := graph.edge(e)
			points += len(edge.points)
			for _, p := range edge.points {
				sumX += p.x
				sumY += p.y
				hash = mix(mix(hash, p.x*64), p.y*64)
			}
			if input.detail {
				labelPosition := []interface{}{}
				if edge.hasPosition {
					labelPosition = []interface{}{edge.x, edge.y}
				}
				pairs := make([]interface{}, len(edge.points))
				for i, p := range edge.points {
					pairs[i] = []interface{}{p.x, p.y}
				}
				edges = append(edges, []interface{}{e.v, e.w, e.name, labelPosition, pairs})
			}
		}
		row := []interface{}{
			graph.nodeCount, graph.edgeCount, points, graph.label.width, graph.label.height, sumX, sumY, hash,
		}
		if input.detail {
			row = append(row, nodes, edges)
		}
		out = append(out, row)
	}
	return out
}

func main() { js.Module.Get("exports").Set("run", run) }
