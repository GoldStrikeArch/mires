// The records that the layout reads and writes. They are mutable and shared by pointer between the
// layout graph and the graphs derived from it. A flag tells whether an optional number is present;
// an empty string and a nil pointer stand for an absent field.

package main

const (
	rankdirTB = "TB"
	rankdirBT = "BT"
	rankdirLR = "LR"
	rankdirRL = "RL"

	labelposL = "l"
	labelposC = "c"
	labelposR = "r"

	// The kinds of dummy nodes.
	dummyEdge      = "edge"
	dummyBorder    = "border"
	dummyEdgeLabel = "edge-label"
	dummyEdgeProxy = "edge-proxy"
	dummySelfEdge  = "selfedge"
	dummyRoot      = "root"

	borderLeft  = "borderLeft"
	borderRight = "borderRight"

	rankalignTop    = "top"
	rankalignCenter = "center"
	rankalignBottom = "bottom"
)

// The four alignments of the coordinate assignment, in the order in which it makes them.
const (
	alignNone = iota - 1
	alignUL
	alignUR
	alignDL
	alignDR
)

type Point struct {
	x, y float64
}

type SelfEdge struct {
	e     *Edge
	label *EdgeLabel
}

type NodeLabel struct {
	width, height        float64
	hasRank, hasPosition bool
	rank, order          int
	x, y                 float64
	dummy                string
	borderType           string
	labelpos             string
	selfEdges            []*SelfEdge
	// The edge that a dummy node stands for, and its label.
	edgeObj   *Edge
	edgeLabel *EdgeLabel
	// The first border node and rank of a cluster; a flat graph has none.
	borderTop  string
	hasMinRank bool
	minRank    int
}

type EdgeLabel struct {
	minlen                    int
	weight                    float64
	width, height             float64
	labeloffset               float64
	labelpos                  string
	hasLabelRank, hasPosition bool
	labelRank                 int
	points                    []*Point
	x, y                      float64
	reversed                  bool
	forwardName               string
	// nestingEdge is set on the edges between the borders of a cluster and its nodes.
	nestingEdge bool
}

// newEdgeLabel returns a label with the defaults of dagre.
func newEdgeLabel() *EdgeLabel {
	return &EdgeLabel{minlen: 1, weight: 1, labeloffset: 10, labelpos: labelposR}
}

type GraphLabel struct {
	rankdir                   string
	nodesep, edgesep, ranksep float64
	marginx, marginy          float64
	width, height             float64
	nestingRoot               string
	nodeRankFactor            int
	maxRank                   int
	rankalign                 string
	align                     int
	dummyChains               []string
	// previous is kept by the original in a WeakMap keyed by the input graph.
	previous *PreviousLayout
}

type LayoutGraph = Graph[*GraphLabel, *NodeLabel, *EdgeLabel]

type NodeMap = orderedMap[*NodeLabel]

// PreviousLayout is what a layout leaves for a later dynamic layout: the layout graph and a deep copy
// of its node labels as they were after position.
type PreviousLayout struct {
	// The type is spelled out because an alias cannot be part of a recursive type.
	graph    *Graph[*GraphLabel, *NodeLabel, *EdgeLabel]
	rawNodes *NodeMap
}

func copyEdge(e *Edge) *Edge {
	if e == nil {
		return nil
	}
	copied := *e
	return &copied
}

func copyEdgeLabel(label *EdgeLabel) *EdgeLabel {
	if label == nil {
		return nil
	}
	copied := *label
	if label.points != nil {
		copied.points = make([]*Point, len(label.points))
		for i, p := range label.points {
			copied.points[i] = &Point{p.x, p.y}
		}
	}
	return &copied
}

func copyNodeLabel(label *NodeLabel) *NodeLabel {
	copied := *label
	copied.edgeObj = copyEdge(label.edgeObj)
	copied.edgeLabel = copyEdgeLabel(label.edgeLabel)
	if label.selfEdges != nil {
		copied.selfEdges = make([]*SelfEdge, len(label.selfEdges))
		for i, s := range label.selfEdges {
			copied.selfEdges[i] = &SelfEdge{copyEdge(s.e), copyEdgeLabel(s.label)}
		}
	}
	return &copied
}

// copyNodes is `JSON.parse(JSON.stringify(g._nodes))`: every label is copied with all it refers to.
func copyNodes(g *LayoutGraph) *NodeMap {
	copied := newOrderedMap[*NodeLabel]()
	for _, v := range g.nodes() {
		copied.set(v, copyNodeLabel(g.node(v)))
	}
	return copied
}
