package main

import (
	"math"
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

// The driver of libraries/react-flow/reference.mjs: it builds a graph, mounts the application and
// clicks, drags, pans and edits.

type mulberry32 struct{ state int32 }

func (g *mulberry32) next() float64 {
	g.state += 0x6d2b79f5
	s := uint32(g.state)
	t := int32(s^s>>15) * int32(1|s)
	t = (t + int32(uint32(t)^uint32(t)>>7)*(61|t)) ^ t
	return float64(uint32(t)^uint32(t)>>14) / 4294967296
}

// below returns a whole number below n.
func (g *mulberry32) below(n int) int { return int(g.next() * float64(n)) }

func hashString(hash int32, s string) int32 {
	for i := 0; i < len(s); i++ {
		hash = hash*31 + int32(s[i])
	}
	return hash
}

type driver struct {
	random, content      *mulberry32
	columns, ticks       int
	stores               *stores
	handle               *appHandle
	nodeCount, edgeCount int
	host                 *js.Object
	edgeLayer, nodeLayer *js.Object
}

func (d *driver) makeNode(i int) *flowNode {
	width := float64(100 + d.content.below(80))
	height := float64(36 + d.content.below(20))
	x := float64(i%d.columns*220 + d.content.below(40))
	y := float64(i/d.columns*130 + d.content.below(40))
	return &flowNode{
		id: "n" + strconv.Itoa(i), position: &xyPosition{x, y}, data: newNodeData("Node " + strconv.Itoa(i)),
		width: number(width), height: number(height), zIndex: absent,
		handles: []*nodeHandle{
			{kind: handleTarget, position: positionTop, x: width/2 - 3, y: -3, width: 6, height: 6},
			{kind: handleSource, position: positionBottom, x: width/2 - 3, y: height - 3, width: 6, height: 6},
		},
	}
}

func makeEdge(i int, source, target string) *flowEdge {
	return &flowEdge{id: "e" + strconv.Itoa(i), source: source, target: target, zIndex: absent, interactionWidth: absent}
}

func (d *driver) build(count, extraEdges int) (*nodeList, *edgeList) {
	nodes, edges := &nodeList{}, &edgeList{}
	for i := 0; i < count; i++ {
		nodes.items = append(nodes.items, d.makeNode(i))
	}
	for i := 1; i < count; i++ {
		target := "n" + strconv.Itoa(i)
		source := max(0, i-1-d.random.below(d.columns+1))
		edges.items = append(edges.items, makeEdge(len(edges.items), "n"+strconv.Itoa(source), target))
		if d.random.below(100) < extraEdges {
			source := d.random.below(i)
			edges.items = append(edges.items, makeEdge(len(edges.items), "n"+strconv.Itoa(source), target))
		}
	}
	d.nodeCount, d.edgeCount = len(nodes.items), len(edges.items)
	return nodes, edges
}

func childCount(layer *js.Object) int { return layer.Get("childElementCount").Int() }

func (d *driver) randomChild(layer *js.Object) *js.Object {
	return layer.Get("children").Index(d.random.below(childCount(layer)))
}

func click(element *js.Object) {
	flushSync(func() {
		init := object.New()
		init.Set("bubbles", true)
		element.Call("dispatchEvent", js.Global.Get("MouseEvent").New("click", init))
	})
}

func run(input *js.Object) js.S {
	seed, salt := int32(input.Get("seed").Int()), int32(input.Get("salt").Int())
	d := &driver{
		random: &mulberry32{seed}, content: &mulberry32{seed + salt},
		columns: int(math.Ceil(math.Sqrt(input.Get("nodes").Float()))), ticks: input.Get("ticks").Int(),
		handle: &appHandle{}, host: document.Call("createElement", "div"),
	}
	nodes, edges := d.build(input.Get("nodes").Int(), input.Get("extraEdges").Int())
	d.stores = newStores(&transform{0, 0, 1}, input.Get("width").Float(), input.Get("height").Float())
	document.Get("body").Call("appendChild", d.host)
	root := client.Call("createRoot", d.host)
	defer func() {
		flushSync(func() { root.Call("unmount") })
		d.host.Call("remove")
	}()
	props := object.New()
	props.Set("initialNodes", js.MakeWrapper(nodes))
	props.Set("initialEdges", js.MakeWrapper(edges))
	props.Set("handle", js.MakeWrapper(d.handle))
	props.Set("stores", js.MakeWrapper(d.stores))
	props.Set("onlyRenderVisibleElements", input.Get("visibleOnly").Bool())
	flushSync(func() { root.Call("render", jsx(app, props)) })
	return d.steps(input)
}

func (d *driver) steps(input *js.Object) js.S {
	out := js.S{}
	viewport := d.host.Call("querySelector", ".react-flow__viewport")
	layers := viewport.Get("children")
	d.edgeLayer, d.nodeLayer = layers.Index(0), layers.Index(1)
	detail := input.Get("detail").Bool()
	hash := int32(0)
	look := func(op string) {
		nodeTotal, edgeTotal := childCount(d.nodeLayer), childCount(d.edgeLayer)
		if nodeTotal > 0 {
			hash = hashString(hash, d.nodeLayer.Get("children").Index(d.random.below(nodeTotal)).Get("style").Get("transform").String())
		}
		if edgeTotal > 0 {
			path := d.edgeLayer.Get("children").Index(d.random.below(edgeTotal)).Call("querySelector", "path")
			hash = hashString(hash, path.Call("getAttribute", "d").String())
		}
		nodes, edges := d.stores.nodes.state, d.stores.edges.state
		out = append(out, js.S{op, len(nodes.nodes.items), nodes.nodeLookup.size(), len(edges.edges.items),
			edges.connectionLookup.size(), nodeTotal, edgeTotal, viewport.Get("style").Get("transform"), hash})
		if detail {
			out = append(out, d.host.Get("innerHTML"))
		}
	}
	look("mount")
	script := input.Get("script")
	for step := 0; step < input.Get("steps").Int(); step++ {
		op := script.Index(step % script.Length()).String()
		switch op {
		case "drag":
			d.drag()
		case "select":
			if childCount(d.nodeLayer) > 0 {
				click(d.randomChild(d.nodeLayer))
			}
		case "edge":
			if childCount(d.edgeLayer) > 0 {
				click(d.randomChild(d.edgeLayer).Call("querySelector", ".react-flow__edge-interaction"))
			}
		case "pan":
			d.pan()
		case "zoom":
			d.zoom()
		case "label":
			d.label()
		case "add":
			d.add()
		case "remove":
			d.remove()
		}
		look(op)
	}
	return out
}

// drag moves the selected nodes, or a random visible one, with the pointer.
func (d *driver) drag() {
	lookup := d.stores.nodes.state.nodeLookup
	items := newOrderedMap[*dragItem]()
	for e := lookup.first; e != nil; e = e.next {
		if e.value.selected == yes {
			items.set(e.key, &dragItem{e.value.position})
		}
	}
	if items.size() == 0 && childCount(d.nodeLayer) > 0 {
		id := d.randomChild(d.nodeLayer).Call("getAttribute", "data-id").String()
		items.set(id, &dragItem{lookup.get(id).position})
	}
	for tick := d.ticks; tick >= 0; tick-- {
		dx := float64(d.random.below(21) - 8)
		dy := float64(d.random.below(17) - 6)
		for e := items.first; e != nil; e = e.next {
			from := e.value.position
			items.set(e.key, &dragItem{&xyPosition{from.x + dx, from.y + dy}})
		}
		flushSync(func() { d.stores.updateNodePositions(items, tick > 0) })
	}
}

func (d *driver) setTransform(t *transform) {
	next := *d.stores.viewport.state
	next.transform = t
	d.stores.viewport.setState(&next)
}

func (d *driver) pan() {
	for tick := 0; tick < d.ticks; tick++ {
		t := d.stores.viewport.state.transform
		x := t.x - float64(d.random.below(60)) + 20
		y := t.y - float64(d.random.below(40)) + 12
		flushSync(func() { d.setTransform(&transform{x, y, t.zoom}) })
	}
}

func (d *driver) zoom() {
	zoom := []float64{0.5, 0.75, 1, 1.25}[d.random.below(4)]
	span := float64(d.columns*130) * zoom
	flushSync(func() {
		x := math.Floor(d.random.next() * span)
		y := math.Floor(d.random.next() * span)
		d.setTransform(&transform{-x, -y, zoom})
	})
}

func (d *driver) label() {
	var changes []*change[*flowNode]
	nodes := d.handle.nodes.items
	for i := 0; i < 5 && len(nodes) > 0; i++ {
		id := nodes[d.random.below(len(nodes))].id
		data := newNodeData("Renamed " + id + " " + strconv.Itoa(d.content.below(1000)))
		changes = append(changes, &change[*flowNode]{id: id, kind: changeData, data: data})
	}
	flushSync(func() { updateNodes(d.handle.setNodes, newChangeset(changes)) })
}

func (d *driver) add() {
	nodes := d.handle.nodes.items
	var added []*change[*flowNode]
	var edges []*flowEdge
	for i := 0; i < 5; i++ {
		node := d.makeNode(d.nodeCount)
		d.nodeCount++
		source := node.id
		if len(nodes) > 0 {
			source = nodes[d.random.below(len(nodes))].id
		}
		added = append(added, &change[*flowNode]{id: node.id, kind: changeAdd, item: node})
		edges = append(edges, makeEdge(d.edgeCount, source, node.id))
		d.edgeCount++
	}
	flushSync(func() {
		updateNodes(d.handle.setNodes, newChangeset(added))
		d.handle.setEdges.Invoke(func(current *edgeList) *js.Object {
			items := make([]*flowEdge, 0, len(current.items)+len(edges))
			return js.MakeWrapper(&edgeList{append(append(items, current.items...), edges...)})
		})
	})
}

func (d *driver) remove() {
	nodes := d.handle.nodes.items
	if len(nodes) <= 1 {
		return
	}
	id := nodes[d.random.below(len(nodes))].id
	flushSync(func() {
		updateNodes(d.handle.setNodes, newChangeset([]*change[*flowNode]{{id: id, kind: changeRemove}}))
		d.handle.setEdges.Invoke(func(current *edgeList) *js.Object {
			next := &edgeList{}
			for _, edge := range current.items {
				if edge.source != id && edge.target != id {
					next.items = append(next.items, edge)
				}
			}
			return js.MakeWrapper(next)
		})
	})
}

func main() { js.Module.Get("exports").Set("run", run) }
