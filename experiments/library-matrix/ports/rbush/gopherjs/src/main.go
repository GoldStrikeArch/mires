// Entry of the GopherJS port: the seeded program of libraries/rbush/reference.mjs. The input is
// read through *js.Object; the rows are slices that GopherJS converts to JS arrays.

package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

// generator is mulberry32, a seeded generator of [0, 1), with the item generator on top of it.
type generator struct {
	state       uint32
	world, salt float64
	id          int
}

func (g *generator) next() float64 {
	g.state += 0x6d2b79f5
	s := g.state
	t := (s ^ s>>15) * (1 | s)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (g *generator) item(size float64) *Item {
	minX := g.next()*g.world + g.salt
	minY := g.next()*g.world + g.salt
	maxX := minX + g.next()*size
	maxY := minY + g.next()*size
	item := &Item{minX, minY, maxX, maxY, g.id}
	g.id++
	return item
}

// window draws a search window, which takes an id as every generated box does.
func (g *generator) window(size float64) *Box {
	minX := g.next()*g.world + g.salt
	minY := g.next()*g.world + g.salt
	maxX := minX + g.next()*size
	maxY := minY + g.next()*size
	g.id++
	return &Box{minX, minY, maxX, maxY}
}

func mixIDs(hash int32, items []*Item) int32 {
	for _, item := range items {
		hash = hash*31 + int32(item.id)
	}
	return hash
}

func run(input *js.Object) interface{} {
	g := &generator{
		state: uint32(input.Get("seed").Int()),
		world: input.Get("world").Float(),
		salt:  input.Get("salt").Float(),
	}
	size, query := input.Get("size").Float(), input.Get("query").Float()
	inserts, removes := input.Get("inserts").Int(), input.Get("removes").Int()
	searches, collides := input.Get("searches").Int(), input.Get("collides").Int()
	rounds, detail := input.Get("rounds").Int(), input.Get("detail").Bool()

	tree := newRBush(input.Get("maxEntries").Int())
	var live []*Item
	var out []interface{}

	loads := input.Get("loads")
	for l := 0; l < loads.Length(); l++ {
		var items []*Item
		for i := loads.Index(l).Int(); i > 0; i-- {
			items = append(items, g.item(size))
		}
		for _, item := range items {
			live = append(live, item)
		}
		tree.load(items)
	}

	hits, collisions := 0, 0
	var hash int32
	for round := 0; round < rounds; round++ {
		for i := 0; i < inserts; i++ {
			item := g.item(size)
			live = append(live, item)
			tree.insert(item)
		}
		for i := 0; i < removes && len(live) > 0; i++ {
			index := int(math.Floor(g.next() * float64(len(live))))
			item := live[index]
			live[index] = live[len(live)-1]
			live = live[:len(live)-1]
			tree.remove(item)
		}
		for i := 0; i < searches; i++ {
			found := tree.search(g.window(query))
			hits += len(found)
			hash = mixIDs(hash, found)
		}
		for i := 0; i < collides; i++ {
			if tree.collides(g.window(query)) {
				collisions++
			}
		}
		if detail {
			out = append(out, []interface{}{hits, hash, collisions})
		}
	}

	all := tree.all()
	order := mixIDs(0, all)
	root := tree.data
	out = append(out, []interface{}{
		hits, hash, collisions, len(all), order, root.height, root.minX, root.minY, root.maxX, root.maxY,
	})
	if detail {
		out = appendNodes(out, root)
	}
	return out
}

// appendNodes adds a row per node in pre-order.
func appendNodes(out []interface{}, node *Node) []interface{} {
	out = append(out, []interface{}{
		node.height, node.leaf, node.count(), node.minX, node.minY, node.maxX, node.maxY,
	})
	for _, child := range node.nodes {
		out = appendNodes(out, child)
	}
	return out
}

func main() { js.Module.Get("exports").Set("run", run) }
