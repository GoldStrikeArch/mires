// Entry of the GopherJS port: the seeded program of libraries/d3-force/reference.mjs. The input is
// read through *js.Object.

package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

func run(input *js.Object) []interface{} {
	num := func(key string) float64 { return input.Get(key).Float() }
	next := &Mulberry32{state: uint32(input.Get("seed").Int())}
	count := input.Get("nodes").Int()
	coincident := input.Get("coincident").Int()
	world, salt := num("world"), num("salt")
	nodes := make([]*Node, 0, count)
	for i := 0; i < count; i++ {
		x := next.next()*world + salt
		y := next.next()*world + salt
		if coincident > 0 && i%coincident == 1 {
			x, y = nodes[i-1].x, nodes[i-1].y
		}
		nodes = append(nodes, &Node{x: x, y: y, vx: math.NaN(), vy: math.NaN()})
	}
	linkCount := input.Get("links").Int()
	var links []*LinkIds
	if count > 0 {
		for i := 0; i < linkCount; i++ {
			source := next.int(count)
			target := next.int(count)
			links = append(links, &LinkIds{source, target})
		}
	}

	sim := simulation(nodes, num("alphaDecay"), num("velocityDecay"))
	distanceMax := num("distanceMax")
	if !(distanceMax > 0) {
		distanceMax = math.Inf(1)
	}
	sim.force("charge", manyBody(num("charge"), num("theta"), distanceMax))
	if linkCount > 0 {
		sim.force("link", &Link{ids: links, distance: num("distance"), iterations: input.Get("linkIterations").Int()})
	}
	if radius := num("radius"); radius > 0 {
		sim.force("collide", &Collide{radius: radius, strength: 1, iterations: input.Get("collideIterations").Int()})
	}
	if gravity := num("gravity"); gravity > 0 {
		sim.force("x", &PositionX{x: salt, strength: gravity})
		sim.force("y", &PositionY{y: salt, strength: gravity})
	}
	if input.Get("center").Bool() {
		sim.force("center", &Center{x: salt, y: salt, strength: 1})
	}
	sim.tick(input.Get("ticks").Int())

	out := make([]interface{}, 0, 1+4*count)
	out = append(out, sim.alpha)
	for _, node := range nodes {
		out = append(out, node.x, node.y, node.vx, node.vy)
	}
	return out
}

func main() { js.Module.Get("exports").Set("run", run) }
