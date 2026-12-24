// simulation.js of d3-force 3.0.1, without its timer and events: alpha, the named forces in
// insertion order, and tick.

package main

type namedForce struct {
	name  string
	force Force
}

// Simulation is forceSimulation(nodes).alphaDecay(alphaDecay).velocityDecay(velocityDecay).
type Simulation struct {
	nodes                                         []*Node
	alpha, alphaTarget, alphaDecay, velocityDecay float64
	forces                                        []*namedForce
	random                                        *Lcg
}

func simulation(nodes []*Node, alphaDecay, velocityDecay float64) *Simulation {
	for i, node := range nodes {
		node.index = i
		if node.vx != node.vx || node.vy != node.vy {
			node.vx = 0
			node.vy = 0
		}
	}
	return &Simulation{nodes: nodes, alpha: 1, alphaDecay: alphaDecay, velocityDecay: 1 - velocityDecay, random: &Lcg{s: 1}}
}

func (s *Simulation) force(name string, force Force) {
	force.initialize(s.nodes, s.random)
	s.forces = append(s.forces, &namedForce{name, force})
}

func (s *Simulation) tick(iterations int) {
	for k := 0; k < iterations; k++ {
		s.alpha += (s.alphaTarget - s.alpha) * s.alphaDecay
		for _, named := range s.forces {
			named.force.apply(s.alpha)
		}
		s.integrate()
	}
}

// integrate is the second half of tick. It is a function of its own because the interface calls
// make GopherJS compile tick as a resumable function.
func (s *Simulation) integrate() {
	velocityDecay := s.velocityDecay
	for _, node := range s.nodes {
		node.vx *= velocityDecay
		node.x += node.vx
		node.vy *= velocityDecay
		node.y += node.vy
	}
}
