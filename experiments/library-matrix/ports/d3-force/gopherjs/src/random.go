// The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32. They are
// structs with a method rather than closures, which GopherJS would call as resumable functions.

package main

import "math"

// Lcg is lcg.js; every force of a simulation shares one.
type Lcg struct{ s float64 }

func (l *Lcg) next() float64 {
	l.s = math.Mod(1664525*l.s+1013904223, 4294967296)
	return l.s / 4294967296
}

func jiggle(random *Lcg) float64 { return (random.next() - 0.5) * 1e-6 }

// Mulberry32 is the generator of the input program.
type Mulberry32 struct{ state uint32 }

func (m *Mulberry32) next() float64 {
	m.state += 0x6d2b79f5
	t := m.state
	t = (t ^ t>>15) * (1 | t)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (m *Mulberry32) int(n int) int { return int(math.Floor(m.next() * float64(n))) }
