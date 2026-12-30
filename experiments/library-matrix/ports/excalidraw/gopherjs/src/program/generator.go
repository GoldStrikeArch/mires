package program

import (
	"math"
	"strconv"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
)

var (
	backgroundColors = []string{"transparent", "#a5d8ff", "#ffec99", "#b2f2bb80", "#ffffff00"}
	strokeStyles     = []element.StrokeStyle{element.Solid, element.Dashed, element.Dotted}
	kinds            = []element.Kind{
		element.Rectangle, element.Rectangle, element.Diamond, element.Ellipse,
		element.Line, element.Line, element.Arrow, element.Freedraw,
	}
)

func roundnessOf(kind element.Kind) element.Roundness {
	if kind == element.Rectangle {
		return element.Adaptive
	}
	return element.Proportional
}

// generator makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes.
type generator struct {
	random  *mulberry32
	prefix  string
	spread  float64
	created int
}

// element draws its random numbers in this order, and the element takes its own seed last.
func (g *generator) element() *element.Element {
	random := g.random
	e := element.Element{Kind: pick(random, kinds), ID: g.prefix + strconv.Itoa(g.created)}
	g.created++
	e.X = random.next() * g.spread
	e.Y = random.next() * g.spread
	if random.isOneIn(3) {
		e.Angle = random.next() * math.Pi * 2
	}
	e.BackgroundColor = pick(random, backgroundColors)
	e.StrokeWidth = 1 + random.below(3)
	e.StrokeStyle = pick(random, strokeStyles)
	e.Roughness = random.below(3)
	if random.isOneIn(2) {
		e.Roundness = roundnessOf(e.Kind)
	}
	switch e.Kind {
	case element.Line:
		if random.isOneIn(2) {
			e.Points = g.path(3+random.below(4), 160, true)
		} else {
			e.Points = g.path(2+random.below(4), 160, false)
		}
	case element.Arrow:
		e.Points = g.path(2+random.below(3), 240, false)
	case element.Freedraw:
		count := 8 + random.below(24)
		e.Points = g.path(count, 24, random.isOneIn(2))
	}
	if e.HasPoints() {
		e.Width, e.Height = element.SizeOf(e.Points)
	} else {
		e.Width = 10 + random.next()*190
		e.Height = 10 + random.next()*190
	}
	return element.New(e)
}

func (g *generator) path(count int, reach float64, isClosed bool) []geometry.Point {
	points := []geometry.Point{{}}
	for i := 1; i < count; i++ {
		step := geometry.Point{X: (g.random.next() - 0.5) * reach, Y: (g.random.next() - 0.5) * reach}
		points = append(points, points[i-1].Add(step))
	}
	if isClosed {
		points = append(points, geometry.Point{})
	}
	return points
}
