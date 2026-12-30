package element

import (
	"math"

	"matrix/excalidraw/src/geometry"
)

const (
	proportionalRadius = 0.25
	adaptiveRadius     = 32
)

// shape is an element as line segments and curves, for hit tests: element/utils.ts and the collision part
// of element/shape.ts. Boxes are in their unrotated position, and elements with points in their rotated
// one.
type shape struct {
	lines  []geometry.Segment
	curves []geometry.Curve
}

// shape returns the outline, computed once for each version. An ellipse has none.
func (e *Element) shape() shape {
	return e.computed.shape.get(e, func() shape {
		switch e.Kind {
		case Line, Arrow, Freedraw:
			return e.pathShape()
		case Diamond:
			return e.diamondShape()
		case Rectangle, Selection:
			return e.rectangleShape()
		default:
			return shape{}
		}
	})
}

// isLoop tells whether the first and the last point are close enough to close the path.
func isLoop(points []geometry.Point) bool {
	return len(points) >= 3 && points[0].Distance(points[len(points)-1]) <= 8
}

func distanceSquared(a, b geometry.Point) float64 { return math.Pow(a.X-b.X, 2) + math.Pow(a.Y-b.Y, 2) }

func distanceToSegmentSquared(p, v, w geometry.Point) float64 {
	length := distanceSquared(v, w)
	if length == 0 {
		return distanceSquared(p, v)
	}
	t := ((p.X-v.X)*(w.X-v.X) + (p.Y-v.Y)*(w.Y-v.Y)) / length
	return distanceSquared(p, v.Add(w.Sub(v).Scale(math.Max(0, math.Min(1, t)))))
}

// simplify is Ramer–Douglas–Peucker, from points-on-curve.
func simplify(points []geometry.Point, epsilon float64) []geometry.Point {
	kept := []geometry.Point{points[0]}
	var visit func(start, end int)
	visit = func(start, end int) {
		first, last := points[start], points[end-1]
		most, farthest := 0.0, 1
		for i := start + 1; i < end-1; i++ {
			if distance := distanceToSegmentSquared(points[i], first, last); distance > most {
				most, farthest = distance, i
			}
		}
		if math.Sqrt(most) > epsilon {
			visit(start, farthest+1)
			visit(farthest, end)
		} else {
			kept = append(kept, last)
		}
	}
	visit(0, len(points))
	return kept
}

func (e *Element) cornerRadius(size float64) float64 {
	switch {
	case e.Roundness == Sharp:
		return 0
	case e.Roundness == Adaptive && size > adaptiveRadius/proportionalRadius:
		return adaptiveRadius
	default:
		return size * proportionalRadius
	}
}

// collisionOps returns the path of an element with points, rotated but still relative to its position.
func (e *Element) collisionOps() []pathOp {
	position := e.Position()
	placed := make([]geometry.Point, len(e.Points))
	for i, point := range e.Points {
		placed[i] = position.Add(point)
	}
	center := geometry.BoundsOf(placed...).Center()
	rotate := func(point geometry.Point) geometry.Point {
		return position.Add(point).Rotate(center, e.Angle).Sub(position)
	}
	var ops []pathOp
	switch {
	case e.Kind == Freedraw:
		ops = e.smoothOps(simplify(e.Points, 0.75))
	case e.Roundness != Sharp:
		ops = e.smoothOps(e.Points)
	default:
		for i, point := range e.Points {
			if i == 0 {
				ops = append(ops, moveTo{point})
			} else {
				ops = append(ops, lineTo{point})
			}
		}
	}
	rotated := make([]pathOp, len(ops))
	for i, op := range ops {
		rotated[i] = op.transform(rotate)
	}
	return rotated
}

func (e *Element) smoothOps(points []geometry.Point) []pathOp {
	options := roughOptions{
		seed:             e.Seed,
		preserveVertices: true,
		random:           &seededRandom{int32(e.Seed)},
	}
	ops := outlineOps(options.curve(points))
	if len(ops) > len(e.Points) {
		ops = ops[:len(e.Points)]
	}
	return ops
}

func (e *Element) pathShape() shape {
	position := e.Position()
	var s shape
	var previous geometry.Point
	for _, op := range e.collisionOps() {
		switch op := op.(type) {
		case moveTo:
			previous = op.point
		case lineTo:
			s.lines = append(s.lines, geometry.Segment{Start: position.Add(previous), End: position.Add(op.point)})
			previous = op.point
		case curveTo:
			s.curves = append(s.curves, geometry.Curve{
				Start:    position.Add(previous),
				Control1: position.Add(op.control1),
				Control2: position.Add(op.control2),
				End:      position.Add(op.end),
			})
			previous = op.end
		}
	}
	return s
}

// withSides adds the sides that join four corner curves, which are in order around the shape.
func withSides(a, b, c, d geometry.Curve) shape {
	return shape{
		lines: []geometry.Segment{
			{Start: a.End, End: b.Start},
			{Start: b.End, End: c.Start},
			{Start: c.End, End: d.Start},
			{Start: d.End, End: a.Start},
		},
		curves: []geometry.Curve{a, b, c, d},
	}
}

func (e *Element) rectangleShape() shape {
	radius := e.cornerRadius(math.Min(e.Width, e.Height))
	if radius == 0 {
		radius = 0.01
	}
	left, top, right, bottom := e.X, e.Y, e.X+e.Width, e.Y+e.Height
	// From one end of a corner two thirds of the way to its vertex.
	corner := func(start, vertex, end geometry.Point) geometry.Curve {
		towards := func(p geometry.Point) geometry.Point {
			return geometry.Point{X: p.X + 2.0/3*(vertex.X-p.X), Y: p.Y + 2.0/3*(vertex.Y-p.Y)}
		}
		return geometry.Curve{Start: start, Control1: towards(start), Control2: towards(end), End: end}
	}
	at := func(x, y float64) geometry.Point { return geometry.Point{X: x, Y: y} }
	return withSides(
		corner(at(left, top+radius), at(left, top), at(left+radius, top)),
		corner(at(right-radius, top), at(right, top), at(right, top+radius)),
		corner(at(right, bottom-radius), at(right, bottom), at(right-radius, bottom)),
		corner(at(left+radius, bottom), at(left, bottom), at(left, bottom-radius)),
	)
}

func (e *Element) diamondShape() shape {
	// One more, because roughjs could not draw a 0.
	topX := math.Floor(e.Width/2) + 1
	rightY := math.Floor(e.Height/2) + 1
	radius := func(side float64) float64 {
		if e.Roundness == Sharp {
			return side * 0.01
		}
		return e.cornerRadius(math.Abs(side))
	}
	vertical, horizontal := radius(topX), radius(rightY)
	corner := func(vertex, from, to geometry.Point) geometry.Curve {
		return geometry.Curve{Start: vertex.Add(from), Control1: vertex, Control2: vertex, End: vertex.Add(to)}
	}
	at := func(x, y float64) geometry.Point { return geometry.Point{X: x, Y: y} }
	return withSides(
		corner(at(e.X+e.Width, e.Y+rightY), at(-vertical, -horizontal), at(-vertical, horizontal)),
		corner(at(e.X+topX, e.Y+e.Height), at(vertical, -horizontal), at(-vertical, -horizontal)),
		corner(at(e.X, e.Y+rightY), at(vertical, horizontal), at(vertical, -horizontal)),
		corner(at(e.X+topX, e.Y), at(-vertical, horizontal), at(vertical, horizontal)),
	)
}
