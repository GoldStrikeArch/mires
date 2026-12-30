package element

import (
	"math"

	"matrix/excalidraw/src/geometry"
)

// computed has what was computed for the last version of an element. The package keeps it in weak maps,
// which Go does not have.
type computed struct {
	bounds, unrotated cached[geometry.Bounds]
	shape             cached[shape]
}

type cached[T any] struct {
	version int // 0 while there is no value.
	value   T
}

func (c *cached[T]) get(e *Element, compute func() T) T {
	if c.version != e.Version {
		c.value = compute()
		c.version = e.Version
	}
	return c.value
}

// Bounds returns the box around the element (element/bounds.ts).
func (e *Element) Bounds() geometry.Bounds {
	return e.computed.bounds.get(e, func() geometry.Bounds { return e.calculateBounds(e.Angle) })
}

func (e *Element) unrotatedBounds() geometry.Bounds {
	if e.Angle == 0 {
		return e.Bounds()
	}
	return e.computed.unrotated.get(e, func() geometry.Bounds { return e.calculateBounds(0) })
}

func CommonBounds(elements []*Element) geometry.Bounds {
	if len(elements) == 0 {
		return geometry.Bounds{}
	}
	bounds := geometry.EmptyBounds
	for _, e := range elements {
		bounds = bounds.Union(e.Bounds())
	}
	return bounds
}

// Coords is getElementAbsoluteCoords: the box before rotation.
func (e *Element) Coords() geometry.Bounds {
	if e.HasPoints() {
		return geometry.BoundsOf(e.Points...).Translate(e.X, e.Y)
	}
	return geometry.Bounds{MinX: e.X, MinY: e.Y, MaxX: e.X + e.Width, MaxY: e.Y + e.Height}
}

// pivot returns the point that the element rotates around.
func (e *Element) pivot(coords geometry.Bounds) geometry.Point {
	if e.HasPoints() {
		return coords.Middle()
	}
	return geometry.Point{X: e.X + e.Width/2, Y: e.Y + e.Height/2}
}

func (e *Element) roughOptions() *roughOptions {
	maxSize, minSize := math.Max(e.Width, e.Height), math.Min(e.Width, e.Height)
	roughness := float64(e.Roughness)
	keeps := minSize >= 20 && maxSize >= 50 ||
		minSize >= 15 && e.Roundness != Sharp && e.Kind == Line ||
		maxSize >= 50
	if !keeps {
		// Small elements get less roughness.
		divisor := 2.0
		if maxSize < 10 {
			divisor = 3
		}
		roughness = math.Min(roughness/divisor, 2.5)
	}
	return &roughOptions{
		seed:             e.Seed,
		roughness:        roughness,
		multiStroke:      e.StrokeStyle == Solid,
		preserveVertices: e.Roughness < 2,
		fill:             e.Kind == Line && isLoop(e.Points) && e.BackgroundColor != "transparent",
		random:           &seededRandom{int32(e.Seed)},
	}
}

// curveBounds returns the bounds of the curves in a path.
func curveBounds(ops []pathOp, transform func(geometry.Point) geometry.Point) geometry.Bounds {
	var current geometry.Point
	bounds := geometry.EmptyBounds
	for _, op := range ops {
		switch op := op.(type) {
		case moveTo:
			current = op.point
		case curveTo:
			curve := geometry.Curve{
				Start:    transform(current),
				Control1: transform(op.control1),
				Control2: transform(op.control2),
				End:      transform(op.end),
			}
			current = op.end
			bounds = bounds.Union(curve.Bounds())
		}
	}
	return bounds
}

func (e *Element) linearBounds(pivot geometry.Point, angle float64) geometry.Bounds {
	options := e.roughOptions()
	var drawing []opSet
	switch {
	case e.Roundness != Sharp:
		drawing = options.curve(e.Points)
	case options.fill:
		drawing = options.polygon(e.Points)
	default:
		drawing = options.linearPath(e.Points)
	}
	position := e.Position()
	return curveBounds(outlineOps(drawing), func(point geometry.Point) geometry.Point {
		return position.Add(point).Rotate(pivot, angle)
	})
}

// ResizedCoords returns the box that the element would have with another size, without its rotation.
func (e *Element) ResizedCoords(width, height float64) geometry.Bounds {
	if !e.HasPoints() {
		return geometry.Bounds{MinX: e.X, MinY: e.Y, MaxX: e.X + width, MaxY: e.Y + height}
	}
	points := e.RescaledPoints(width, height, true)
	if e.Kind == Freedraw {
		return geometry.BoundsOf(points...).Translate(e.X, e.Y)
	}
	options := e.roughOptions()
	var drawing []opSet
	if e.Roundness == Sharp {
		drawing = options.linearPath(points)
	} else {
		drawing = options.curve(points)
	}
	identity := func(point geometry.Point) geometry.Point { return point }
	return curveBounds(outlineOps(drawing), identity).Translate(e.X, e.Y)
}

func (e *Element) calculateBounds(angle float64) geometry.Bounds {
	coords := e.Coords()
	pivot := e.pivot(coords)
	rotated := func(x, y float64) geometry.Point { return geometry.Point{X: x, Y: y}.Rotate(pivot, angle) }
	switch e.Kind {
	case Freedraw:
		relative := pivot.Sub(e.Position())
		points := make([]geometry.Point, len(e.Points))
		for i, point := range e.Points {
			points[i] = point.Rotate(relative, angle)
		}
		return geometry.BoundsOf(points...).Translate(e.X, e.Y)
	case Line, Arrow:
		return e.linearBounds(pivot, angle)
	case Diamond:
		return geometry.BoundsOf(
			rotated(pivot.X, coords.MinY),
			rotated(pivot.X, coords.MaxY),
			rotated(coords.MinX, pivot.Y),
			rotated(coords.MaxX, pivot.Y),
		)
	case Ellipse:
		w, h := (coords.MaxX-coords.MinX)/2, (coords.MaxY-coords.MinY)/2
		halfWidth := geometry.Hypot(w*math.Cos(angle), h*math.Sin(angle))
		halfHeight := geometry.Hypot(h*math.Cos(angle), w*math.Sin(angle))
		return geometry.Bounds{
			MinX: pivot.X - halfWidth, MinY: pivot.Y - halfHeight,
			MaxX: pivot.X + halfWidth, MaxY: pivot.Y + halfHeight,
		}
	default:
		return geometry.BoundsOf(
			rotated(coords.MinX, coords.MinY),
			rotated(coords.MinX, coords.MaxY),
			rotated(coords.MaxX, coords.MaxY),
			rotated(coords.MaxX, coords.MinY),
		)
	}
}
