package element

import (
	"math"
	"slices"

	"matrix/excalidraw/src/geometry"
)

// IsHit tells whether a point is on or in the element (element/collision.ts and element/distance.ts).
func (e *Element) IsHit(point geometry.Point, threshold float64) bool {
	// The box rules out almost every element before the exact test.
	box := e.unrotatedBounds()
	margin := geometry.Bounds{
		MinX: box.MinX - threshold, MinY: box.MinY - threshold,
		MaxX: box.MaxX + threshold, MaxY: box.MaxY + threshold,
	}
	return margin.Contains(point.Rotate(box.Center(), -e.Angle)) &&
		(e.testsInside() && e.isInside(point) || e.distance(point) <= threshold)
}

// testsInside tells whether the element is filled, so that a hit inside counts.
func (e *Element) testsInside() bool {
	return e.Kind != Arrow && !e.isTransparent() && (!e.HasPoints() || isLoop(e.Points))
}

// isInside counts how often a ray from the point crosses the outline: an odd number means inside.
func (e *Element) isInside(point geometry.Point) bool {
	if e.HasPoints() && !isLoop(e.Points) {
		return false
	}
	bounds := e.Bounds()
	if !bounds.Contains(point) {
		return false
	}
	center := bounds.Middle()
	direction := point.Sub(center)
	// 0.1 * 0.1 in doubles; Go would compute the constant exactly.
	if direction.MagnitudeSquared() < 0.010000000000000002 {
		direction = geometry.Point{X: 0, Y: 1}
	}
	away := direction.Normalize().Scale(math.Max(e.Width, e.Height) * 2).Add(center)
	hits := e.intersections(geometry.Segment{Start: point, End: away})
	distinct := 0
	for i, hit := range hits {
		if slices.IndexFunc(hits, hit.IsNear) == i {
			distinct++
		}
	}
	return distinct%2 == 1
}

func (e *Element) oval() geometry.Oval {
	return geometry.Oval{Center: e.Bounds().Center(), HalfWidth: e.Width / 2, HalfHeight: e.Height / 2}
}

// distance goes from the point to the outline. A box stays unrotated and the point turns the other way.
func (e *Element) distance(point geometry.Point) float64 {
	if e.HasPoints() {
		return e.shape().distance(point)
	}
	unrotated := point.Rotate(e.Bounds().Center(), -e.Angle)
	if e.Kind == Ellipse {
		return e.oval().Distance(unrotated)
	}
	return e.shape().distance(unrotated)
}

func (s shape) distance(point geometry.Point) float64 {
	least := math.Inf(1)
	for _, line := range s.lines {
		least = math.Min(least, line.Distance(point))
	}
	for _, curve := range s.curves {
		least = math.Min(least, curve.Distance(point))
	}
	return least
}

func (e *Element) intersections(segment geometry.Segment) []geometry.Point {
	bounds := e.Bounds()
	if !segment.Bounds().Intersects(bounds) {
		return nil
	}
	if e.HasPoints() {
		return e.shape().intersections(segment)
	}
	center := bounds.Center()
	unrotated := geometry.Segment{
		Start: segment.Start.Rotate(center, -e.Angle),
		End:   segment.End.Rotate(center, -e.Angle),
	}
	var hits []geometry.Point
	if e.Kind == Ellipse {
		hits = e.oval().Intersections(unrotated)
	} else {
		hits = e.shape().intersections(unrotated)
	}
	rotated := make([]geometry.Point, len(hits))
	for i, hit := range hits {
		rotated[i] = hit.Rotate(center, e.Angle)
	}
	return rotated
}

func (s shape) intersections(segment geometry.Segment) []geometry.Point {
	bounds := segment.Bounds()
	var hits []geometry.Point
	for _, line := range s.lines {
		if hit, ok := line.Intersection(segment); ok {
			hits = append(hits, hit)
		}
	}
	for _, curve := range s.curves {
		// The bounds are the cheap check.
		if curve.Bounds().Intersects(bounds) {
			if hit, ok := curve.Intersection(segment); ok {
				hits = append(hits, hit)
			}
		}
	}
	return hits
}
