package geometry

import "math"

type Segment struct{ Start, End Point }

func (s Segment) Bounds() Bounds {
	return Bounds{
		math.Min(s.Start.X, s.End.X), math.Min(s.Start.Y, s.End.Y),
		math.Max(s.Start.X, s.End.X), math.Max(s.Start.Y, s.End.Y),
	}
}

func (s Segment) Distance(p Point) float64 {
	direction := s.End.Sub(s.Start)
	along := -1.0
	if lengthSquared := direction.MagnitudeSquared(); lengthSquared != 0 {
		along = p.Sub(s.Start).Dot(direction) / lengthSquared
	}
	nearest := s.Start
	if along > 1 {
		nearest = s.End
	} else if along >= 0 {
		nearest = s.Start.Add(direction.Scale(along))
	}
	return math.Sqrt(p.Sub(nearest).MagnitudeSquared())
}

func (s Segment) Intersection(t Segment) (Point, bool) {
	point, ok := s.lineIntersection(t)
	return point, ok && t.passes(point) && s.passes(point)
}

func (s Segment) passes(p Point) bool { return s.Distance(p) < precision }

// lineIntersection returns where the infinite lines through two segments meet.
func (s Segment) lineIntersection(t Segment) (Point, bool) {
	a1, b1 := s.End.Y-s.Start.Y, s.Start.X-s.End.X
	a2, b2 := t.End.Y-t.Start.Y, t.Start.X-t.End.X
	d := a1*b2 - a2*b1
	if d == 0 {
		return Point{}, false
	}
	c1 := a1*s.Start.X + b1*s.Start.Y
	c2 := a2*t.Start.X + b2*t.Start.Y
	return Point{(c1*b2 - c2*b1) / d, (a1*c2 - a2*c1) / d}, true
}
