package geometry

import "math"

// Oval is an ellipse.
type Oval struct {
	Center                Point
	HalfWidth, HalfHeight float64
}

func (o Oval) Distance(p Point) float64 {
	a, b := o.HalfWidth, o.HalfHeight
	translated := p.Add(o.Center.Scale(-1))
	px, py := math.Abs(translated.X), math.Abs(translated.Y)
	tx, ty := 0.707, 0.707
	for step := 0; step < 3; step++ {
		ex := (a*a - b*b) * math.Pow(tx, 3) / a
		ey := (b*b - a*a) * math.Pow(ty, 3) / b
		r := Hypot(b*ty-ey, a*tx-ex)
		qx, qy := px-ex, py-ey
		q := Hypot(qy, qx)
		x := math.Min(1, math.Max(0, (qx*r/q+ex)/a))
		y := math.Min(1, math.Max(0, (qy*r/q+ey)/b))
		t := Hypot(y, x)
		tx, ty = x/t, y/t
	}
	return translated.Distance(Point{a * tx * Sign(translated.X), b * ty * Sign(translated.Y)})
}

func (o Oval) Intersections(segment Segment) []Point {
	direction := segment.End.Sub(segment.Start)
	offset := segment.Start.Sub(o.Center)
	scaled := func(v Point) Point {
		return Point{v.X / (o.HalfWidth * o.HalfWidth), v.Y / (o.HalfHeight * o.HalfHeight)}
	}
	a := direction.Dot(scaled(direction))
	b := direction.Dot(scaled(offset))
	c := offset.Dot(scaled(offset)) - 1
	d := b*b - a*c
	var hits []float64
	if d > 0 {
		hits = []float64{(-b - math.Sqrt(d)) / a, (-b + math.Sqrt(d)) / a}
	} else if d == 0 {
		hits = []float64{-b / a}
	}
	var points []Point
	for _, t := range hits {
		if t >= 0 && t <= 1 {
			points = append(points, segment.Start.Add(direction.Scale(t)))
		}
	}
	return points
}
