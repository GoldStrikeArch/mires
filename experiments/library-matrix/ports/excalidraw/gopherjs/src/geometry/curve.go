package geometry

import "math"

// Curve is a cubic Bézier curve.
type Curve struct{ Start, Control1, Control2, End Point }

func blend(t, a, b, c, d float64) float64 {
	return math.Pow(1-t, 3)*a + 3*math.Pow(1-t, 2)*t*b + 3*(1-t)*math.Pow(t, 2)*c + math.Pow(t, 3)*d
}

func isUnit(t float64) bool { return t >= 0 && t <= 1 }

func (c Curve) Bounds() Bounds {
	minX, maxX := curveRange(c.Start.X, c.Control1.X, c.Control2.X, c.End.X)
	minY, maxY := curveRange(c.Start.Y, c.Control1.Y, c.Control2.Y, c.End.Y)
	return Bounds{minX, minY, maxX, maxY}
}

func (c Curve) Distance(p Point) float64 { return p.Distance(c.closestPoint(p)) }

// Intersection returns the first point that the search finds, if any.
func (c Curve) Intersection(segment Segment) (Point, bool) {
	difference := func(t, s float64) Point {
		return c.at(t).Sub(segment.Start.Add(segment.End.Sub(segment.Start).Scale(s)))
	}
	for _, guess := range []float64{0.5, 0.2, 0.8} {
		if t, s, ok := solve(difference, guess, 0); ok && isUnit(t) && isUnit(s) {
			return c.at(t), true
		}
	}
	return Point{}, false
}

func (c Curve) at(t float64) Point {
	return Point{
		blend(t, c.Start.X, c.Control1.X, c.Control2.X, c.End.X),
		blend(t, c.Start.Y, c.Control1.Y, c.Control2.Y, c.End.Y),
	}
}

func (c Curve) closestPoint(p Point) Point {
	const tolerance = 1e-3
	const maxSteps = 30
	distanceAt := func(t float64) float64 { return p.Distance(c.at(t)) }

	closest, least := 0, math.Inf(1)
	for step := 0; step < maxSteps; step++ {
		if distance := distanceAt(float64(step) / maxSteps); distance < least {
			closest, least = step, distance
		}
	}
	// A binary search for the minimum between the neighbors of the closest step.
	low := math.Max(float64(closest-1)/maxSteps, 0)
	high := math.Min(float64(closest+1)/maxSteps, 1)
	middle := low
	for high-low > tolerance {
		middle = (high + low) / 2
		if distanceAt(middle-tolerance) < distanceAt(middle+tolerance) {
			high = middle
		} else {
			low = middle
		}
	}
	return c.at(middle)
}

// gradient returns the partial derivatives of f, by central differences.
func gradient(f func(t, s float64) float64, t, s float64) (float64, float64) {
	const delta = 1e-6
	return (f(t+delta, s) - f(t-delta, s)) / (2 * delta), (f(t, s+delta) - f(t, s-delta)) / (2 * delta)
}

// solve is Newton's method for a zero of f near (t, s).
func solve(f func(t, s float64) Point, t, s float64) (float64, float64, bool) {
	for step := 0; step < 10; step++ {
		value := f(t, s)
		xt, xs := gradient(func(t, s float64) float64 { return f(t, s).X }, t, s)
		yt, ys := gradient(func(t, s float64) float64 { return f(t, s).Y }, t, s)
		determinant := xt*ys - xs*yt
		if determinant == 0 {
			return 0, 0, false
		}
		t += ys/determinant*-value.X + -xs/determinant*-value.Y
		s += -yt/determinant*-value.X + xt/determinant*-value.Y
		if next := f(t, s); math.Max(math.Abs(next.X), math.Abs(next.Y)) < 1e-3 {
			return t, s, true
		}
	}
	return 0, 0, false
}

// extremes returns the values of one coordinate at its turning points.
func extremes(p0, p1, p2, p3 float64) []float64 {
	i, j, k := p1-p0, p2-p1, p3-p2
	a := 3*i - 6*j + 3*k
	b := 6*j - 6*i
	c := 3 * i
	discriminant := b*b - 4*a*c
	var turningPoints []float64
	if discriminant >= 0 {
		if a == 0 {
			turningPoints = []float64{-c / b}
		} else {
			root := math.Sqrt(discriminant)
			turningPoints = []float64{(-b + root) / (2 * a), (-b - root) / (2 * a)}
		}
	}
	var values []float64
	for _, t := range turningPoints {
		if isUnit(t) {
			values = append(values, blend(t, p0, p1, p2, p3))
		}
	}
	return values
}

func curveRange(p0, p1, p2, p3 float64) (low, high float64) {
	low, high = math.Min(p0, p3), math.Max(p0, p3)
	for _, value := range extremes(p0, p1, p2, p3) {
		low, high = math.Min(low, value), math.Max(high, value)
	}
	return low, high
}
