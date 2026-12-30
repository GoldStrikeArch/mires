package geometry

import "math"

// Bounds is an axis-aligned box.
type Bounds struct{ MinX, MinY, MaxX, MaxY float64 }

// EmptyBounds contains nothing; extending it by a point gives the point.
var EmptyBounds = Bounds{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)}

func BoundsOf(points ...Point) Bounds {
	bounds := EmptyBounds
	for _, point := range points {
		bounds = bounds.Extend(point)
	}
	return bounds
}

func (b Bounds) Width() float64     { return b.MaxX - b.MinX }
func (b Bounds) Height() float64    { return b.MaxY - b.MinY }
func (b Bounds) TopLeft() Point     { return Point{b.MinX, b.MinY} }
func (b Bounds) BottomRight() Point { return Point{b.MaxX, b.MaxY} }

// Center is the center as the package computes it from bounds.
func (b Bounds) Center() Point { return Point{b.MinX + b.Width()/2, b.MinY + b.Height()/2} }

// Middle is the center of two corners, which rounds differently.
func (b Bounds) Middle() Point { return b.TopLeft().Center(b.BottomRight()) }

func (b Bounds) Extend(p Point) Bounds {
	return Bounds{
		math.Min(b.MinX, p.X), math.Min(b.MinY, p.Y),
		math.Max(b.MaxX, p.X), math.Max(b.MaxY, p.Y),
	}
}

func (b Bounds) Union(c Bounds) Bounds {
	return Bounds{
		math.Min(b.MinX, c.MinX), math.Min(b.MinY, c.MinY),
		math.Max(b.MaxX, c.MaxX), math.Max(b.MaxY, c.MaxY),
	}
}

func (b Bounds) Translate(x, y float64) Bounds {
	return Bounds{b.MinX + x, b.MinY + y, b.MaxX + x, b.MaxY + y}
}

func (b Bounds) Contains(p Point) bool {
	return p.X <= b.MaxX && p.X >= b.MinX && p.Y <= b.MaxY && p.Y >= b.MinY
}

func (b Bounds) Intersects(c Bounds) bool {
	return b.MinX < c.MaxX && b.MaxX > c.MinX && b.MinY < c.MaxY && b.MaxY > c.MinY
}
