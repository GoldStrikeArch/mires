// Package geometry has the points, boxes, segments, curves and ellipses of @excalidraw/math.
package geometry

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

const precision = 10e-5

var platform = js.Global.Get("Math")

// Hypot is that of the platform; math.Hypot rounds differently.
func Hypot(x, y float64) float64 { return platform.Call("hypot", x, y).Float() }

// Round rounds a half up; math.Round rounds it away from zero.
func Round(x float64) float64 { return platform.Call("round", x).Float() }

// Sign returns 1, -1 or 0.
func Sign(x float64) float64 {
	switch {
	case x > 0:
		return 1
	case x < 0:
		return -1
	default:
		return x
	}
}

// Point is a point, or a vector between two points.
type Point struct{ X, Y float64 }

func (p Point) Add(q Point) Point          { return Point{p.X + q.X, p.Y + q.Y} }
func (p Point) Sub(q Point) Point          { return Point{p.X - q.X, p.Y - q.Y} }
func (p Point) Scale(factor float64) Point { return Point{p.X * factor, p.Y * factor} }
func (p Point) Dot(q Point) float64        { return p.X*q.X + p.Y*q.Y }
func (p Point) MagnitudeSquared() float64  { return p.Dot(p) }
func (p Point) Center(q Point) Point       { return Point{(p.X + q.X) / 2, (p.Y + q.Y) / 2} }
func (p Point) Distance(q Point) float64   { return Hypot(q.X-p.X, q.Y-p.Y) }

func (p Point) IsNear(q Point) bool {
	return math.Abs(p.X-q.X) < precision && math.Abs(p.Y-q.Y) < precision
}

func (p Point) Normalize() Point {
	magnitude := math.Sqrt(p.MagnitudeSquared())
	if magnitude == 0 {
		return Point{}
	}
	return Point{p.X / magnitude, p.Y / magnitude}
}

func (p Point) Rotate(center Point, angle float64) Point {
	dx, dy := p.X-center.X, p.Y-center.Y
	return Point{
		dx*math.Cos(angle) - dy*math.Sin(angle) + center.X,
		dx*math.Sin(angle) + dy*math.Cos(angle) + center.Y,
	}
}

func NormalizeAngle(angle float64) float64 {
	const fullTurn = 2 * math.Pi
	if angle < 0 {
		return math.Mod(angle, fullTurn) + fullTurn
	}
	return math.Mod(angle, fullTurn)
}
