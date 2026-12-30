package element

import (
	"math"

	"matrix/excalidraw/src/geometry"
)

type axis func(*geometry.Point) *float64

func horizontal(p *geometry.Point) *float64 { return &p.X }
func vertical(p *geometry.Point) *float64   { return &p.Y }

func rescale(points []geometry.Point, size float64, normalize bool, coordinate axis) []geometry.Point {
	least, greatest := math.Inf(1), math.Inf(-1)
	for i := range points {
		value := *coordinate(&points[i])
		least, greatest = math.Min(least, value), math.Max(greatest, value)
	}
	scale := 1.0
	if extent := greatest - least; extent != 0 {
		scale = size / extent
	}
	nextLeast := math.Inf(1)
	scaled := make([]geometry.Point, len(points))
	for i, point := range points {
		value := *coordinate(&point) * scale
		if value < nextLeast {
			nextLeast = value
		}
		*coordinate(&point) = value
		scaled[i] = point
	}
	// Lines of two points stay where they are.
	if !normalize || len(scaled) == 2 {
		return scaled
	}
	translation := least - nextLeast
	for i := range scaled {
		*coordinate(&scaled[i]) += translation
	}
	return scaled
}

// RescaledPoints returns the points of the element for another size.
func (e *Element) RescaledPoints(width, height float64, normalize bool) []geometry.Point {
	return rescale(rescale(e.Points, height, normalize, vertical), width, normalize, horizontal)
}
