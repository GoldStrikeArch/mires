// Package gesture has what a pointer does to the selected elements: element/dragElements.ts without
// snapping, and element/resizeElements.ts.
package gesture

import (
	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/scene"
)

// Handle is one of the eight handles around a selection.
type Handle int

const (
	N Handle = iota
	S
	E
	W
	NE
	NW
	SE
	SW
)

var Handles = []Handle{N, S, E, W, NE, NW, SE, SW}

func (h Handle) movesEast() bool    { return h == E || h == NE || h == SE }
func (h Handle) movesWest() bool    { return h == W || h == NW || h == SW }
func (h Handle) movesNorth() bool   { return h == N || h == NE || h == NW }
func (h Handle) movesSouth() bool   { return h == S || h == SE || h == SW }
func (h Handle) isHorizontal() bool { return h.movesEast() || h.movesWest() }
func (h Handle) isVertical() bool   { return h.movesNorth() || h.movesSouth() }
func (h Handle) isCorner() bool     { return h.isHorizontal() && h.isVertical() }

// Modifiers are the modifier keys.
type Modifiers struct{ DiscreteAngle, FromCenter, KeepRatio bool }

// target is an element, and what it was when the gesture began.
type target struct{ latest, original *element.Element }

func targetsOf(elements []*element.Element, originals *element.Map) []target {
	var targets []target
	for _, e := range elements {
		if original, ok := originals.Get(e.ID); ok {
			targets = append(targets, target{e, original})
		}
	}
	return targets
}

func originalBounds(targets []target) geometry.Bounds {
	originals := make([]*element.Element, len(targets))
	for i, target := range targets {
		originals[i] = target.original
	}
	return element.CommonBounds(originals)
}

// Drag moves the elements by an offset from where the gesture found them. A grid size of 0 is no grid.
func Drag(s *scene.Scene, elements []*element.Element, originals *element.Map, offset geometry.Point, gridSize float64) {
	toGrid := func(value float64) float64 {
		if gridSize == 0 {
			return value
		}
		return geometry.Round(value/gridSize) * gridSize
	}
	targets := targetsOf(elements, originals)
	bounds := originalBounds(targets)
	dx := toGrid(bounds.MinX+offset.X) - bounds.MinX
	dy := toGrid(bounds.MinY+offset.Y) - bounds.MinY
	for _, target := range targets {
		x, y := target.original.X+dx, target.original.Y+dy
		s.Mutate(target.latest, &element.Update{X: &x, Y: &y})
	}
}
