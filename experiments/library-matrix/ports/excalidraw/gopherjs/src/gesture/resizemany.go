package gesture

import (
	"math"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/scene"
)

// Resize resizes one element, or a whole selection.
func Resize(
	s *scene.Scene, elements []*element.Element, originals *element.Map, handle Handle, pointer geometry.Point, modifiers Modifiers,
) {
	targets := targetsOf(elements, originals)
	if len(elements) != 1 {
		resizeMany(s, targets, handle, pointer, modifiers)
	} else if len(targets) == 1 {
		resizeOne(s, targets[0], handle, pointer, modifiers)
	}
}

func resizeMany(s *scene.Scene, targets []target, handle Handle, pointer geometry.Point, modifiers Modifiers) {
	bounds := originalBounds(targets)
	fixed := fixedPoint(bounds, handle, modifiers)
	nextWidth, nextHeight := selectionSize(bounds, handle, pointer, fixed, modifiers)
	if nextWidth == 0 || nextHeight == 0 {
		return
	}
	ratio := bounds.Width() / bounds.Height()
	if modifiers.KeepRatio && math.Abs(nextWidth/nextHeight-ratio) > 0.001 {
		nextWidth = nextHeight * ratio
	}
	scaleX, scaleY := math.Abs(nextWidth)/bounds.Width(), math.Abs(nextHeight)/bounds.Height()
	switch {
	case modifiers.KeepRatio || keepsRatio(targets):
		scale := scaleY
		if handle.isCorner() {
			scale = math.Max(scaleX, scaleY)
		} else if handle.isHorizontal() {
			scale = scaleX
		}
		scaleX, scaleY = scale, scale
	case !handle.isHorizontal():
		scaleX = 1
	case !handle.isVertical():
		scaleY = 1
	}
	flipX := handle.movesEast() && pointer.X < fixed.X || handle.movesWest() && pointer.X > fixed.X
	flipY := handle.movesSouth() && pointer.Y < fixed.Y || handle.movesNorth() && pointer.Y > fixed.Y
	factorX, factorY := 1.0, 1.0
	if flipX {
		factorX = -1
	}
	if flipY {
		factorY = -1
	}
	updates := make([]*element.Update, len(targets))
	for i, target := range targets {
		original := target.original
		width, height := original.Width*scaleX, original.Height*scaleY
		var points []geometry.Point
		shiftX, shiftY := 0.0, 0.0
		if original.HasPoints() {
			points = original.RescaledPoints(width*factorX, height*factorY, false)
		} else {
			// A box has its position at the other corner once it is mirrored.
			if flipX {
				shiftX = width
			}
			if flipY {
				shiftY = height
			}
		}
		x := fixed.X + factorX*((original.X-fixed.X)*scaleX+shiftX)
		y := fixed.Y + factorY*((original.Y-fixed.Y)*scaleY+shiftY)
		angle := geometry.NormalizeAngle(original.Angle * factorX * factorY)
		updates[i] = &element.Update{X: &x, Y: &y, Width: &width, Height: &height, Angle: &angle, Points: points}
	}
	for i, target := range targets {
		s.Mutate(target.latest, updates[i])
	}
	s.TriggerUpdate()
}

// fixedPoint returns the point on the other side of the selection, which does not move.
func fixedPoint(bounds geometry.Bounds, handle Handle, modifiers Modifiers) geometry.Point {
	if modifiers.FromCenter {
		return bounds.Middle()
	}
	fixed := bounds.Center()
	if handle.movesEast() {
		fixed.X = bounds.MinX
	} else if handle.movesWest() {
		fixed.X = bounds.MaxX
	}
	if handle.movesSouth() {
		fixed.Y = bounds.MinY
	} else if handle.movesNorth() {
		fixed.Y = bounds.MaxY
	}
	return fixed
}

// selectionSize returns the size of the whole selection under the pointer.
func selectionSize(
	bounds geometry.Bounds, handle Handle, pointer, fixed geometry.Point, modifiers Modifiers,
) (width, height float64) {
	factor := 1.0
	if modifiers.FromCenter {
		factor = 2
	}
	reach := pointer.Sub(fixed)
	width, height = bounds.Width(), bounds.Height()
	if modifiers.KeepRatio {
		scale := math.Max(math.Abs(reach.X)/width, math.Abs(reach.Y)/height) * factor
		return width * scale * geometry.Sign(reach.X), height * scale * geometry.Sign(reach.Y)
	}
	if handle.isHorizontal() {
		width = math.Abs(reach.X) * factor
	}
	if handle.isVertical() {
		height = math.Abs(reach.Y) * factor
	}
	return width, height
}

// keepsRatio tells whether a selection keeps its ratio: with a rotated or grouped element it does.
func keepsRatio(targets []target) bool {
	for _, target := range targets {
		if target.latest.Angle != 0 || len(target.latest.GroupIDs) > 0 {
			return true
		}
	}
	return false
}
