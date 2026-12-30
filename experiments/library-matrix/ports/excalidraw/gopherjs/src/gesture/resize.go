package gesture

import (
	"math"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/scene"
)

type anchor int

const (
	topLeft anchor = iota
	topRight
	bottomLeft
	bottomRight
	center
	eastSide
	westSide
	northSide
	southSide
)

func anchorOf(handle Handle, modifiers Modifiers) anchor {
	if modifiers.FromCenter {
		return center
	}
	if modifiers.KeepRatio {
		switch handle {
		case N:
			return southSide
		case E:
			return westSide
		case S:
			return northSide
		case W:
			return eastSide
		}
	}
	switch handle {
	case E, S, SE:
		return topLeft
	case NE:
		return bottomLeft
	case SW:
		return topRight
	default:
		return bottomRight
	}
}

// resizedOrigin returns where the corner of a rotated element goes, so that the anchor stays in place.
func resizedOrigin(anchor anchor, corner geometry.Point, original *element.Element, newW, newH float64) geometry.Point {
	x, y := corner.X, corner.Y
	oldW, oldH := original.Width, original.Height
	s, c := math.Sin(original.Angle), math.Cos(original.Angle)
	switch anchor {
	case topLeft:
		return geometry.Point{
			X: x + (oldW-newW)/2 + (newW-oldW)/2*c + (oldH-newH)/2*s,
			Y: y + (oldH-newH)/2 + (newW-oldW)/2*s + (newH-oldH)/2*c,
		}
	case topRight:
		return geometry.Point{
			X: x + (oldW-newW)/2*(c+1) + (oldH-newH)/2*s,
			Y: y + (oldH-newH)/2 + (oldW-newW)/2*s + (newH-oldH)/2*c,
		}
	case bottomLeft:
		return geometry.Point{
			X: x + (oldW-newW)/2*(1-c) + (newH-oldH)/2*s,
			Y: y + (oldH-newH)/2*(c+1) + (newW-oldW)/2*s,
		}
	case bottomRight:
		return geometry.Point{
			X: x + (oldW-newW)/2*(c+1) + (newH-oldH)/2*s,
			Y: y + (oldH-newH)/2*(c+1) + (oldW-newW)/2*s,
		}
	case eastSide:
		return geometry.Point{X: x + (oldW-newW)/2*(c+1), Y: y + (oldW-newW)/2*s + (oldH-newH)/2}
	case westSide:
		return geometry.Point{X: x + (oldW-newW)/2*(1-c), Y: y + (newW-oldW)/2*s + (oldH-newH)/2}
	case northSide:
		return geometry.Point{X: x + (oldW-newW)/2 + (oldH-newH)/2*s, Y: y + (newH-oldH)/2*(c-1)}
	case southSide:
		return geometry.Point{X: x + (oldW-newW)/2 + (newH-oldH)/2*s, Y: y + (oldH-newH)/2*(c+1)}
	default:
		return geometry.Point{X: x - (newW-oldW)/2, Y: y - (newH-oldH)/2}
	}
}

// sizeAtPointer returns the size that puts the dragged edge under the pointer.
func (t target) sizeAtPointer(handle Handle, pointer geometry.Point, modifiers Modifiers) (width, height float64) {
	latest, original := t.latest, t.original
	start := original.ResizedCoords(original.Width, original.Height)
	rotated := pointer.Rotate(start.Middle(), -original.Angle)
	current := latest.ResizedCoords(latest.Width, latest.Height)
	nextWidth, nextHeight := start.Width(), start.Height()
	if handle.movesWest() {
		nextWidth = start.MaxX - rotated.X
	} else if handle.movesEast() {
		nextWidth = rotated.X - start.MinX
	}
	if handle.movesNorth() {
		nextHeight = start.MaxY - rotated.Y
	} else if handle.movesSouth() {
		nextHeight = rotated.Y - start.MinY
	}
	width = latest.Width * (nextWidth / current.Width())
	height = latest.Height * (nextHeight / current.Height())
	if modifiers.FromCenter {
		width = 2*width - original.Width
		height = 2*height - original.Height
	}
	if !modifiers.KeepRatio {
		return width, height
	}
	widthRatio, heightRatio := math.Abs(width)/original.Width, math.Abs(height)/original.Height
	if !handle.isCorner() {
		return width * heightRatio, height * widthRatio
	}
	ratio := math.Max(widthRatio, heightRatio)
	return original.Width * ratio * geometry.Sign(width), original.Height * ratio * geometry.Sign(height)
}

func isFinite(x float64) bool { return !math.IsInf(x, 0) && !math.IsNaN(x) }

func resizeOne(s *scene.Scene, target target, handle Handle, pointer geometry.Point, modifiers Modifiers) {
	original := target.original
	width, height := target.sizeAtPointer(handle, pointer, modifiers)
	position := original.Position()
	corner := position
	if original.IsLinear() {
		corner = original.Bounds().TopLeft()
	}
	origin := resizedOrigin(anchorOf(handle, modifiers), corner, original, width, height)
	var points []geometry.Point
	if original.HasPoints() {
		points = original.RescaledPoints(width, height, true)
	}
	if original.IsLinear() {
		// Lines keep their first point at the position.
		first := points[0]
		origin = origin.Add(position.Sub(corner)).Add(first)
		for i, point := range points {
			points[i] = point.Sub(first)
		}
	}
	x, y := origin.X, origin.Y
	if width < 0 {
		x += width
	}
	if height < 0 {
		y += height
	}
	if width == 0 || height == 0 || !isFinite(x) || !isFinite(y) {
		return
	}
	width, height = math.Abs(width), math.Abs(height)
	s.Mutate(target.latest, &element.Update{X: &x, Y: &y, Width: &width, Height: &height, Points: points})
}
