package gesture

import (
	"math"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/scene"
)

// The constants are typed, so that they are rounded to doubles before they are divided.
const (
	pi           float64 = math.Pi
	discreteStep float64 = pi / 12
	quarterTurns float64 = 5 * pi / 2
)

func angleTo(pointer, center geometry.Point, modifiers Modifiers) float64 {
	angle := quarterTurns + math.Atan2(pointer.Y-center.Y, pointer.X-center.X)
	if modifiers.DiscreteAngle {
		angle += discreteStep / 2
		angle -= math.Mod(angle, discreteStep)
	}
	return angle
}

func Rotate(
	s *scene.Scene, elements []*element.Element, originals *element.Map, pointer, center geometry.Point, modifiers Modifiers,
) {
	if len(elements) == 1 {
		e := elements[0]
		angle := geometry.NormalizeAngle(angleTo(pointer, e.Coords().Middle(), modifiers))
		s.Mutate(e, &element.Update{Angle: &angle})
		return
	}
	centerAngle := angleTo(pointer, center, modifiers)
	for _, e := range elements {
		from := e.Coords().Middle()
		originalAngle := e.Angle
		if original, ok := originals.Get(e.ID); ok {
			originalAngle = original.Angle
		}
		to := from.Rotate(center, centerAngle+originalAngle-e.Angle)
		x, y := e.X+(to.X-from.X), e.Y+(to.Y-from.Y)
		angle := geometry.NormalizeAngle(centerAngle + originalAngle)
		s.Mutate(e, &element.Update{X: &x, Y: &y, Angle: &angle})
	}
	s.TriggerUpdate()
}
