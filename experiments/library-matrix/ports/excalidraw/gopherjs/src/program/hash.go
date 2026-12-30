package program

import (
	"math"
	"unicode/utf16"

	"matrix/excalidraw/src/element"
)

// hasher is a running hash of the scene. It wraps around.
type hasher int32

func (h *hasher) int(value int) { *h = *h*31 + hasher(value) }

func (h *hasher) number(value float64) { h.int(int(math.Floor(value * 256))) }

// text adds the UTF-16 units of the text, which is UTF-8 in Go.
func (h *hasher) text(text string) {
	for _, unit := range utf16.Encode([]rune(text)) {
		h.int(int(unit))
	}
}

func (h *hasher) placement(e *element.Element) {
	h.text(e.ID)
	h.number(e.X)
	h.number(e.Y)
	h.number(e.Width)
	h.number(e.Height)
	h.number(e.Angle)
	h.int(e.Version)
}

func hashPlacements(elements []*element.Element) int {
	h := hasher(17)
	for _, e := range elements {
		h.placement(e)
	}
	return int(h)
}

func hashScene(elements []*element.Element) int {
	h := hasher(17)
	for _, e := range elements {
		h.placement(e)
		h.text(e.Index)
		h.int(e.VersionNonce)
		if e.IsDeleted {
			h.int(1)
		} else {
			h.int(0)
		}
		h.int(e.StrokeWidth)
		h.int(int(e.Roundness))
		h.text(e.BackgroundColor)
		for _, groupID := range e.GroupIDs {
			h.text(groupID)
		}
		for _, point := range e.Points {
			h.number(point.X)
			h.number(point.Y)
		}
	}
	return int(h)
}
