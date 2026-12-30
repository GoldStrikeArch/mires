// Package scene has the elements in their z-order, their fractional indices, and the selection.
package scene

import (
	"slices"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/lists"
)

// Scene has the elements, deleted ones included, and the maps over them (element/Scene.ts).
type Scene struct {
	elements    []*element.Element
	byID        *element.Map
	visible     []*element.Element
	visibleByID *element.Map
	nonce       int // A new number after every change.
}

func New(elements []*element.Element) *Scene {
	s := &Scene{}
	s.ReplaceAll(elements)
	return s
}

// Elements returns all elements, deleted ones included.
func (s *Scene) Elements() []*element.Element { return s.elements }

func (s *Scene) ByID() *element.Map { return s.byID }

// Visible returns the elements that are not deleted.
func (s *Scene) Visible() []*element.Element { return s.visible }

func (s *Scene) TriggerUpdate() { s.nonce = element.NextNonce() }

func (s *Scene) ReplaceAll(elements []*element.Element) {
	syncInvalidIndices(elements)
	s.elements = elements
	s.byID = element.MapOf(elements)
	s.visible = lists.Filter(elements, func(e *element.Element) bool { return !e.IsDeleted })
	s.visibleByID = element.MapOf(s.visible)
	s.TriggerUpdate()
}

func (s *Scene) InsertAt(e *element.Element, position int) {
	next := slices.Insert(slices.Clone(s.elements), position, e)
	SyncMovedIndices(next, element.MapOf([]*element.Element{e}))
	s.ReplaceAll(next)
}

func (s *Scene) Insert(e *element.Element) { s.InsertAt(e, len(s.elements)) }

func (s *Scene) PositionOf(id string) int {
	return slices.IndexFunc(s.elements, func(e *element.Element) bool { return e.ID == id })
}

func (s *Scene) Mutate(e *element.Element, update *element.Update) {
	version := e.Version
	e.Mutate(update)
	if s.byID.Has(e.ID) && e.Version != version {
		s.TriggerUpdate()
	}
}
