// Package history has undo and redo over element deltas, as history.mjs of the reference does it, and the
// snapshots of element/store.ts that the deltas are made from.
package history

import (
	"slices"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/scene"
)

type History struct {
	scene      *scene.Scene
	snapshot   *element.Map
	undo, redo []*changes
}

func New(s *scene.Scene) *History {
	return &History{scene: s, snapshot: capture(element.MapOf(nil), s.ByID())}
}

func (h *History) Undo() bool { return h.travel(&h.undo, &h.redo) }
func (h *History) Redo() bool { return h.travel(&h.redo, &h.undo) }

// Depth returns the lengths of the undo and the redo stack.
func (h *History) Depth() (undo, redo int) { return len(h.undo), len(h.redo) }

func (h *History) Record() {
	next := capture(h.snapshot, h.scene.ByID())
	if next == h.snapshot {
		return
	}
	changes := changesBetween(h.snapshot, next)
	h.snapshot = next
	if !changes.isEmpty() {
		h.undo = append(h.undo, changes.inverse())
		h.redo = nil
	}
}

// travel goes through the entries of one stack until something shows, and puts their inverse on the other
// stack.
func (h *History) travel(from, to *[]*changes) bool {
	if len(*from) == 0 {
		return false
	}
	elements, isVisible := h.scene.ByID(), false
	for !isVisible && len(*from) > 0 {
		last := len(*from) - 1
		changes := (*from)[last]
		*from = (*from)[:last]
		elements, isVisible = changes.applyTo(elements)
		next := capture(h.snapshot, elements)
		if latest := changes.applyLatest(h.snapshot, next); !latest.isEmpty() {
			changes = latest
		}
		*to = append(*to, changes.inverse())
		h.snapshot = next
	}
	h.scene.ReplaceAll(slices.Clone(elements.Values()))
	return true
}

// capture returns a snapshot of the elements that shares the copies of unchanged ones with the previous
// snapshot; the previous snapshot itself if nothing changed.
func capture(previous, elements *element.Map) *element.Map {
	changed := element.MapOf(nil)
	for _, e := range previous.Values() {
		if !elements.Has(e.ID) {
			isDeleted := true
			changed.Set(e.ID, e.With(&element.Update{IsDeleted: &isDeleted}))
		}
	}
	for _, e := range elements.Values() {
		if before, ok := previous.Get(e.ID); !ok || before.Version < e.Version {
			changed.Set(e.ID, e)
		}
	}
	if changed.Len() == 0 {
		return previous
	}
	snapshot := previous.Clone()
	for _, e := range changed.Values() {
		snapshot.Set(e.ID, e.DeepCopy())
	}
	return snapshot
}
