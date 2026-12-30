package history

import (
	"slices"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/ordered"
	"matrix/excalidraw/src/scene"
)

// The element half of element/delta.ts: what changed between two states of the scene, in both directions,
// and how to apply it to a later state.

// delta has the properties before and after a change.
type delta struct{ deleted, inserted *element.Update }

type deltas = ordered.Map[delta]

func inverted(d *deltas) *deltas {
	inverse := ordered.New[delta]()
	for i, id := range d.Keys() {
		delta := d.Values()[i]
		inverse.Set(id, newDelta(delta.inserted, delta.deleted))
	}
	return inverse
}

func newDelta(deleted, inserted *element.Update) delta { return delta{deleted, inserted} }

// changes has deltas by element. Which map an element is in depends on what happens to IsDeleted.
type changes struct{ added, removed, updated *deltas }

func newChanges() *changes {
	return &changes{ordered.New[delta](), ordered.New[delta](), ordered.New[delta]()}
}

func changesBetween(previous, next *element.Map) *changes {
	c := newChanges()
	for _, e := range previous.Values() {
		if !next.Has(e.ID) {
			c.removed.Set(e.ID, newDelta(present(e), gone(e.Version+1)))
		}
	}
	for _, e := range next.Values() {
		before, ok := previous.Get(e.ID)
		if !ok {
			c.added.Set(e.ID, newDelta(gone(e.Version-1), present(e)))
		} else if before.VersionNonce != e.VersionNonce {
			c.kind(before.IsDeleted, e.IsDeleted).Set(e.ID, newDelta(differences(before, e), differences(e, before)))
		}
	}
	return c
}

func present(e *element.Element) *element.Update {
	side, isDeleted := everythingOf(e), false
	side.IsDeleted = &isDeleted
	return side
}

// gone returns the other side of a delta that creates or removes an element.
func gone(version int) *element.Update {
	isDeleted, nonce := true, element.NextNonce()
	return &element.Update{IsDeleted: &isDeleted, Version: &version, VersionNonce: &nonce}
}

func (c *changes) isEmpty() bool {
	return c.added.Len() == 0 && c.removed.Len() == 0 && c.updated.Len() == 0
}

// inverse returns the changes that lead back.
func (c *changes) inverse() *changes {
	return &changes{added: inverted(c.removed), removed: inverted(c.added), updated: inverted(c.updated)}
}

func (c *changes) kind(wasDeleted, isDeleted bool) *deltas {
	switch {
	case wasDeleted && !isDeleted:
		return c.added
	case !wasDeleted && isDeleted:
		return c.removed
	default:
		return c.updated
	}
}

func (c *changes) each(visit func(id string, d delta)) {
	for _, deltas := range []*deltas{c.added, c.removed, c.updated} {
		for i, id := range deltas.Keys() {
			visit(id, deltas.Values()[i])
		}
	}
}

// applyLatest updates both sides of each delta to the elements before and after it was applied.
func (c *changes) applyLatest(previous, next *element.Map) *changes {
	latest := newChanges()
	c.each(func(id string, d delta) {
		if e, ok := previous.Get(id); ok {
			d.deleted = refresh(d.deleted, e)
		}
		if e, ok := next.Get(id); ok {
			d.inserted = refresh(d.inserted, e)
		}
		if isInnerDifferent(d.deleted, d.inserted) {
			latest.kind(isTrue(d.deleted.IsDeleted), isTrue(d.inserted.IsDeleted)).Set(id, d)
		}
	})
	return latest
}

// applyTo applies the changes to new versions of the elements. It also tells whether anything shows. The
// scene keeps its deleted elements, so every element of a delta is there.
func (c *changes) applyTo(elements *element.Map) (*element.Map, bool) {
	next := elements.Clone()
	a := application{changed: map[string]bool{}}
	c.each(func(id string, d delta) {
		if e, ok := next.Get(id); ok {
			next.Set(id, a.apply(e, d))
		}
	})
	next = a.reorder(next)
	// The package makes a scene here to update bindings with. There are none, but it also checks all
	// indices and takes a random number for its nonce.
	scene.New(slices.Clone(next.Values()))
	return next, a.isVisible
}

// application has what is known while changes are applied.
type application struct {
	isVisible   bool
	isReordered bool
	changed     map[string]bool
}

func (a *application) apply(e *element.Element, d delta) *element.Element {
	// A change that is undone is a new change, so it gets a version of its own.
	side := *d.inserted
	side.Version, side.VersionNonce = nil, nil
	a.isVisible = a.isVisible || isVisibleChange(e, side)
	a.isReordered = a.isReordered || d.deleted.Index != d.inserted.Index
	a.changed[e.ID] = true
	return e.With(&side)
}

// isVisibleChange tells whether the change shows. A new index alone does not.
func isVisibleChange(e *element.Element, side element.Update) bool {
	if e.IsDeleted {
		return side.IsDeleted != nil && !*side.IsDeleted
	}
	if isTrue(side.IsDeleted) {
		return true
	}
	side.Index = ""
	return isInnerDifferent(everythingOf(e), &side)
}

// reorder sorts the elements by their index and repairs the indices of the changed ones that moved.
func (a *application) reorder(elements *element.Map) *element.Map {
	if !a.isReordered {
		return elements
	}
	unordered := elements.Values()
	sorted := slices.Clone(unordered)
	slices.SortStableFunc(sorted, scene.CompareByIndex)
	moved := element.MapOf(nil)
	for i, e := range unordered {
		if e != sorted[i] && a.changed[e.ID] {
			moved.Set(e.ID, e)
		}
	}
	if moved.Len() > 0 {
		a.isVisible = true
	}
	scene.SyncMovedIndices(sorted, moved)
	return element.MapOf(sorted)
}
