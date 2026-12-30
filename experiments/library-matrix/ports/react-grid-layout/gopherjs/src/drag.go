package main

import (
	"math"
	"slices"
	"unsafe"
)

// core/interaction: moving an item and pushing the ones it hits.

type outcome uint8

const (
	moveMade outcome = iota
	moveOverlapped
	moveRejected
)

// moveRules are how a user's moves treat other items.
type moveRules struct {
	kind                           compactType
	preventCollision, allowOverlap bool
}

// A target is where a move leads; an axis that is not set stays as it is.
type target struct {
	x, y       float64
	hasX, hasY bool
}

// A dragResolver moves items of a working layout. Writes go to private copies, made on the first
// write.
type dragResolver struct {
	kind       compactType
	slots      []*layoutItem
	copies     map[*layoutItem]*layoutItem
	originals  map[*layoutItem]*layoutItem // the item each copy was made from
	builtIndex *collisionIndex
}

func (r *dragResolver) latest(item *layoutItem) *layoutItem {
	if copied := r.copies[item]; copied != nil {
		return copied
	}
	return item
}

func (r *dragResolver) writable(item *layoutItem) *layoutItem {
	if r.originals[item] != nil {
		return item
	}
	if copied := r.copies[item]; copied != nil {
		return copied
	}
	copied := item.clone()
	r.copies[item] = copied
	r.originals[copied] = item
	if r.builtIndex != nil {
		r.builtIndex.replace(item, copied, r.slots)
		return copied
	}
	for n, other := range r.slots {
		if other == item {
			r.slots[n] = copied
		}
	}
	return copied
}

func (r *dragResolver) index() *collisionIndex {
	if r.builtIndex == nil {
		r.builtIndex = newCollisionIndex(r.slots, r.kind)
	}
	return r.builtIndex
}

func (r *dragResolver) move(item *layoutItem, to target, isUserAction, preventCollision, allowOverlap bool) outcome {
	current := r.latest(item)
	if current.isFixed() || (to.hasX && to.hasY && current.x == to.x && current.y == to.y) {
		return moveMade
	}

	item = r.writable(current)
	oldX, oldY := item.x, item.y
	if to.hasX {
		item.x = to.x
	}
	if to.hasY {
		item.y = to.y
	}
	item.moved = true
	if r.builtIndex != nil {
		r.builtIndex.update(item)
	}

	collisions := r.index().collisions(item)
	movesBack := r.kind == compactVertical && to.hasY && oldY >= to.y ||
		r.kind == compactHorizontal && to.hasX && oldX >= to.x
	if movesBack {
		slices.Reverse(collisions)
	}
	if len(collisions) > 0 && allowOverlap {
		return moveOverlapped
	}
	if len(collisions) > 0 && preventCollision {
		item.x, item.y, item.moved = oldX, oldY, false
		r.index().update(item)
		return moveRejected
	}
	for _, hit := range collisions {
		collision := r.latest(hit)
		switch {
		case collision.moved:
		case collision.static:
			r.pushAway(collision, item, isUserAction)
		default:
			r.pushAway(item, collision, isUserAction)
		}
	}
	return moveMade
}

// push moves an item along the axis of compaction, if there is one.
func (r *dragResolver) push(item *layoutItem, x, y float64, preventCollision bool) {
	to := target{x: x, y: y, hasX: r.kind == compactHorizontal, hasY: r.kind == compactVertical}
	r.move(item, to, false, preventCollision, false)
}

func (r *dragResolver) pushOne(item *layoutItem, preventCollision bool) {
	if r.kind != compactNone {
		r.push(item, item.x+1, item.y+1, preventCollision)
	}
}

func (r *dragResolver) pushAway(collidesWith, item *layoutItem, isUserAction bool) {
	preventCollision := collidesWith.static
	if !isUserAction {
		r.pushOne(item, preventCollision)
		return
	}
	// Is there room on the other side?
	probe := &layoutItem{i: "-1", x: item.x, y: item.y, w: item.w, h: item.h}
	switch r.kind {
	case compactHorizontal:
		probe.x = max(collidesWith.x-item.w, 0)
	case compactVertical:
		probe.y = max(collidesWith.y-item.h, 0)
	}
	first := r.index().first(probe)
	switch {
	case first == nil:
		r.push(item, probe.x, probe.y, preventCollision)
	case r.kind == compactNone && first.y+first.h > collidesWith.y:
		above, below := r.writable(collidesWith), r.writable(item)
		above.y = below.y
		below.y = below.y + above.h
	case r.kind == compactHorizontal && collidesWith.x+collidesWith.w > first.x:
		r.push(collidesWith, item.x, item.y, preventCollision)
	default:
		r.pushOne(item, preventCollision)
	}
}

// sameNumber tells -0 from 0.
func sameNumber(a, b float64) bool {
	return a == b && math.Signbit(a) == math.Signbit(b) || math.IsNaN(a) && math.IsNaN(b)
}

// sameSlice tells whether both are the same slice, or none.
func sameSlice[T any](a, b []T) bool {
	return len(a) == len(b) && unsafe.SliceData(a) == unsafe.SliceData(b)
}

func shallowEqual(a, b *layoutItem) bool {
	return a.i == b.i && sameNumber(a.x, b.x) && sameNumber(a.y, b.y) && sameNumber(a.w, b.w) && sameNumber(a.h, b.h) &&
		a.limits == b.limits && a.moved == b.moved && a.static == b.static && a.draggable == b.draggable &&
		a.resizable == b.resizable && sameSlice(a.resizeHandles, b.resizeHandles) &&
		sameSlice(a.constraints, b.constraints) && a.bounded == b.bounded
}

// moveWithoutMutation moves an item as the user does. It shares unchanged items with the layout, which
// stays as it is, and returns the layout itself when nothing changed.
func moveWithoutMutation(l *layout, item *layoutItem, x, y float64, rules moveRules) *layout {
	entry := item
	if l.index(item) < 0 {
		if found := l.find(item.i); found != nil {
			entry = found
		}
	}
	if entry.isFixed() || (entry.y == y && entry.x == x) {
		return l.copied()
	}
	result := l.copied()
	resolver := &dragResolver{
		kind:      rules.kind,
		slots:     result.items,
		copies:    map[*layoutItem]*layoutItem{},
		originals: map[*layoutItem]*layoutItem{},
	}
	to := target{x: x, y: y, hasX: true, hasY: true}
	outcome := resolver.move(entry, to, true, rules.preventCollision, rules.allowOverlap)
	switch outcome {
	case moveOverlapped:
		result = cloneLayout(result)
	case moveMade:
		result = result.copied()
	}
	isUnchanged := outcome == moveRejected
	for n, item := range result.items {
		if original := resolver.originals[item]; original == nil {
			continue
		} else if shallowEqual(item, original) {
			result.items[n] = original
		} else {
			isUnchanged = false
		}
	}
	if isUnchanged {
		return l
	}
	return result
}

type resolvedDrag struct {
	newLayout, compacted *layout
	moved                *layoutItem
}

// A horizontalDragBase resolves every step of a horizontal drag against the layout it started from,
// without the item.
type horizontalDragBase struct {
	oldLayout, restCompacted *layout
	oldItem                  *layoutItem
	slot                     int
	cols                     float64
	compactor                *compactor
	owned                    map[*layout]bool
}

func newHorizontalDragBase(l *layout, item *layoutItem, c *compactor, cols float64) *horizontalDragBase {
	if c.kind != compactHorizontal || c.allowOverlap || c.preventCollision || item.isFixed() {
		return nil
	}
	slot := l.index(item)
	if slot < 0 {
		return nil
	}
	rest := l.copied()
	rest.items = slices.Delete(rest.items, slot, slot+1)
	return &horizontalDragBase{
		oldLayout:     l,
		restCompacted: c.compact(cloneLayout(rest), cols),
		oldItem:       item.clone(),
		slot:          slot,
		cols:          cols,
		compactor:     c,
		owned:         map[*layout]bool{l: true},
	}
}

func (b *horizontalDragBase) covers(l *layout, item *layoutItem, c *compactor, cols float64) bool {
	return b.oldItem.i == item.i && b.cols == cols && b.owned[l] && b.compactor.same(c)
}

func (b *horizontalDragBase) resolve(x, y float64, c *compactor, cols float64) resolvedDrag {
	if x == b.oldItem.x && y == b.oldItem.y {
		return resolvedDrag{b.oldLayout, b.oldLayout, b.oldLayout.items[b.slot]}
	}
	placed := b.oldItem.clone()
	placed.x, placed.y = max(cols, x)+100, y
	working := b.restCompacted.copied()
	working.items = slices.Insert(working.items, b.slot, placed)
	newLayout := moveWithoutMutation(working, placed, x, y, moveRules{kind: c.kind})
	compacted := c.compact(cloneLayout(newLayout), cols)
	b.owned[compacted] = true
	return resolvedDrag{newLayout, compacted, newLayout.items[b.slot]}
}
