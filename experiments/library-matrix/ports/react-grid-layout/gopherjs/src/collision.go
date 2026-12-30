package main

import (
	"math"
	"slices"
)

// core/collision, core/geometry and core/layout.

var infinity = math.Inf(1)

func isFinite(value float64) bool  { return !math.IsInf(value, 0) && !math.IsNaN(value) }
func isInteger(value float64) bool { return isFinite(value) && math.Floor(value) == value }

// order is the sign of a - b; numbers that cannot be compared count as equal.
func order(a, b float64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	default:
		return 0
	}
}

func collides(a, b *layoutItem) bool {
	return a.i != b.i && !(a.x+a.w <= b.x) && !(a.x >= b.x+b.w) && !(a.y+a.h <= b.y) && !(a.y >= b.y+b.h)
}

// An axis is the direction in which a layout is compacted; the other one is across it.
type axis uint8

const (
	vertical axis = iota
	horizontal
)

func (a axis) pos(item *layoutItem) float64 {
	if a == vertical {
		return item.y
	}
	return item.x
}

func (a axis) setPos(item *layoutItem, value float64) {
	if a == vertical {
		item.y = value
	} else {
		item.x = value
	}
}

func (a axis) size(item *layoutItem) float64 {
	if a == vertical {
		return item.h
	}
	return item.w
}

func (a axis) cross(item *layoutItem) float64 {
	if a == vertical {
		return item.x
	}
	return item.y
}

func (a axis) crossSize(item *layoutItem) float64 {
	if a == vertical {
		return item.w
	}
	return item.h
}

func (a axis) end(item *layoutItem) float64 { return a.pos(item) + a.size(item) }

// compare sorts items along the axis.
func (a axis) compare(p, q *layoutItem) int {
	if a.pos(p) != a.pos(q) {
		return order(a.pos(p), a.pos(q))
	}
	return order(a.cross(p), a.cross(q))
}

func bottom(items []*layoutItem) float64 {
	end := 0.0
	for _, item := range items {
		if item.y+item.h > end {
			end = item.y + item.h
		}
	}
	return end
}

func statics(items []*layoutItem) []*layoutItem {
	var found []*layoutItem
	for _, item := range items {
		if item.static {
			found = append(found, item)
		}
	}
	return found
}

func allCollisions(items []*layoutItem, item *layoutItem) []*layoutItem {
	found := []*layoutItem{}
	for _, other := range items {
		if collides(other, item) {
			found = append(found, other)
		}
	}
	return found
}

// withLayoutItem returns the layout with a changed copy of an item, and that copy; nil without the item.
func withLayoutItem(l *layout, id string, change func(item *layoutItem)) (*layout, *layoutItem) {
	found := l.find(id)
	if found == nil {
		return l, nil
	}
	item := found.clone()
	change(item)
	changed := l.copied()
	for n, other := range changed.items {
		if other.i == item.i {
			changed.items[n] = item
		}
	}
	return changed, item
}

func cloneLayout(l *layout) *layout {
	items := make([]*layoutItem, len(l.items))
	for n, item := range l.items {
		items[n] = item.clone()
	}
	return &layout{items: items}
}

func finiteOr(value, fallback float64) float64 {
	if isFinite(value) {
		return value
	}
	return fallback
}

// normalize replaces geometry that is not a number, and an infinite y by the rows below the layout
// if appendAtBottom is set. It returns the layout itself when there is nothing to replace.
func normalize(l *layout, appendAtBottom bool) *layout {
	output := l
	bottom, hasAppended := 0.0, false
	for n, item := range l.items {
		x, y, w, h := finiteOr(item.x, 0), item.y, finiteOr(item.w, 1), finiteOr(item.h, 1)
		if y == infinity {
			hasAppended = true
		} else {
			y = finiteOr(y, 0)
			bottom = max(bottom, y+h)
		}
		if x == item.x && y == item.y && w == item.w && h == item.h {
			continue
		}
		if output == l {
			output = l.copied()
		}
		replaced := item.clone()
		replaced.x, replaced.y, replaced.w, replaced.h = x, y, w, h
		output.items[n] = replaced
	}
	if !hasAppended || !appendAtBottom {
		return output
	}
	if output == l {
		output = l.copied()
	}
	for n, item := range output.items {
		if item.y == infinity {
			placed := item.clone()
			placed.y = bottom
			output.items[n] = placed
			bottom += item.h
		}
	}
	return output
}

func normalizeInPlace(l *layout) {
	normalized := normalize(l, false)
	for n, item := range l.items {
		if from := normalized.items[n]; from != item {
			item.x, item.y, item.w, item.h = from.x, from.y, from.w, from.h
		}
	}
}

// advanceRows is y + steps, rounded as if the rows had been added one at a time.
func advanceRows(y, steps float64) float64 {
	if isInteger(y) || !isFinite(steps) {
		return y + steps
	}
	if y < 0 {
		first := min(steps, math.Ceil(-y))
		y += first
		steps -= first
	}
	for steps > 0 {
		if isInteger(y) {
			return y + steps
		}
		boundary := 1.0
		if y >= 1 {
			boundary = math.Pow(2, math.Floor(math.Log2(y))+1)
		}
		withinRange := max(0, min(steps, math.Ceil(boundary-y)-1))
		y += withinRange
		steps -= withinRange
		if steps > 0 {
			y++
			steps--
		}
	}
	return y
}

type blocker struct {
	item  *layoutItem
	order int
}

// correctStatic moves a static item down until it is free of the items before it.
func correctStatic(item *layoutItem, colliders []*layoutItem) {
	var blockers []*blocker
	for order, other := range colliders {
		if other.i != item.i && !(other.x+other.w <= item.x || other.x >= item.x+item.w) {
			blockers = append(blockers, &blocker{other, order})
		}
	}
	slices.SortStableFunc(blockers, func(a, b *blocker) int { return order(a.item.y, b.item.y) })
	var active []*blocker
	next := 0
	for {
		for ; next < len(blockers) && !(item.y+item.h <= blockers[next].item.y); next++ {
			slot, _ := slices.BinarySearchFunc(active, blockers[next].order, func(b *blocker, order int) int { return b.order - order })
			active = slices.Insert(active, slot, blockers[next])
		}
		for len(active) > 0 && item.y >= active[0].item.y+active[0].item.h {
			active = active[1:]
		}
		if len(active) == 0 {
			return
		}
		first := active[0].item
		item.y = advanceRows(item.y, max(1, math.Ceil(first.y+first.h-item.y)))
	}
}

func correctBounds(l *layout, cols float64) *layout {
	normalizeInPlace(l)
	collidesWith := statics(l.items)
	for _, item := range l.items {
		if item.x+item.w > cols {
			item.x = cols - item.w
		}
		if item.x < 0 {
			item.x = 0
			item.w = cols
		}
		if item.y == infinity {
			item.y = bottom(finiteItems(collidesWith))
		}
		if item.static {
			correctStatic(item, collidesWith)
		} else {
			collidesWith = append(collidesWith, item)
		}
	}
	return l
}

func finiteItems(items []*layoutItem) []*layoutItem {
	var finite []*layoutItem
	for _, item := range items {
		if isFinite(item.y) {
			finite = append(finite, item)
		}
	}
	return finite
}
