package main

import (
	"math"
	"slices"
)

// core/compaction/classic and core/compactors.

// A compactionPass goes over a layout, sorted along the axis, and places one item after another.
type compactionPass struct {
	sorted          []*layoutItem
	axis            axis
	cols            float64
	compareWith     []*layoutItem // the items placed so far
	hasStatics      bool
	firstIndices    map[string]int
	placed, pending *laneIndex // nil when the layout is not indexed
}

func newCompactionPass(fixed, sorted []*layoutItem, axis axis, cols float64) *compactionPass {
	p := &compactionPass{
		sorted:       sorted,
		axis:         axis,
		cols:         cols,
		compareWith:  fixed,
		firstIndices: make(map[string]int, len(sorted)),
	}
	p.hasStatics = len(p.compareWith) > 0
	for index, item := range sorted {
		if _, ok := p.firstIndices[item.i]; !ok {
			p.firstIndices[item.i] = index
		}
	}
	if !isIndexable(sorted, cols) || !isIndexWorthwhile(sorted, axis) {
		return p
	}
	p.placed = newLaneIndex(p.compareWith, axis, len(sorted))
	for index := range p.compareWith {
		p.placed.add(index)
	}
	if p.hasStatics {
		p.pending = newLaneIndex(sorted, axis, len(sorted))
		for index, item := range sorted {
			if !item.static {
				p.pending.add(index)
			}
		}
	}
	return p
}

func (p *compactionPass) indexOf(item *layoutItem) int {
	if index, ok := p.firstIndices[item.i]; ok {
		return index
	}
	return -1
}

func (p *compactionPass) place(item *layoutItem, maxY float64) {
	p.compactItem(item, maxY)
	p.compareWith = append(p.compareWith, item)
	if p.placed != nil {
		p.placed.items = p.compareWith
		p.placed.add(len(p.compareWith) - 1)
	}
}

func (p *compactionPass) compactItem(item *layoutItem, maxY float64) {
	item.x = max(item.x, 0)
	item.y = max(item.y, 0)
	if p.axis == vertical {
		item.y = min(maxY, item.y)
	}
	p.moveTowardOrigin(item, p.axis)
	for hit := p.blockerOf(item); hit != nil; hit = p.blockerOf(item) {
		p.resolveCollision(item, p.axis.end(hit), p.indexOf(item))
		if p.axis == horizontal {
			p.wrapOverflow(item)
		}
	}
	p.axis.setPos(item, max(p.axis.pos(item), 0))
}

func (p *compactionPass) blockerOf(item *layoutItem) *layoutItem {
	if p.placed != nil {
		return p.placed.firstCollision(item)
	}
	for _, other := range p.compareWith {
		if collides(other, item) {
			return other
		}
	}
	return nil
}

// resolveCollision puts the item at moveTo after pushing the later items it would hit out of the way.
// Those are items of the input layout, which are compacted after this one.
func (p *compactionPass) resolveCollision(item *layoutItem, moveTo float64, itemIndex int) {
	isTracked := p.pending != nil && itemIndex >= 0 && p.sorted[itemIndex] == item
	if isTracked {
		p.pending.remove(itemIndex)
	}
	p.axis.setPos(item, p.axis.pos(item)+1)
	if p.pending != nil {
		for _, index := range p.pending.collisionsAfter(item, itemIndex) {
			p.pushLater(item, p.sorted[index], moveTo)
		}
	} else {
		for _, other := range p.sorted[itemIndex+1:] {
			if other.static {
				continue
			}
			if !p.hasStatics && other.y > item.y+item.h {
				break
			}
			p.pushLater(item, other, moveTo)
		}
	}
	p.axis.setPos(item, moveTo)
	if isTracked {
		p.pending.add(itemIndex)
	}
}

func (p *compactionPass) pushLater(item, other *layoutItem, moveTo float64) {
	if !other.static && collides(item, other) {
		p.resolveCollision(other, moveTo+p.axis.size(item), p.indexOf(other))
	}
}

// moveTowardOrigin moves the item one unit at a time towards 0 until it collides.
func (p *compactionPass) moveTowardOrigin(item *layoutItem, along axis) {
	start := along.pos(item)
	if !(start > 0) || p.blockerOf(item) != nil {
		return
	}
	if p.placed != nil {
		along.setPos(item, p.placed.stopPosition(item))
		return
	}
	steps := math.Ceil(start)
	for _, other := range p.compareWith {
		steps = reachSteps(item, other, along, start, steps)
	}
	along.setPos(item, start-steps)
}

func reachSteps(item, other *layoutItem, along axis, start, steps float64) float64 {
	if other.i == item.i || along.cross(item)+along.crossSize(item) <= along.cross(other) ||
		along.cross(item) >= along.cross(other)+along.crossSize(other) {
		return steps
	}
	distance := max(1, math.Floor(start-along.end(other))+1)
	position := start - distance
	if distance >= steps || position+along.size(item) <= along.pos(other) || position >= along.end(other) {
		return steps
	}
	return distance
}

// wrapOverflow wraps an item that no longer fits its row to a later one.
func (p *compactionPass) wrapOverflow(item *layoutItem) {
	if !(item.x+item.w > p.cols) {
		return
	}
	item.x = p.cols - item.w
	previous := item.y
	item.y++
	blocker := p.blockerOf(item)
	if blocker != nil {
		stop := p.pushRow(item)
		if !(stop+1 > stop) {
			stop = infinity
		}
		for item.y < stop && blocker != nil && blocker.x+blocker.w+item.w > p.cols {
			next := min(stop, rowPast(item.y, blocker))
			if !(next > item.y) {
				break
			}
			item.y = next
			blocker = p.blockerOf(item)
		}
	}
	if item.y == previous && blocker != nil {
		if past := rowPast(item.y, blocker); past > item.y {
			item.y = past
		}
	}
	p.moveTowardOrigin(item, horizontal)
}

// pushRow is the last row the item can go to before it pushes a later one.
func (p *compactionPass) pushRow(item *layoutItem) float64 {
	left := item.x + 1
	right := left + item.w
	stop, barrier := infinity, math.Inf(-1)
	for _, other := range p.sorted[p.indexOf(item)+1:] {
		if other.static {
			continue
		}
		from := max(other.y, barrier) - item.h
		if !p.hasStatics {
			barrier = max(barrier, other.y)
		}
		if other.i == item.i || other.x >= right || other.x+other.w <= left {
			continue
		}
		if other.y+other.h > max(from, item.y) {
			stop = min(stop, from)
		}
	}
	if stop == infinity {
		return stop
	}
	if !(stop > item.y) {
		return item.y
	}
	return advanceRows(item.y, max(0, math.Floor(stop-item.y)-1))
}

func rowPast(y float64, blocker *layoutItem) float64 {
	end := blocker.y + blocker.h
	steps := max(1, math.Ceil(end-y))
	for steps > 1 && steps-1 < steps && advanceRows(y, steps-1) >= end {
		steps--
	}
	if next := advanceRows(y, steps); next > y {
		return next
	}
	return end
}

func (a axis) compact(input *layout, cols float64) *layout {
	l := normalize(input, true)
	fixed := statics(l.items)
	maxY := 0.0
	if a == vertical {
		maxY = bottom(fixed)
	}
	sorted := slices.Clone(l.items)
	slices.SortStableFunc(sorted, a.compare)
	originalIndices := make(map[*layoutItem]int, len(l.items))
	for index, item := range l.items {
		if _, ok := originalIndices[item]; !ok {
			originalIndices[item] = index
		}
	}
	pass := newCompactionPass(fixed, sorted, a, cols)
	out := l.copied()
	for _, original := range sorted {
		item := original.clone()
		if !item.static {
			pass.place(item, maxY)
			maxY = max(maxY, item.y+item.h)
		}
		out.items[originalIndices[original]] = item
		item.moved = false
	}
	return out
}

type keepPlaces struct{}

func (keepPlaces) compact(input *layout, cols float64) *layout {
	return cloneLayout(normalize(input, true))
}

func newCompactor(kind compactType, allowOverlap, preventCollision bool) *compactor {
	c := &compactor{kind: kind, allowOverlap: allowOverlap, preventCollision: preventCollision, compaction: keepPlaces{}}
	switch {
	case allowOverlap:
	case kind == compactVertical:
		c.compaction = vertical
	case kind == compactHorizontal:
		c.compaction = horizontal
	}
	return c
}

var defaultCompactor = newCompactor(compactVertical, false, false)
