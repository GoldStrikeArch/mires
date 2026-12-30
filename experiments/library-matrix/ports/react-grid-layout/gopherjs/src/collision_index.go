package main

import (
	"math"
	"slices"
)

// core/interaction/DragCollisionIndex.

// An indexEntry is an item's place in the index; order is the one in the layout.
type indexEntry struct {
	item         *layoutItem
	order, index int
	maxEnd       float64
}

// A collisionIndex holds the items sorted along the compaction axis, with the largest end up to each
// of them, so that a search can start behind the items that end too early.
type collisionIndex struct {
	axis         axis
	isSorted     bool
	isSearchable bool
	entries      []*indexEntry
	byItem       map[*layoutItem][]*indexEntry
}

func newCollisionIndex(items []*layoutItem, kind compactType) *collisionIndex {
	ci := &collisionIndex{
		isSorted:     kind != compactNone,
		isSearchable: kind != compactNone,
		entries:      make([]*indexEntry, len(items)),
		byItem:       make(map[*layoutItem][]*indexEntry, len(items)),
	}
	if kind == compactHorizontal {
		ci.axis = horizontal
	}
	for order, item := range items {
		entry := &indexEntry{item: item, order: order, index: order}
		ci.entries[order] = entry
		ci.byItem[item] = append(ci.byItem[item], entry)
		ci.checkCoordinates(item)
	}
	if ci.isSorted {
		ci.sortAlongAxis()
	}
	ci.refresh(0, len(ci.entries))
	return ci
}

func (ci *collisionIndex) sortAlongAxis() {
	slices.SortStableFunc(ci.entries, func(a, b *indexEntry) int { return ci.axis.compare(a.item, b.item) })
}

// checkCoordinates notes a coordinate that is not finite: it breaks the order binary search needs.
func (ci *collisionIndex) checkCoordinates(item *layoutItem) {
	if !isFinite(item.x) || !isFinite(item.y) {
		ci.isSearchable = false
	}
}

// refresh recomputes from start; past shifted, it stops once the maxima agree.
func (ci *collisionIndex) refresh(start, shifted int) {
	maxEnd := math.Inf(-1)
	if start > 0 {
		maxEnd = ci.entries[start-1].maxEnd
	}
	for n := start; n < len(ci.entries); n++ {
		entry := ci.entries[n]
		if end := ci.axis.end(entry.item); math.IsNaN(end) {
			maxEnd = infinity
		} else if end > maxEnd {
			maxEnd = end
		}
		if n > shifted && entry.maxEnd == maxEnd {
			return
		}
		entry.maxEnd = maxEnd
		entry.index = n
	}
}

func (ci *collisionIndex) replace(item, copied *layoutItem, slots []*layoutItem) {
	occurrences, ok := ci.byItem[item]
	if !ok {
		return
	}
	for _, entry := range occurrences {
		entry.item = copied
		slots[entry.order] = copied
	}
	delete(ci.byItem, item)
	ci.byItem[copied] = occurrences
}

func (ci *collisionIndex) update(item *layoutItem) {
	ci.checkCoordinates(item)
	occurrences, ok := ci.byItem[item]
	switch {
	case !ci.isSorted || !ok:
	case ci.isSearchable:
		ci.reinsert(occurrences)
	default:
		slices.SortFunc(ci.entries, func(a, b *indexEntry) int { return a.order - b.order })
		ci.sortAlongAxis()
		ci.refresh(0, len(ci.entries))
	}
}

func (ci *collisionIndex) reinsert(occurrences []*indexEntry) {
	start, end := len(ci.entries), 0
	for n := len(occurrences) - 1; n >= 0; n-- {
		index := occurrences[n].index
		start, end = min(start, index), max(end, index)
		ci.entries = slices.Delete(ci.entries, index, index+1)
	}
	for _, entry := range occurrences {
		slot := ci.slotOf(entry)
		ci.entries = slices.Insert(ci.entries, slot, entry)
		start, end = min(start, slot), max(end, slot)
	}
	ci.refresh(start, end+len(occurrences))
}

// slotOf is the place of an entry that is not in the index; the order in the layout decides ties.
func (ci *collisionIndex) slotOf(entry *indexEntry) int {
	low, high := 0, len(ci.entries)
	for low < high {
		mid := (low + high) >> 1
		sign := ci.axis.compare(ci.entries[mid].item, entry.item)
		if sign < 0 || sign == 0 && ci.entries[mid].order < entry.order {
			low = mid + 1
		} else {
			high = mid
		}
	}
	return low
}

// firstReaching is the index of the first entry up to which an item ends after start.
func (ci *collisionIndex) firstReaching(start float64) int {
	low, high := 0, len(ci.entries)
	for low < high {
		mid := (low + high) >> 1
		if ci.entries[mid].maxEnd <= start {
			low = mid + 1
		} else {
			high = mid
		}
	}
	return low
}

// next is the index of the first entry from n on that collides with the item, or -1.
func (ci *collisionIndex) next(item *layoutItem, n int) int {
	end := ci.axis.end(item)
	for ; n < len(ci.entries); n++ {
		other := ci.entries[n].item
		if ci.isSearchable && ci.axis.pos(other) >= end {
			return -1
		}
		if collides(other, item) {
			return n
		}
	}
	return -1
}

func (ci *collisionIndex) searchStart(item *layoutItem) int {
	start := ci.axis.pos(item)
	if ci.isSearchable && isFinite(start) && !math.IsNaN(ci.axis.end(item)) {
		return ci.firstReaching(start)
	}
	return 0
}

// collisions is a snapshot in sorted order; later moves only repair the index.
func (ci *collisionIndex) collisions(item *layoutItem) []*layoutItem {
	var found []*layoutItem
	for n := ci.next(item, ci.searchStart(item)); n >= 0; n = ci.next(item, n+1) {
		found = append(found, ci.entries[n].item)
	}
	return found
}

// first is the first collision in the order of the layout.
func (ci *collisionIndex) first(item *layoutItem) *layoutItem {
	var first *indexEntry
	for n := ci.next(item, ci.searchStart(item)); n >= 0; n = ci.next(item, n+1) {
		if entry := ci.entries[n]; first == nil || entry.order < first.order {
			first = entry
		}
	}
	if first == nil {
		return nil
	}
	return first.item
}
