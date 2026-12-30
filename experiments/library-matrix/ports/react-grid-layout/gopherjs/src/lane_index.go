package main

import (
	"math"
	"slices"
)

// core/compaction/cellIndex: the items of each column (or row), sorted by position.

const (
	maxIndexedColumns = 48
	minIndexedItems   = 32
	maxLanesPerItem   = 32
	maxSafeInteger    = 9007199254740991
)

// A laneIndex finds items by position in the lanes they cross. Items are numbered by their place in
// the layout.
type laneIndex struct {
	items   []*layoutItem
	axis    axis
	lanes   map[int][]int
	longest float64 // how far before a query an overlap can start
	stamp   int
	stamps  []int
}

func newLaneIndex(items []*layoutItem, axis axis, capacity int) *laneIndex {
	return &laneIndex{items: items, axis: axis, lanes: map[int][]int{}, stamps: make([]int, capacity)}
}

func isSafeInteger(value float64) bool { return isInteger(value) && math.Abs(value) <= maxSafeInteger }

// isIndexable tells whether an index covers these items: whole, unique and not too wide.
func isIndexable(items []*layoutItem, cols float64) bool {
	if len(items) < minIndexedItems || !isInteger(cols) || cols < 1 || cols > maxIndexedColumns {
		return false
	}
	ids := make(map[string]bool, len(items))
	maxBottom, totalH := 0.0, 0.0
	for _, item := range items {
		isWhole := isInteger(item.x) && isInteger(item.y) && isInteger(item.w) && isInteger(item.h)
		fits := item.x >= 0 && item.y >= 0 && item.w >= 1 && item.h >= 1 && item.w <= cols && item.x+item.w <= maxIndexedColumns
		if ids[item.i] || !isWhole || !fits || !isSafeInteger(item.y+item.h) {
			return false
		}
		ids[item.i] = true
		maxBottom = max(maxBottom, item.y+item.h)
		totalH += item.h
		if !isSafeInteger(maxBottom + 2*totalH) {
			return false
		}
	}
	return true
}

func isIndexWorthwhile(items []*layoutItem, axis axis) bool {
	lanes, movable := 0.0, 0
	for _, item := range items {
		if !item.static {
			movable++
		}
		lanes += axis.crossSize(item)
	}
	return lanes <= float64(maxLanesPerItem*movable)
}

func (l *laneIndex) lanesOf(item *layoutItem) (first, end int) {
	first = int(l.axis.cross(item))
	return first, first + int(l.axis.crossSize(item))
}

// lowerBound is the first slot of the lane whose item starts at or after from.
func (l *laneIndex) lowerBound(lane []int, from float64) int {
	low, high := 0, len(lane)
	for low < high {
		mid := (low + high) >> 1
		if l.axis.pos(l.items[lane[mid]]) < from {
			low = mid + 1
		} else {
			high = mid
		}
	}
	return low
}

func (l *laneIndex) add(index int) {
	item := l.items[index]
	l.longest = max(l.longest, l.axis.size(item))
	for unit, end := l.lanesOf(item); unit < end; unit++ {
		lane := l.lanes[unit]
		l.lanes[unit] = slices.Insert(lane, l.lowerBound(lane, l.axis.pos(item)+1), index)
	}
}

func (l *laneIndex) remove(index int) {
	item := l.items[index]
	for unit, end := l.lanesOf(item); unit < end; unit++ {
		lane := l.lanes[unit]
		k := l.lowerBound(lane, l.axis.pos(item))
		for k < len(lane) && lane[k] != index {
			k++
		}
		if k < len(lane) {
			l.lanes[unit] = slices.Delete(lane, k, k+1)
		}
	}
}

// firstCollision is the colliding item with the lowest index.
func (l *laneIndex) firstCollision(query *layoutItem) *layoutItem {
	first := -1
	from, to := l.axis.pos(query), l.axis.end(query)
	for unit, end := l.lanesOf(query); unit < end; unit++ {
		lane := l.lanes[unit]
		for k := l.lowerBound(lane, from-l.longest+1); k < len(lane); k++ {
			item := l.items[lane[k]]
			if l.axis.pos(item) >= to {
				break
			}
			if l.axis.end(item) > from && (first < 0 || lane[k] < first) {
				first = lane[k]
			}
		}
	}
	if first < 0 {
		return nil
	}
	return l.items[first]
}

// collisionsAfter are the indices past after of the items that collide with the query, in order.
func (l *laneIndex) collisionsAfter(query *layoutItem, after int) []int {
	l.stamp++
	var found []int
	from, to := l.axis.pos(query), l.axis.end(query)
	for unit, end := l.lanesOf(query); unit < end; unit++ {
		lane := l.lanes[unit]
		for k := l.lowerBound(lane, from-l.longest+1); k < len(lane); k++ {
			index := lane[k]
			if l.axis.pos(l.items[index]) >= to {
				break
			}
			if index > after && l.axis.end(l.items[index]) > from && l.stamps[index] != l.stamp {
				l.stamps[index] = l.stamp
				found = append(found, index)
			}
		}
	}
	slices.Sort(found)
	return found
}

// stopPosition is where the query, which collides with nothing, stops on its way to 0: the first
// position that collides, so that the caller resolves it and pushes later items.
func (l *laneIndex) stopPosition(query *layoutItem) float64 {
	best := 0.0
	for unit, end := l.lanesOf(query); unit < end; unit++ {
		lane := l.lanes[unit]
		for k := l.lowerBound(lane, l.axis.pos(query)) - 1; k >= 0; k-- {
			item := l.items[lane[k]]
			if l.axis.pos(item)+l.longest <= best {
				break
			}
			best = max(best, l.axis.end(item))
		}
	}
	return max(0, best-1)
}
