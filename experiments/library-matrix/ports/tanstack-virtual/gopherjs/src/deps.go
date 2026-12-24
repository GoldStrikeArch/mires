package main

// The dependency lists of the six memos.

type measurementOptions struct {
	count              int
	paddingStart       float64
	scrollMargin       float64
	getItemKey         *keyExtractor
	enabled            bool
	lanes              int
	laneAssignmentMode laneAssignmentMode
	gap                float64
}

func (a *measurementOptions) same(b *measurementOptions) bool {
	return a.count == b.count && a.paddingStart == b.paddingStart && a.scrollMargin == b.scrollMargin &&
		a.getItemKey == b.getItemKey && a.enabled == b.enabled && a.lanes == b.lanes &&
		a.laneAssignmentMode == b.laneAssignmentMode && a.gap == b.gap
}

type measurementDeps struct {
	options *measurementOptions
	version int
}

func (a *measurementDeps) same(b *measurementDeps) bool {
	return a.options == b.options && a.version == b.version
}

type rangeDeps struct {
	measurements *measurements
	outerSize    float64
	scrollOffset float64
	lanes        int
	listEnd      float64
	trailing     float64
}

func (a *rangeDeps) same(b *rangeDeps) bool {
	return a.measurements == b.measurements && a.outerSize == b.outerSize && a.scrollOffset == b.scrollOffset &&
		a.lanes == b.lanes && a.listEnd == b.listEnd && a.trailing == b.trailing
}

// notifyDeps has -1 for both indices without a range.
type notifyDeps struct {
	isScrolling          bool
	startIndex, endIndex int
}

func (a *notifyDeps) same(b *notifyDeps) bool {
	return a.isScrolling == b.isScrolling && a.startIndex == b.startIndex && a.endIndex == b.endIndex
}

type indexDeps struct {
	rangeExtractor       *rangeExtractor
	overscan             int
	count                int
	startIndex, endIndex int
	lanes                int
}

func (a *indexDeps) same(b *indexDeps) bool {
	return a.rangeExtractor == b.rangeExtractor && a.overscan == b.overscan && a.count == b.count &&
		a.startIndex == b.startIndex && a.endIndex == b.endIndex && a.lanes == b.lanes
}

// itemDeps holds the memo results themselves: slices have no identity in Go.
type itemDeps struct {
	indexes      *indexList
	measurements *measurements
	hold         float64
}

func (a *itemDeps) same(b *itemDeps) bool {
	return a.indexes == b.indexes && a.measurements == b.measurements && a.hold == b.hold
}

type indexList struct{ indexes []int }

// measurements has the start and size of every row in flat, its key in keys, its item in items once
// it was read, and the indices of the rows with an item in built.
type measurements struct {
	flat  []float64
	keys  []int
	items []*VirtualItem
	built []int
}

// itemAt reads the item of a row and builds it on the first read.
func (m *measurements) itemAt(index int) *VirtualItem {
	if item := m.items[index]; item != nil {
		return item
	}
	start, size := m.flat[index*2], m.flat[index*2+1]
	item := &VirtualItem{index, m.keys[index], start, size, start + size, 0}
	m.items[index] = item
	m.built = append(m.built, index)
	return item
}
