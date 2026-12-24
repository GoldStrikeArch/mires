package main

import "github.com/gopherjs/gopherjs/js"

type VirtualItem struct {
	index            int
	key              int
	start, size, end float64
	lane             int
}

type visibleRange struct{ startIndex, endIndex int }

type extent struct{ startIndex, endIndex, overscan, count, lanes int }

type rect struct{ width, height float64 }

type laneAssignmentMode int

const (
	laneEstimate laneAssignmentMode = iota
	laneMeasured
)

// The default extractors are values behind pointers, for the memo chain compares their identity.
type keyExtractor struct{ name string }

func (*keyExtractor) key(index int) int { return index }

type rangeExtractor struct{ name string }

func (*rangeExtractor) extract(r *extent) []int {
	overscan := r.overscan * max(r.lanes, 1)
	start := max(r.startIndex-overscan, 0)
	end := min(r.endIndex+overscan, r.count-1)
	indexes := make([]int, end-start+1)
	for k := range indexes {
		indexes[k] = start + k
	}
	return indexes
}

var (
	defaultKeyExtractor   = &keyExtractor{"defaultKeyExtractor"}
	defaultRangeExtractor = &rangeExtractor{"defaultRangeExtractor"}
)

// config is what the caller passes on every render. A nil field is absent.
type config struct {
	count            int
	getScrollElement func() *js.Object
	estimateSize     func(int) float64
	overscan         *int
	initialOffset    *float64
	onChange         func(instance *Virtualizer, sync bool)
}

// options has the defaults of virtual-core with the caller's options.
type options struct {
	count                 int
	getScrollElement      func() *js.Object
	estimateSize          func(int) float64
	initialOffset         float64
	overscan              int
	paddingStart          float64
	paddingEnd            float64
	scrollPaddingStart    float64
	scrollPaddingEnd      float64
	getItemKey            *keyExtractor
	rangeExtractor        *rangeExtractor
	onChange              func(instance *Virtualizer, sync bool)
	initialRect           *rect
	scrollMargin          float64
	gap                   float64
	lanes                 int
	isScrollingResetDelay int
	enabled               bool
	laneAssignmentMode    laneAssignmentMode
}

func mergeOptions(c *config) *options {
	o := &options{
		count:                 c.count,
		getScrollElement:      c.getScrollElement,
		estimateSize:          c.estimateSize,
		overscan:              1,
		getItemKey:            defaultKeyExtractor,
		rangeExtractor:        defaultRangeExtractor,
		onChange:              c.onChange,
		initialRect:           &rect{},
		lanes:                 1,
		isScrollingResetDelay: 150,
		enabled:               true,
		laneAssignmentMode:    laneEstimate,
	}
	if c.overscan != nil {
		o.overscan = *c.overscan
	}
	if c.initialOffset != nil {
		o.initialOffset = *c.initialOffset
	}
	if o.onChange == nil {
		o.onChange = func(*Virtualizer, bool) {}
	}
	return o
}
