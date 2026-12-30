package main

import (
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

// The types of react-grid-layout. Grid units are floats: y may be infinite and authored geometry may
// be fractional.

// A handle is named by its compass directions.
type handle string

const (
	handleN  handle = "n"
	handleS  handle = "s"
	handleE  handle = "e"
	handleW  handle = "w"
	handleNE handle = "ne"
	handleNW handle = "nw"
	handleSE handle = "se"
	handleSW handle = "sw"
)

func (h handle) isNorth() bool { return h == handleN || h == handleNE || h == handleNW }
func (h handle) isSouth() bool { return h == handleS || h == handleSE || h == handleSW }
func (h handle) isEast() bool  { return h == handleE || h == handleNE || h == handleSE }
func (h handle) isWest() bool  { return h == handleW || h == handleNW || h == handleSW }

func (h handle) mirrored() handle {
	if h.isWest() {
		return handle(strings.Replace(string(h), "w", "e", 1))
	}
	return handle(strings.Replace(string(h), "e", "w", 1))
}

func (h handle) label() string {
	switch h {
	case handleN:
		return "Resize north"
	case handleS:
		return "Resize south"
	case handleE:
		return "Resize east"
	case handleW:
		return "Resize west"
	case handleNE:
		return "Resize northeast"
	case handleNW:
		return "Resize northwest"
	case handleSE:
		return "Resize southeast"
	default:
		return "Resize southwest"
	}
}

type cell struct{ x, y float64 }
type gridSize struct{ w, h float64 }

// A limit is a number of grid units or absent.
type limit struct {
	value float64
	isSet bool
}

func limitOf(value float64) limit { return limit{value, true} }

func (l limit) or(fallback float64) float64 {
	if l.isSet {
		return l.value
	}
	return fallback
}

// limits are the size limits of an item. They do not change, so items share them.
type limits struct{ minW, maxW, minH, maxH limit }

var noLimits = &limits{}

// An override replaces a setting of the grid for one item.
type override uint8

const (
	inherit override = iota
	disabled
	enabled
)

func overrideOf(setting bool) override {
	if setting {
		return enabled
	}
	return disabled
}

func (o override) or(setting bool) bool { return o == enabled || (o == inherit && setting) }

// A layoutItem is shared and mutable, as in the original: compaction moves the items of its input.
type layoutItem struct {
	i             string
	x, y, w, h    float64
	limits        *limits
	moved         bool
	static        bool
	draggable     override
	resizable     override
	bounded       override
	resizeHandles []handle     // nil for those of the grid
	constraints   []constraint // applied after those of the grid
}

func (item *layoutItem) clone() *layoutItem {
	copied := *item
	return &copied
}

// isFixed tells whether nothing can move the item: a static item may be draggable all the same.
func (item *layoutItem) isFixed() bool { return item.static && item.draggable != enabled }

// identity gives a Go record one JS object, by which React knows it.
type identity struct{ object *js.Object }

func (id *identity) of(record any) *js.Object {
	if id.object == nil {
		id.object = js.MakeWrapper(record)
	}
	return id.object
}

// A layout is a list with an identity.
type layout struct {
	items []*layoutItem
	id    identity
}

func (l *layout) js() *js.Object { return l.id.of(l) }

// copied returns a new layout with the same items.
func (l *layout) copied() *layout {
	return &layout{items: append(make([]*layoutItem, 0, len(l.items)+1), l.items...)}
}

func (l *layout) find(id string) *layoutItem {
	for _, item := range l.items {
		if item.i == id {
			return item
		}
	}
	return nil
}

func (l *layout) index(item *layoutItem) int {
	for n, other := range l.items {
		if other == item {
			return n
		}
	}
	return -1
}

type compactType uint8

const (
	compactVertical compactType = iota
	compactHorizontal
	compactNone
)

// A compaction is comparable, unlike a function.
type compaction interface {
	compact(input *layout, cols float64) *layout
}

type compactor struct {
	kind                           compactType
	allowOverlap, preventCollision bool
	compaction
	id identity
}

func (c *compactor) js() *js.Object {
	if c == nil {
		return nil
	}
	return c.id.of(c)
}

func (c *compactor) same(other *compactor) bool {
	return c == other || c.kind == other.kind && c.allowOverlap == other.allowOverlap &&
		c.preventCollision == other.preventCollision && c.compaction == other.compaction
}

type direction uint8

const (
	ltr direction = iota
	rtl
)

// spacing is a number of horizontal and vertical pixels.
type spacing struct {
	x, y float64
	id   identity
}

func (s *spacing) js() *js.Object { return s.id.of(s) }

type geometry struct {
	cols, maxRows, rowHeight, containerWidth float64
	margin, containerPadding                 *spacing
	direction                                direction
}

// Pixels.
type point struct{ left, top float64 }
type extent struct{ width, height float64 }
type rect struct{ left, top, width, height float64 }

type placeholder struct {
	i          string
	x, y, w, h float64
	id         identity
}

func placeholderOf(item *layoutItem) *placeholder {
	return &placeholder{i: item.i, x: item.x, y: item.y, w: item.w, h: item.h}
}

func (p *placeholder) js() *js.Object {
	if p == nil {
		return nil
	}
	return p.id.of(p)
}

func (p *placeholder) same(other *placeholder) bool {
	return p.i == other.i && p.x == other.x && p.y == other.y && p.w == other.w && p.h == other.h
}
