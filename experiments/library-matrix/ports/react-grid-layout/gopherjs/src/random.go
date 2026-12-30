package main

import "unicode/utf16"

// The generator and the hash of program.mjs.

// mulberry32 is a seeded generator of [0, 1).
type mulberry32 struct{ state uint32 }

func (m *mulberry32) next() float64 {
	m.state += 0x6d2b79f5
	t := (m.state ^ m.state>>15) * (1 | m.state)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

// below is a whole number below n.
func (m *mulberry32) below(n int) int { return int(m.next() * float64(n)) }

// A hash is a running hash of numbers, strings and layouts.
type hash int32

func (h *hash) add(next int) { *h = *h*31 + hash(next) }

// addText adds the UTF-16 units of the text, as JavaScript sees it.
func (h *hash) addText(text string) {
	for _, char := range text {
		if char < 0x10000 {
			h.add(int(char))
		} else {
			first, second := utf16.EncodeRune(char)
			h.add(int(first))
			h.add(int(second))
		}
	}
}

// addUnits adds a number of grid units: whole numbers or quarters. What is not finite counts as 0.
func (h *hash) addUnits(units float64) {
	if isFinite(units) {
		h.add(int(units * 4))
	} else {
		h.add(0)
	}
}

func (h *hash) addCell(x, y, width, height float64) {
	h.addUnits(x)
	h.addUnits(y)
	h.addUnits(width)
	h.addUnits(height)
}

func (h *hash) addItem(item *layoutItem) {
	if item == nil {
		h.add(-1)
	} else {
		h.addCell(item.x, item.y, item.w, item.h)
	}
}

func (h *hash) addPlaceholder(p *placeholder) {
	if p == nil {
		h.add(-1)
	} else {
		h.addCell(p.x, p.y, p.w, p.h)
	}
}

func (h *hash) addLayout(l *layout) {
	for _, item := range l.items {
		h.addText(item.i)
		h.addItem(item)
		flags := 0
		if item.static {
			flags += 2
		}
		if item.moved {
			flags++
		}
		h.add(flags)
	}
}
