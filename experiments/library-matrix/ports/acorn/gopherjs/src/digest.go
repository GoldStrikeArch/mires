// The digest: node counts by type and a hash over everything the walk reports.

package main

import (
	"math"
	"unicode/utf16"
)

const (
	hashBasis int32 = -2128831035 // 0x811c9dc5
	hashPrime int32 = 0x01000193

	two32 = 1 << 32
	two53 = 1 << 53
)

type digest struct {
	offsets offsetTable
	hash    int32
	nodes   int
	counts  [len(typeNames)]int
}

func newDigest(offsets offsetTable) *digest { return &digest{offsets: offsets, hash: hashBasis} }

func (d *digest) mix(value int32) { d.hash = (d.hash ^ value) * hashPrime }

// mixWhole mixes a whole number below 2^32.
func (d *digest) mixWhole(value float64) { d.mix(int32(uint32(value))) }

func (d *digest) units(text string) {
	length := int32(0)
	for i := 0; i < len(text); length++ {
		char := charAt(text, i)
		i += width(char)
		if char >= 0x10000 {
			lead, trail := utf16.EncodeRune(char)
			d.mix(lead)
			length++
			char = trail
		}
		d.mix(char)
	}
	d.mix(length + 1)
}

func (d *digest) span(s *span) {
	start, end := int32(d.offsets.utf16(s.start)), int32(d.offsets.utf16(s.end))
	d.mix(start)
	d.mix(end)
	if s.loc != nil {
		for _, at := range [...]*position{s.loc.start, s.loc.end} {
			d.mix(int32(at.line))
			d.mix(int32(at.column))
		}
	}
	if s.hasRange {
		d.mix(start)
		d.mix(end)
	}
}

func (d *digest) node(n *node) {
	ordinal := n.data.nodeType()
	d.nodes++
	d.counts[ordinal]++
	d.mix(int32(ordinal) + 1)
	d.span(&n.span)
	n.data.fields(d)
}

func (d *digest) comment(c *comment) {
	d.flag("block", c.block)
	d.span(&c.span)
	d.units(c.text)
}

// The fields of a node

func (d *digest) text(_, text string) { d.units(text) }

func (d *digest) optionalText(_ string, text *string) {
	if text == nil {
		d.mix(0)
	} else {
		d.units(*text)
	}
}

func (d *digest) flag(_ string, value bool) {
	if value {
		d.mix(1)
	} else {
		d.mix(0)
	}
}

func (d *digest) child(_ string, child *node) {
	if child == nil {
		d.mix(0)
	} else {
		d.node(child)
	}
}

func (d *digest) list(name string, nodes []*node) {
	d.mix(int32(len(nodes)))
	for _, n := range nodes {
		d.child(name, n)
	}
}

func (d *digest) literal(value literalValue) {
	switch value := value.(type) {
	case nullValue:
		d.mix(0)
	case boolValue:
		d.mix(1)
		d.flag("value", bool(value))
	case numberValue:
		d.mix(2)
		d.number(float64(value))
	case stringValue:
		d.mix(3)
		d.units(string(value))
	case bigIntValue:
		d.mix(4)
		d.units(string(value))
	case *regExpValue:
		d.mix(5)
		d.units(value.pattern)
		d.units(value.flags)
		d.flag("value", value.valid)
	}
}

// number mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be.
func (d *digest) number(value float64) {
	if math.IsInf(value, 1) {
		d.mix(-1)
		return
	}
	scale := int32(0)
	for ; value >= two53; scale++ {
		value /= two32
	}
	for ; value != 0 && value < 1; scale-- {
		value *= two32
	}
	whole := math.Floor(value)
	d.mix(scale)
	d.mixWhole(math.Floor(whole / two32))
	d.mixWhole(math.Mod(whole, two32))
	if value != whole {
		high := (value - whole) * two32
		d.mixWhole(math.Floor(high))
		d.mixWhole((high - math.Floor(high)) * two32)
	}
}
