// Arrays and tuples.

package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

func storeItem(p *payload, output *js.Object, i int, result *payload) {
	if result.failed() {
		p.adopt(index(i), result.issues)
	}
	output.SetIndex(i, result.value)
}

type arrayKind struct {
	leaf
	element *schema
	// caps are the leading length checks with a maximum, Zod's sizeCaps: a later check may rewrite the value.
	caps []lengthCheck
	cap  float64
}

func newArrayKind(element *schema, checks []check) *arrayKind {
	k := &arrayKind{element: element, cap: math.Inf(1)}
	for _, c := range checks {
		length, ok := c.(lengthCheck)
		if !ok {
			break
		}
		if length.atMost {
			k.caps = append(k.caps, length)
			k.cap = math.Min(k.cap, length.limit)
		}
	}
	return k
}

func (k *arrayKind) parts() ([]*schema, bool) { return []*schema{k.element}, true }

func (k *arrayKind) parseParts(s *schema, p *payload, ctx *context) *payload {
	input := p.value
	if !isArray(input) {
		return s.invalidType(p, "array")
	}
	length := input.Length()
	if float64(length) > k.cap {
		return k.failSize(s, p, float64(length))
	}
	output := arrayOfLength(length)
	p.value = ctx.alloc(input, output)
	for i := 0; i < length; i++ {
		storeItem(p, output, i, k.element.run(newPayload(input.Index(i)), ctx))
	}
	return p
}

// failSize is Zod's capSize: an oversized array fails its size check before any element is parsed.
func (k *arrayKind) failSize(s *schema, p *payload, length float64) *payload {
	for _, c := range k.caps {
		if length > c.limit {
			start := len(p.issues)
			c.run(p)
			if len(p.issues) > start {
				p.issues[start].resume = stops
			}
			p.attachSchema(start, s.params)
			break
		}
	}
	return p
}

type tupleKind struct {
	leaf
	items []*schema
	rest  *schema
}

func (k *tupleKind) parts() ([]*schema, bool) {
	if k.rest == nil {
		return k.items, true
	}
	return append(append([]*schema{}, k.items...), k.rest), true
}

// optionalStart returns the first index from which every item may be absent.
func (k *tupleKind) optionalStart(omittable func(item *schema) bool) int {
	start := len(k.items)
	for start > 0 && omittable(k.items[start-1]) {
		start--
	}
	return start
}

func (k *tupleKind) parseParts(s *schema, p *payload, ctx *context) *payload {
	input := p.value
	if !isArray(input) {
		return s.invalidType(p, "tuple")
	}
	output := newArray()
	p.value = ctx.alloc(input, output)
	length := input.Length()
	optinStart := k.optionalStart(func(item *schema) bool { return item.optin() != required })
	optoutStart := k.optionalStart((*schema).isOptionalOut)
	if k.rest == nil && length < optinStart {
		limits := bound{origin: "array", limit: float64(optinStart), inclusive: true}
		return p.fail(&issue{details: tooSmall{limits}, input: input, inst: s.params})
	}
	if k.rest == nil && length > len(k.items) {
		limits := bound{origin: "array", limit: float64(len(k.items)), inclusive: true}
		p.fail(&issue{details: tooBig{limits}, input: input, inst: s.params})
	}
	results := make([]*payload, len(k.items))
	for i, item := range k.items {
		value := js.Undefined
		if i < length {
			value = input.Index(i)
		}
		results[i] = item.run(newPayload(value), ctx)
	}
	if k.rest != nil {
		for i := len(k.items); i < length; i++ {
			storeItem(p, output, i, k.rest.run(newPayload(input.Index(i)), ctx))
		}
	}
	return k.finish(p, output, results, length, optoutStart)
}

// finish is Zod's handleTupleResults: an absent optional tail is cut off instead of filled.
func (k *tupleKind) finish(p *payload, output *js.Object, results []*payload, length, optoutStart int) *payload {
	for i, result := range results {
		if i >= length && i >= optoutStart && (k.items[i].optin() == optional || result.failed()) {
			output.Set("length", i)
			break
		}
		storeItem(p, output, i, result)
	}
	for last := output.Length() - 1; last >= length; last-- {
		if !k.items[last].isOptionalOut() || output.Index(last) != js.Undefined {
			break
		}
		output.Set("length", last)
	}
	return p
}
