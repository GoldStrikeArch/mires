// The GopherJS port of the seeded program of libraries/immutable/reference.mjs. The input is read
// through *js.Object, and GopherJS converts the rows to JS arrays.
package main

import (
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

type settings struct {
	seed, salt, stride, keys, mapOps, listOps, keep int32
	keyStyle                                        string
	detail                                          bool
}

type random struct{ state int32 }

// next is mulberry32.
func (r *random) next() float64 {
	r.state += 0x6d2b79f5
	state := uint32(r.state)
	t := (state ^ state>>15) * (1 | state)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (r *random) int(n int32) int32 { return int32(r.next() * float64(n)) }

func mix(hash, value int32) int32 { return hash*31 + value }

func textHash(text string) int32 {
	hash := int32(0)
	for i := 0; i < len(text); i++ {
		hash = mix(hash, int32(text[i]))
	}
	return hash
}

// keySource makes the keys of a run and hashes them for the result.
type keySource[K hashKey] interface {
	key(n int32) K
	keyHash(key K) int32
}

type textKeys struct{ salt int32 }

func (s textKeys) key(n int32) textKey       { return textKey("k" + strconv.FormatInt(int64(n)+int64(s.salt), 10)) }
func (s textKeys) keyHash(key textKey) int32 { return textHash(string(key)) }

// collidingKeys all have the same length and the same hash: "Aa" and "BB" hash alike.
type collidingKeys struct{ salt int32 }

func (s collidingKeys) key(n int32) textKey {
	text := "s" + strconv.Itoa(int(s.salt)) + "-"
	for bit := uint32(0); bit < 8; bit++ {
		if n>>bit&1 != 0 {
			text += "BB"
		} else {
			text += "Aa"
		}
	}
	return textKey(text)
}
func (s collidingKeys) keyHash(key textKey) int32 { return textHash(string(key)) }

type numberKeys struct{ stride, salt int32 }

func (s numberKeys) key(n int32) numberKey       { return numberKey(n*s.stride + s.salt) }
func (s numberKeys) keyHash(key numberKey) int32 { return int32(key) }

type increment struct{}

func (increment) update(value int32) int32 { return value + 1 }

// orderHash hashes the entries in their iteration order.
type orderHash[K hashKey, S keySource[K]] struct {
	source S
	order  int32
}

func (o *orderHash[K, S]) visit(key K, value int32) {
	o.order = mix(mix(o.order, o.source.keyHash(key)), value)
}

type row = interface{}

func runMap[K hashKey, S keySource[K]](in *settings, source S, r *random, out []row) []row {
	m := &Map[K]{}
	var versions []*Map[K]
	found := int32(0)
	for i := int32(0); i < in.mapOps; i++ {
		x := r.next()
		if x < 0.6 {
			m = m.set(source.key(r.int(in.keys)), i)
		} else if x < 0.8 {
			m = m.remove(source.key(r.int(in.keys)))
		} else if x < 0.95 {
			found = mix(found, m.get(source.key(r.int(in.keys)), -1))
		} else if x < 0.99 {
			m = updateKey(m, source.key(r.int(in.keys)), 0, increment{})
		} else {
			draft := m.beginMutations()
			for j := int32(0); j < 32; j++ {
				if j%4 == 3 {
					draft.remove(source.key(r.int(in.keys)))
				} else {
					draft.set(source.key(r.int(in.keys)), i+j)
				}
			}
			m = m.endMutations(draft)
		}
		if in.keep > 0 && i%in.keep == 0 {
			versions = append(versions, m)
		}
		if in.detail {
			out = append(out, []row{m.size, found})
		}
	}
	versions = append(versions, m)
	for _, version := range versions {
		hits := 0
		for j := 0; j < 16; j++ {
			if version.has(source.key(r.int(in.keys))) {
				hits++
			}
		}
		out = append(out, []row{version.size, hits})
	}
	order := &orderHash[K, S]{source: source}
	forEach(m, order)
	return append(out, []row{m.size, found, order.order})
}

func randomValue(l *List, r *random) int32 {
	if l.size == 0 {
		return -1
	}
	return l.get(r.int(l.size), -1)
}

func runList(in *settings, r *random, out []row) []row {
	l := emptyList()
	var versions []*List
	found := int32(0)
	for i := int32(0); i < in.listOps; i++ {
		x := r.next()
		if x < 0.5 {
			l = l.push(i + in.salt)
		} else if x < 0.75 {
			if l.size > 0 {
				l = l.set(r.int(l.size), i-in.salt)
			}
		} else if x < 0.9 {
			found = mix(found, randomValue(l, r))
		} else if x < 0.94 {
			l = l.pop()
		} else if x < 0.97 {
			l = l.unshift(-i - in.salt)
		} else if x < 0.99 {
			l = l.shift()
		} else if x < 0.995 {
			begin := r.int(3)
			end := l.size - r.int(3)
			l = l.slice(begin, end)
		} else {
			draft := l.beginMutations()
			for j := int32(0); j < 32; j++ {
				draft.push(i + j)
			}
			l = l.endMutations(draft)
		}
		if in.keep > 0 && i%in.keep == 0 {
			versions = append(versions, l)
		}
		if in.detail {
			out = append(out, []row{l.size, found})
		}
	}
	versions = append(versions, l)
	for _, version := range versions {
		sample := int32(0)
		for j := 0; j < 16; j++ {
			sample = mix(sample, randomValue(version, r))
		}
		out = append(out, []row{version.size, sample})
	}
	order := int32(0)
	for it := l.iterator(); it.next(); {
		order = mix(order, it.value())
	}
	return append(out, []row{l.size, found, order})
}

func run(input *js.Object) []row {
	number := func(name string) int32 { return int32(input.Get(name).Int()) }
	in := &settings{
		seed: number("seed"), salt: number("salt"), stride: number("stride"), keys: number("keys"),
		mapOps: number("mapOps"), listOps: number("listOps"), keep: number("keep"),
		keyStyle: input.Get("keyStyle").String(), detail: input.Get("detail").Bool(),
	}
	r := &random{in.seed}
	var out []row
	switch in.keyStyle {
	case "int":
		out = runMap[numberKey](in, numberKeys{in.stride, in.salt}, r, out)
	case "collide":
		out = runMap[textKey](in, collidingKeys{in.salt}, r, out)
	default:
		out = runMap[textKey](in, textKeys{in.salt}, r, out)
	}
	return runList(in, r, out)
}

func main() { js.Module.Get("exports").Set("run", run) }
