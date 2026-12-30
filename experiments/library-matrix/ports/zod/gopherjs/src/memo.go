// Zod's memoizer: a recursive container parses each input object once per call, which is what lets cyclic input end.
// A container that is not recursive takes its memo out on the first parse.

package main

import "github.com/gopherjs/gopherjs/js"

// memoEntry is the output of an input object. finished tells if the container is complete, and with it issues.
type memoEntry struct {
	output   *js.Object
	issues   []*issue
	finished bool
}

// bucket has the entries by input object. A WeakMap holds JavaScript values, so it holds the index of the entry.
type bucket struct {
	index   *js.Object
	entries []*memoEntry
}

func (b *bucket) get(input *js.Object) *memoEntry {
	if i := b.index.Call("get", input); i != js.Undefined {
		return b.entries[i.Int()]
	}
	return nil
}

func (b *bucket) add(input, output *js.Object) *memoEntry {
	entry := &memoEntry{output: output}
	b.index.Call("set", input, len(b.entries))
	b.entries = append(b.entries, entry)
	return entry
}

// context is what one safeParse call shares: Zod's ctx with the memoizer's state on it.
type context struct {
	buckets   map[*schema]*bucket
	backEdges *js.Object
	// handoff is set right before a container parses and cleared right after, so that alloc registers only for the
	// visit in progress.
	handoff *bucket
	open    []*memoEntry
}

func (ctx *context) bucket(s *schema) *bucket {
	if ctx.buckets == nil {
		ctx.buckets = map[*schema]*bucket{}
	}
	b := ctx.buckets[s]
	if b == nil {
		b = &bucket{index: js.Global.Get("WeakMap").New()}
		ctx.buckets[s] = b
	}
	return b
}

// alloc registers the empty output of the container that is being parsed.
func (ctx *context) alloc(input, output *js.Object) *js.Object {
	if b := ctx.handoff; b != nil {
		ctx.handoff = nil
		ctx.open = append(ctx.open, b.add(input, output))
	}
	return output
}

func (ctx *context) recall(p *payload, entry *memoEntry) *payload {
	p.value = entry.output
	if entry.finished {
		p.issues = append(p.issues, cloneIssues(entry.issues)...)
		return p
	}
	p.memo = true
	if ctx.backEdges == nil {
		ctx.backEdges = js.Global.Get("WeakSet").New()
	}
	ctx.backEdges.Call("add", entry.output)
	return p
}

// guard stops a transform that would read a container before it is finished.
func (ctx *context) guard(value *js.Object) {
	if ctx.backEdges != nil && ctx.backEdges.Call("has", value).Bool() {
		panic("Cannot parse a reference cycle that closes through a transform")
	}
}

// container is a kind whose values have parts.
type container interface {
	facts
	parseParts(s *schema, p *payload, ctx *context) *payload
}

type memoState int

const (
	unknown memoState = iota
	rechecked
	memoizing
	detached
)

// memoized is a container with the memoizer in front of it.
type memoized struct {
	container
	state       memoState
	lastContext *context
	lastBucket  *bucket
}

func (m *memoized) parse(s *schema, p *payload, ctx *context) *payload {
	if m.state == unknown || m.state == rechecked {
		m.settle(s.recursion(map[*schema]bool{}))
	}
	if m.state == detached || !isReference(p.value) {
		return m.parseParts(s, p, ctx)
	}
	if m.lastContext != ctx {
		m.lastContext, m.lastBucket = ctx, ctx.bucket(s)
	}
	if entry := m.lastBucket.get(p.value); entry != nil {
		return ctx.recall(p, entry)
	}
	ctx.handoff = m.lastBucket
	depth := len(ctx.open)
	result := m.parseParts(s, p, ctx)
	ctx.handoff = nil
	// A container that rejected its input outright allocated nothing.
	if last := len(ctx.open) - 1; last >= depth {
		entry := ctx.open[last]
		ctx.open = ctx.open[:last]
		entry.issues, entry.finished = cloneIssues(result.issues), true
	}
	return result
}

func (m *memoized) settle(answer recursion) {
	switch {
	case answer == notRecursive:
		m.state = detached
	case answer == assumedRecursive && m.state == unknown:
		m.state = rechecked
	default:
		m.state = memoizing
	}
}
