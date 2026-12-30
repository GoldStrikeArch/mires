package main

type propState int

const (
	unread propState = iota
	reading
	known
)

// broke tells if the computation in progress read a fact that is itself being computed.
var broke bool

// lazyProp is Zod's defineLazyInternal: a fact about a schema, computed on first read and then kept. A recursive read
// gives the zero value, and what was computed from it is not kept.
type lazyProp[T any] struct {
	state propState
	value T
}

func (p *lazyProp[T]) read(compute func() T) T {
	switch p.state {
	case known:
		return p.value
	case reading:
		broke = true
		var none T
		return none
	}
	p.state = reading
	outer := broke
	broke = false
	value := compute()
	if broke {
		p.state = unread
	} else {
		p.state, p.value = known, value
	}
	broke = broke || outer
	return value
}
