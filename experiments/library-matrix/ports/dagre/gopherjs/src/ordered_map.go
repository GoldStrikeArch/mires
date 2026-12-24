package main

// orderedMap is a map from strings that iterates in insertion order, as a JavaScript Map does: a new
// value for a key that is present keeps its place, and a key that is deleted and set again moves to
// the end. The entries form a doubly linked list, so that a deletion takes constant time.
type orderedMap[V any] struct {
	index       map[string]*entry[V]
	first, last *entry[V]
}

type entry[V any] struct {
	key        string
	value      V
	prev, next *entry[V]
}

func newOrderedMap[V any]() *orderedMap[V] {
	return &orderedMap[V]{index: make(map[string]*entry[V])}
}

func (m *orderedMap[V]) size() int { return len(m.index) }

func (m *orderedMap[V]) has(key string) bool { return m.index[key] != nil }

// find returns the entry of a key, or nil.
func (m *orderedMap[V]) find(key string) *entry[V] { return m.index[key] }

// get returns the value of a key that is present.
func (m *orderedMap[V]) get(key string) V { return m.index[key].value }

func (m *orderedMap[V]) set(key string, value V) {
	if e := m.index[key]; e != nil {
		e.value = value
		return
	}
	e := &entry[V]{key: key, value: value, prev: m.last}
	m.index[key] = e
	if m.last == nil {
		m.first = e
	} else {
		m.last.next = e
	}
	m.last = e
}

func (m *orderedMap[V]) delete(key string) {
	e := m.index[key]
	if e == nil {
		return
	}
	delete(m.index, key)
	if e.prev == nil {
		m.first = e.next
	} else {
		e.prev.next = e.next
	}
	if e.next == nil {
		m.last = e.prev
	} else {
		e.next.prev = e.prev
	}
}

func (m *orderedMap[V]) keys() []string {
	keys := make([]string, m.size())
	i := 0
	for e := m.first; e != nil; e = e.next {
		keys[i] = e.key
		i++
	}
	return keys
}

func (m *orderedMap[V]) values() []V {
	values := make([]V, m.size())
	i := 0
	for e := m.first; e != nil; e = e.next {
		values[i] = e.value
		i++
	}
	return values
}

// valueOr returns the number stored for a key, or other for an absent key.
func valueOr(m *orderedMap[float64], key string, other float64) float64 {
	if e := m.index[key]; e != nil {
		return e.value
	}
	return other
}

// none is the type of labels and set members that carry nothing: always nil.
type none = *struct{}

// orderedSet is a set of strings in insertion order.
type orderedSet = orderedMap[none]

// stringSet is a set that is never iterated.
type stringSet map[string]bool
