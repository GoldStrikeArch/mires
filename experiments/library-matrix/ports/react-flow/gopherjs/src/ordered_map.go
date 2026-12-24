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

func (m *orderedMap[V]) clone() *orderedMap[V] {
	copied := newOrderedMap[V]()
	for e := m.first; e != nil; e = e.next {
		copied.set(e.key, e.value)
	}
	return copied
}

func (m *orderedMap[V]) clear() {
	m.index = make(map[string]*entry[V])
	m.first, m.last = nil, nil
}

func (m *orderedMap[V]) size() int { return len(m.index) }

func (m *orderedMap[V]) has(key string) bool { return m.index[key] != nil }

// get returns the value of a key, or the zero value.
func (m *orderedMap[V]) get(key string) V {
	if e := m.index[key]; e != nil {
		return e.value
	}
	var zero V
	return zero
}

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
	keys := make([]string, 0, m.size())
	for e := m.first; e != nil; e = e.next {
		keys = append(keys, e.key)
	}
	return keys
}

// orderedSet is a set of strings in insertion order; its values are always nil.
type orderedSet = orderedMap[*struct{}]

// stringSet is a set that is never iterated.
type stringSet map[string]bool

func setOf(ids []string) stringSet {
	set := make(stringSet, len(ids))
	for _, id := range ids {
		set[id] = true
	}
	return set
}
