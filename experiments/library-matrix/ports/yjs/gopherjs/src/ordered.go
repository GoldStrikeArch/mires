package main

type entry[K comparable, V any] struct {
	key   K
	value V
}

// orderedMap is a map that keeps its insertion order, which a Go map does not promise. The entries
// are read directly in loops.
type orderedMap[K comparable, V any] struct {
	index   map[K]*entry[K, V]
	entries []*entry[K, V]
}

func newOrderedMap[K comparable, V any]() *orderedMap[K, V] {
	return &orderedMap[K, V]{index: map[K]*entry[K, V]{}}
}

// get returns the zero value for a key that is not in the map.
func (m *orderedMap[K, V]) get(key K) V {
	e := m.index[key]
	if e == nil {
		var zero V
		return zero
	}
	return e.value
}

func (m *orderedMap[K, V]) has(key K) bool { return m.index[key] != nil }

func (m *orderedMap[K, V]) set(key K, value V) {
	if e := m.index[key]; e != nil {
		e.value = value
		return
	}
	e := &entry[K, V]{key, value}
	m.index[key] = e
	m.entries = append(m.entries, e)
}

func (m *orderedMap[K, V]) delete(key K) {
	e := m.index[key]
	if e == nil {
		return
	}
	delete(m.index, key)
	for i, other := range m.entries {
		if other == e {
			copy(m.entries[i:], m.entries[i+1:])
			m.entries[len(m.entries)-1] = nil
			m.entries = m.entries[:len(m.entries)-1]
			return
		}
	}
}
