// Package ordered has a map that keeps the order of insertion, like the maps of JavaScript, which a Go
// map does not.
package ordered

import (
	"maps"
	"slices"
)

type Map[V any] struct {
	positions map[string]int
	keys      []string
	values    []V
}

func New[V any]() *Map[V] { return &Map[V]{positions: map[string]int{}} }

func (m *Map[V]) Len() int { return len(m.keys) }

// Keys returns the keys in order. The map keeps the slice.
func (m *Map[V]) Keys() []string { return m.keys }

// Values returns the values in order. The map keeps the slice.
func (m *Map[V]) Values() []V { return m.values }

func (m *Map[V]) Has(key string) bool {
	_, ok := m.positions[key]
	return ok
}

func (m *Map[V]) Get(key string) (V, bool) {
	if position, ok := m.positions[key]; ok {
		return m.values[position], true
	}
	var none V
	return none, false
}

func (m *Map[V]) Set(key string, value V) {
	if position, ok := m.positions[key]; ok {
		m.values[position] = value
		return
	}
	m.positions[key] = len(m.keys)
	m.keys = append(m.keys, key)
	m.values = append(m.values, value)
}

func (m *Map[V]) Clone() *Map[V] {
	return &Map[V]{maps.Clone(m.positions), slices.Clone(m.keys), slices.Clone(m.values)}
}
