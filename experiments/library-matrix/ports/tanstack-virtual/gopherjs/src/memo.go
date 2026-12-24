package main

// deps is a pointer to the dependencies of one memo, compared by identity.
type deps[D any] interface {
	comparable
	same(D) bool
}

// memo is the `memo` of virtual-core: the result stays until one of the dependencies changes
// identity.
type memo[D deps[D], R any] struct {
	deps   D
	result R
}

// changed stores the dependencies and reports whether the result has to be computed again.
func (m *memo[D, R]) changed(next D) bool {
	var none D
	if m.deps != none && m.deps.same(next) {
		return false
	}
	m.deps = next
	return true
}
