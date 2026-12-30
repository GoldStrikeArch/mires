// The primitives that enums, literals and discriminators hold, and sets of them.

package main

import "github.com/gopherjs/gopherjs/js"

// literal is a value as a map key, compared as Set compares: a string, a float64, a bool or a special.
type literal interface{}

type special int

const (
	undefinedLiteral special = iota
	nullLiteral
	// Neither objects nor strings with unpaired surrogates occur in schema sets.
	outsideDomain
)

func literalOf(value *js.Object) literal {
	switch typeOf(value) {
	case typeString:
		text := value.String()
		if jsText(text) != value {
			return outsideDomain
		}
		return text
	case typeNumber:
		return value.Float()
	case typeBoolean:
		return value.Bool()
	case typeUndefined:
		return undefinedLiteral
	}
	if value == nil {
		return nullLiteral
	}
	return outsideDomain
}

func literalValue(l literal) *js.Object {
	switch l := l.(type) {
	case string:
		return jsText(l)
	case float64:
		return jsNumber(l)
	case bool:
		return js.InternalObject(l)
	}
	if l == nullLiteral {
		return nil
	}
	return js.Undefined
}

// literalSet is a JavaScript Set: Go's map has no order, so a list keeps it.
type literalSet struct {
	members map[literal]struct{}
	order   []literal
}

func newLiteralSet(values ...literal) *literalSet {
	s := &literalSet{members: map[literal]struct{}{}}
	s.add(values...)
	return s
}

func (s *literalSet) has(value literal) bool {
	_, ok := s.members[value]
	return ok
}

func (s *literalSet) add(values ...literal) {
	for _, value := range values {
		if !s.has(value) {
			s.members[value] = struct{}{}
			s.order = append(s.order, value)
		}
	}
}

func (s *literalSet) remove(value literal) {
	if !s.has(value) {
		return
	}
	delete(s.members, value)
	for i, member := range s.order {
		if member == value {
			s.order = append(s.order[:i], s.order[i+1:]...)
			return
		}
	}
}

// with returns a copy that has the value too.
func (s *literalSet) with(value literal) *literalSet {
	extended := newLiteralSet(s.order...)
	extended.add(value)
	return extended
}

// propValues holds the finite lists of values of an object's fields. Nothing reads its order.
type propValues map[string]*literalSet
