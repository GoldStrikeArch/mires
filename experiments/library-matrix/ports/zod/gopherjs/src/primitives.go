// Schemas without parts.

package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

// coerced converts with String or Number. An object without a primitive value makes them throw, and stays as it is.
func coerced(value *js.Object, conversion string) (result *js.Object) {
	defer func() {
		if recover() != nil {
			result = value
		}
	}()
	return js.Global.Call(conversion, value)
}

type stringKind struct {
	leaf
	coerce bool
}

func (k stringKind) parse(s *schema, p *payload, _ *context) *payload {
	if k.coerce {
		p.value = coerced(p.value, "String")
	}
	if isString(p.value) {
		return p
	}
	return s.invalidType(p, "string")
}

type numberKind struct {
	leaf
	coerce bool
}

func (k numberKind) parse(s *schema, p *payload, _ *context) *payload {
	if k.coerce {
		p.value = coerced(p.value, "Number")
	}
	if !isNumber(p.value) {
		return s.invalidType(p, "number")
	}
	if number := p.value.Float(); math.IsNaN(number) || math.IsInf(number, 0) {
		return s.fail(p, invalidType{expected: "number", received: textOf(p.value)})
	}
	return p
}

type booleanKind struct {
	leaf
	coerce bool
}

func (k booleanKind) parse(s *schema, p *payload, _ *context) *payload {
	if k.coerce {
		p.value = js.Global.Call("Boolean", p.value)
	}
	if typeOf(p.value) == typeBoolean {
		return p
	}
	return s.invalidType(p, "boolean")
}

// nothingKind accepts null or undefined.
type nothingKind struct {
	leaf
	accepted *js.Object
	name     string
}

func (k nothingKind) findValues() *literalSet { return newLiteralSet(literalOf(k.accepted)) }

func (k nothingKind) parse(s *schema, p *payload, _ *context) *payload {
	if p.value == k.accepted {
		return p
	}
	return s.invalidType(p, k.name)
}

// anyKind is both any and unknown.
type anyKind struct{ leaf }

func (anyKind) parse(_ *schema, p *payload, _ *context) *payload { return p }

type neverKind struct{ leaf }

func (neverKind) parse(s *schema, p *payload, _ *context) *payload { return s.invalidType(p, "never") }

type literalKind struct {
	leaf
	literals []literal
	set      *literalSet
}

func newLiteralKind(literals []literal) literalKind {
	return literalKind{literals: literals, set: newLiteralSet(literals...)}
}

// newEnumKind makes an object from the list as z.enum does, whose order puts integer names first.
func newEnumKind(names *js.Object) literalKind {
	entries := newObject()
	for _, key := range stringsOf(names) {
		entries.Set(key, key)
	}
	literals := []literal{}
	for _, key := range keysOf(entries) {
		literals = append(literals, key)
	}
	return newLiteralKind(literals)
}

func (k literalKind) findValues() *literalSet { return k.set }

func (k literalKind) parse(s *schema, p *payload, _ *context) *payload {
	if k.set.has(literalOf(p.value)) {
		return p
	}
	return s.fail(p, invalidValue{k.literals})
}

const (
	emailPattern = `^(?:[A-Za-z0-9_'+\-]+\.)*[A-Za-z0-9_'+\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$`
	uuidPattern  = `^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}` +
		`|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$`
)

func newPatternCheck(c *params, format, label, source string) patternCheck {
	pattern := newRegExp(source, "")
	return patternCheck{c, pattern, namedFormat(format, label, textOf(pattern))}
}

// newFormat makes a schema that is a check too: its own check runs before the others.
func newFormat(format string, c *params, checks []check) *schema {
	var k kind = stringKind{}
	var own check
	switch format {
	case "int":
		k, own = numberKind{}, safeInteger{c}
	case "email":
		own = newPatternCheck(c, "email", "email address", emailPattern)
	case "uuid":
		own = newPatternCheck(c, "uuid", "UUID", uuidPattern)
	case "url":
		own = urlCheck{c}
	}
	return newSchema(k, c, append([]check{own}, checks...))
}
