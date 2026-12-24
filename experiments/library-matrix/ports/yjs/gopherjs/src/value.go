package main

type valueKind uint8

const (
	kindUndefined valueKind = iota
	kindNull
	kindBool
	kindNumber
	kindString
	kindArray
	kindObject
	kindType
)

// Value is what a shared type holds: the plain data of an "any" content, or another shared type.
// The kind says which fields are used.
type Value struct {
	kind    valueKind
	boolean bool
	number  float64
	str     string
	// keys are the keys of an object, unique and in insertion order; items are its values, or the
	// elements of an array.
	keys  []string
	items []*Value
	typ   *Type
}

var undefinedValue = &Value{kind: kindUndefined}

func boolValue(b bool) *Value        { return &Value{kind: kindBool, boolean: b} }
func numberValue(n float64) *Value   { return &Value{kind: kindNumber, number: n} }
func stringValue(s string) *Value    { return &Value{kind: kindString, str: s} }
func arrayValue(vs ...*Value) *Value { return &Value{kind: kindArray, items: vs} }
func typeValue(t *Type) *Value       { return &Value{kind: kindType, typ: t} }
