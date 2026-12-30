package model

// Value is an attribute value, or a part of the JSON form of documents and steps. It is one of
// Null, Bool, Number, String, Array and *Object; nil stands for no value at all. All numbers of the
// program are integers.
type Value interface{ isValue() }

type (
	Null   struct{}
	Bool   bool
	Number int
	String Text
	Array  []Value
)

// Object is a map of values by name. Go maps have no order, so the names are kept in the order they
// were set.
type Object struct {
	names  []string
	values map[string]Value
}

type Field struct {
	Name  string
	Value Value
}

func (Null) isValue()    {}
func (Bool) isValue()    {}
func (Number) isValue()  {}
func (String) isValue()  {}
func (Array) isValue()   {}
func (*Object) isValue() {}

// Str makes a String from a Go string.
func Str(s string) String { return String(NewText(s)) }

func NewObject(fields ...Field) *Object {
	o := &Object{values: map[string]Value{}}
	for _, field := range fields {
		o.Set(field.Name, field.Value)
	}
	return o
}

// Set replaces the field in its place, or adds it at the end.
func (o *Object) Set(name string, value Value) {
	if _, ok := o.values[name]; !ok {
		o.names = append(o.names, name)
	}
	o.values[name] = value
}

// Get returns nil when there is no such field, or no object.
func (o *Object) Get(name string) Value {
	if o == nil {
		return nil
	}
	return o.values[name]
}

// Names returns the names of the fields in their order.
func (o *Object) Names() []string { return o.names }

// Name returns the field as a Go string, and whether it is a string.
func (o *Object) Name(field string) (string, bool) {
	text, ok := o.Get(field).(String)
	return Text(text).String(), ok
}

// With returns a copy in which the field is set.
func (o *Object) With(name string, value Value) *Object {
	changed := NewObject()
	for _, known := range o.names {
		changed.Set(known, o.values[known])
	}
	changed.Set(name, value)
	return changed
}

// Equal compares objects without regard to the order of their fields.
func (o *Object) Equal(other *Object) bool {
	if o == other {
		return true
	}
	if len(o.names) != len(other.names) {
		return false
	}
	for _, name := range o.names {
		if value := other.values[name]; value == nil || !equalValues(o.values[name], value) {
			return false
		}
	}
	return true
}

func equalValues(a, b Value) bool {
	switch a := a.(type) {
	case Null:
		_, ok := b.(Null)
		return ok
	case Bool:
		b, ok := b.(Bool)
		return ok && a == b
	case Number:
		b, ok := b.(Number)
		return ok && a == b
	case String:
		b, ok := b.(String)
		return ok && Text(a).Equal(Text(b))
	case Array:
		b, ok := b.(Array)
		if !ok || len(a) != len(b) {
			return false
		}
		for i := range a {
			if !equalValues(a[i], b[i]) {
				return false
			}
		}
		return true
	case *Object:
		b, ok := b.(*Object)
		return ok && a.Equal(b)
	}
	return false
}

// typeName is the name that AttributeSpec.Validate uses for the type of a value.
func typeName(value Value) string {
	switch value.(type) {
	case Null:
		return "null"
	case Bool:
		return "boolean"
	case Number:
		return "number"
	case String:
		return "string"
	}
	return "object"
}
