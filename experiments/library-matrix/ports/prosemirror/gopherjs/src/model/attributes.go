package model

import "strings"

// attribute is a declared attribute of a node or mark type.
type attribute struct {
	fallback Value    // nil for a required attribute.
	types    []string // nil when all types are valid.
}

// attributes holds the declared attributes by name, and the names in the order of the spec.
type attributes struct {
	names  []string
	byName map[string]*attribute
}

func newAttributes(specs []AttributeSpec) *attributes {
	a := &attributes{byName: map[string]*attribute{}}
	for _, spec := range specs {
		declared := &attribute{fallback: spec.Default}
		if spec.Validate != "" {
			declared.types = strings.Split(spec.Validate, "|")
		}
		a.names = append(a.names, spec.Name)
		a.byName[spec.Name] = declared
	}
	return a
}

func (a *attributes) hasRequired() bool {
	for _, name := range a.names {
		if a.byName[name].fallback == nil {
			return true
		}
	}
	return false
}

// defaults returns the values that all nodes without attributes of their own share, or nil if one is
// required.
func (a *attributes) defaults() *Object {
	values := NewObject()
	for _, name := range a.names {
		declared := a.byName[name]
		if declared.fallback == nil {
			return nil
		}
		values.Set(name, declared.fallback)
	}
	return values
}

func (a *attribute) validate(owner, name string, value Value) error {
	found := typeName(value)
	for _, valid := range a.types {
		if valid == found {
			return nil
		}
	}
	if a.types == nil {
		return nil
	}
	return newError(ValidationError, "Expected value of type ", strings.Join(a.types, ","),
		" for attribute ", name, " on type ", owner, ", got ", found)
}

// compute fills in the defaults. Without any given values, every attribute is null, which only a
// validation can reject.
func (a *attributes) compute(owner string, given *Object) (*Object, error) {
	values := NewObject()
	for _, name := range a.names {
		declared, value := a.byName[name], given.Get(name)
		if given == nil {
			value = Null{}
		}
		switch {
		case value != nil:
			if err := declared.validate(owner, name, value); err != nil {
				return nil, err
			}
		case declared.fallback != nil:
			value = declared.fallback
		default:
			return nil, NewRangeError("No value supplied for attribute ", name)
		}
		values.Set(name, value)
	}
	return values, nil
}

// check returns an error for undeclared attributes and for values of the wrong type.
func (a *attributes) check(owner, kind string, values *Object) error {
	for _, name := range values.names {
		if a.byName[name] == nil {
			return NewRangeError("Unsupported attribute ", name, " for ", kind, " of type ", owner)
		}
	}
	for _, name := range a.names {
		value := values.Get(name)
		if value == nil {
			value = Null{}
		}
		if err := a.byName[name].validate(owner, name, value); err != nil {
			return err
		}
	}
	return nil
}
