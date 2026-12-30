// Unions, plain and discriminated.

package main

import "fmt"

// alternatives has the facts of both unions.
type alternatives struct {
	leaf
	options []*schema
}

func (a *alternatives) parts() ([]*schema, bool) { return a.options, true }

func (a *alternatives) findOptin() optin {
	result := required
	for _, option := range a.options {
		if answer := option.optin(); answer > result {
			result = answer
		}
	}
	return result
}

func (a *alternatives) findOptionalOut() bool {
	for _, option := range a.options {
		if option.isOptionalOut() {
			return true
		}
	}
	return false
}

func (a *alternatives) findValues() *literalSet {
	all := newLiteralSet()
	for _, option := range a.options {
		values := option.values()
		if values == nil {
			return nil
		}
		all.add(values.order...)
	}
	return all
}

type unionKind struct{ alternatives }

func (k *unionKind) parse(s *schema, p *payload, ctx *context) *payload {
	if len(k.options) == 1 {
		return k.options[0].run(p, ctx)
	}
	var results []*payload
	for _, option := range k.options {
		result := option.run(newPayload(p.value), ctx)
		if !result.failed() {
			return result
		}
		results = append(results, result)
	}
	return k.handleResults(s, p, results)
}

// handleResults runs when no option matched. One that only failed checks which do not abort still gives the result.
func (k *unionKind) handleResults(s *schema, p *payload, results []*payload) *payload {
	var usable []*payload
	for _, result := range results {
		if !result.isAborted(0) {
			usable = append(usable, result)
		}
	}
	if len(usable) == 1 {
		return usable[0]
	}
	errors := make([][]zodIssue, len(results))
	for i, result := range results {
		errors[i] = result.finish()
	}
	return s.fail(p, invalidUnion{errors})
}

type discriminatedUnionKind struct {
	alternatives
	discriminator string
	// byValue is Zod's discriminatorMap, made on first use. nil marks a value that more than one option claims.
	byValue map[literal]*schema
	order   []literal
}

func newDiscriminatedUnionKind(discriminator string, options []*schema) *discriminatedUnionKind {
	for i, option := range options {
		m, ok := option.kind.(*memoized)
		if !ok {
			continue
		}
		if object, ok := m.container.(*objectKind); ok && !object.has(discriminator) {
			panicOption(i)
		}
	}
	return &discriminatedUnionKind{alternatives: alternatives{options: options}, discriminator: discriminator}
}

func panicOption(i int) {
	panic(fmt.Sprintf("Invalid discriminated union option at index %q", fmt.Sprint(i)))
}

func (k *discriminatedUnionKind) mapOptions() {
	byValue := map[literal]*schema{}
	for i, option := range k.options {
		values := option.propValues()[k.discriminator]
		if values == nil || len(values.order) == 0 {
			panicOption(i)
		}
		for _, value := range values.order {
			if _, ok := byValue[value]; !ok {
				byValue[value] = option
				k.order = append(k.order, value)
			} else if value == undefinedLiteral {
				byValue[value] = nil
			} else {
				panic(fmt.Sprintf("Duplicate discriminator value %q", textOf(literalValue(value))))
			}
		}
	}
	k.byValue = byValue
}

func (k *discriminatedUnionKind) findPropValues() propValues {
	props := propValues{}
	omittable := 0
	for i, option := range k.options {
		own := option.propValues()
		if len(own) == 0 {
			panicOption(i)
		}
		if values := own[k.discriminator]; values != nil && values.has(undefinedLiteral) {
			omittable++
		}
		for key, values := range own {
			if props[key] == nil {
				props[key] = newLiteralSet()
			}
			props[key].add(values.order...)
		}
	}
	if values := props[k.discriminator]; omittable > 1 && values != nil {
		values.remove(undefinedLiteral)
	}
	return props
}

func (k *discriminatedUnionKind) parse(s *schema, p *payload, ctx *context) *payload {
	input := p.value
	if !isObject(input) {
		return s.invalidType(p, "object")
	}
	if k.byValue == nil {
		k.mapOptions()
	}
	if option := k.byValue[literalOf(input.Get(k.discriminator))]; option != nil {
		return option.run(p, ctx)
	}
	return p.fail(&issue{
		details: noMatchingDiscriminator{k.discriminator, k.claimed()},
		input:   input,
		inst:    s.params,
		path:    []pathKey{name(k.discriminator)},
	})
}

// claimed returns the values that belong to one option.
func (k *discriminatedUnionKind) claimed() []literal {
	var values []literal
	for _, value := range k.order {
		if k.byValue[value] != nil {
			values = append(values, value)
		}
	}
	return values
}
