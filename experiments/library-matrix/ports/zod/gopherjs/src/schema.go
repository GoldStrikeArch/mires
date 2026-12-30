package main

import "github.com/gopherjs/gopherjs/js"

// optin tells what a schema makes of an absent key.
type optin int

const (
	required optin = iota
	optional
	defaulted
)

// facts are what a schema's kind knows about it. A schema keeps the answers.
type facts interface {
	// parts returns the schemas inside this one, or false when they are not resolved yet.
	parts() ([]*schema, bool)
	findOptin() optin
	findOptionalOut() bool
	findValues() *literalSet
	findPropValues() propValues
}

type kind interface {
	facts
	parse(s *schema, p *payload, ctx *context) *payload
}

// leaf has the facts of a schema without parts, for kinds to embed.
type leaf struct{}

func (leaf) parts() ([]*schema, bool)   { return nil, true }
func (leaf) findOptin() optin           { return required }
func (leaf) findOptionalOut() bool      { return false }
func (leaf) findValues() *literalSet    { return nil }
func (leaf) findPropValues() propValues { return nil }

type schema struct {
	kind
	params *params
	checks []check

	optinProp       lazyProp[optin]
	optionalOutProp lazyProp[bool]
	valuesProp      lazyProp[*literalSet]
	propValuesProp  lazyProp[propValues]
	recursive       recursion
}

func newSchema(k kind, p *params, checks []check) *schema {
	return &schema{kind: k, params: p, checks: checks}
}

func (s *schema) optin() optin { return s.optinProp.read(s.findOptin) }

// isOptionalOut is `optout === "optional"`: the output may lack the key.
func (s *schema) isOptionalOut() bool { return s.optionalOutProp.read(s.findOptionalOut) }

// values returns every value the schema accepts, or nil when that is not a finite list.
func (s *schema) values() *literalSet { return s.valuesProp.read(s.findValues) }

// propValues returns the finite lists of values of an object's fields, for discriminators.
func (s *schema) propValues() propValues { return s.propValuesProp.read(s.findPropValues) }

func (s *schema) run(p *payload, ctx *context) *payload {
	result := s.parse(s, p, ctx)
	if len(s.checks) == 0 || result.memo {
		return result
	}
	return s.runChecks(result)
}

func (s *schema) runChecks(p *payload) *payload {
	aborted := p.isAborted(0)
	for _, c := range s.checks {
		if length, ok := c.(lengthCheck); ok {
			if p.isExplicitlyAborted() || !length.applies(p) {
				continue
			}
		} else if aborted {
			continue
		}
		start := len(p.issues)
		c.run(p)
		if len(p.issues) == start {
			continue
		}
		p.attachSchema(start, s.params)
		aborted = aborted || p.isAborted(start)
	}
	return p
}

func (s *schema) fail(p *payload, d details) *payload {
	return p.fail(&issue{details: d, input: p.value, inst: s.params})
}

func (s *schema) invalidType(p *payload, expected string) *payload {
	return s.fail(p, invalidType{expected: expected})
}

func (s *schema) safeParse(value *js.Object) *payload {
	return s.run(newPayload(value), &context{})
}

// recursion tells how sure the walk is that a schema contains itself; the surest answer of the parts wins.
type recursion int

const (
	unasked recursion = iota
	notRecursive
	assumedRecursive
	provenRecursive
)

// recursion is Zod's isRecursive: whether the schema's parts lead back to it.
func (s *schema) recursion(stack map[*schema]bool) recursion {
	if s.recursive != unasked {
		return s.recursive
	}
	if stack[s] {
		return provenRecursive
	}
	stack[s] = true
	result := notRecursive
	parts, resolved := s.parts()
	if !resolved {
		result = assumedRecursive
	}
	for _, part := range parts {
		if result == provenRecursive {
			break
		}
		if answer := part.recursion(stack); answer > result {
			result = answer
		}
	}
	delete(stack, s)
	// An assumed answer must not outlive the resolution that settles it.
	if result != assumedRecursive {
		s.recursive = result
	}
	return result
}
