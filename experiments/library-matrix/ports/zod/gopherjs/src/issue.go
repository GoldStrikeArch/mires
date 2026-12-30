// Issues and payloads.

package main

import "github.com/gopherjs/gopherjs/js"

// pathKey is a part of a path: an index or a name.
type pathKey interface {
	value() *js.Object
	mix(hash int32) int32
}

type index float64

type name string

func (i index) value() *js.Object { return jsNumber(float64(i)) }
func (n name) value() *js.Object  { return jsText(string(n)) }

// params is what the user passed to a schema or a check.
type params struct {
	error *string
	abort bool
}

// resumption is Zod's `continue`: an unsaid one aborts too, but only stops stops the length checks.
type resumption int

const (
	unsaid resumption = iota
	resumes
	stops
)

func resumeUnless(abort bool) resumption {
	if abort {
		return stops
	}
	return resumes
}

// issue is an issue on its way out of the parsers. inst is the schema or check that raised it, and schema the schema
// that check belongs to.
type issue struct {
	details details
	input   *js.Object
	inst    *params
	schema  *params
	path    []pathKey
	message *string
	resume  resumption
}

// zodIssue is an issue as safeParse reports it.
type zodIssue struct {
	details details
	path    []pathKey
	message string
}

// finish is Zod's finalizeIssue.
func (i *issue) finish() zodIssue {
	var message string
	switch {
	case i.message != nil:
		message = *i.message
	case i.inst != nil && i.inst.error != nil:
		message = *i.inst.error
	case i.schema != nil && i.schema.error != nil:
		message = *i.schema.error
	default:
		message = i.details.message(i.input)
	}
	return zodIssue{details: i.details, path: i.path, message: message}
}

type payload struct {
	value   *js.Object
	issues  []*issue
	aborted bool
	// memo tells that the value is a container that is still being parsed further up.
	memo bool
}

func newPayload(value *js.Object) *payload { return &payload{value: value} }

func (p *payload) failed() bool { return len(p.issues) > 0 }

func (p *payload) isAborted(start int) bool {
	if p.aborted {
		return true
	}
	for _, i := range p.issues[start:] {
		if i.resume != resumes {
			return true
		}
	}
	return false
}

func (p *payload) isExplicitlyAborted() bool {
	if p.aborted {
		return true
	}
	for _, i := range p.issues {
		if i.resume == stops {
			return true
		}
	}
	return false
}

func (p *payload) fail(i *issue) *payload {
	p.issues = append(p.issues, i)
	return p
}

// adopt takes over the issues of a child at the key: push(...prefixIssues(key, issues)).
func (p *payload) adopt(key pathKey, issues []*issue) {
	for _, i := range issues {
		i.path = append([]pathKey{key}, i.path...)
		p.issues = append(p.issues, i)
	}
}

func (p *payload) attachSchema(start int, schema *params) {
	for _, i := range p.issues[start:] {
		if i.schema == nil {
			i.schema = schema
		}
	}
}

func (p *payload) finish() []zodIssue {
	finished := make([]zodIssue, len(p.issues))
	for i, raised := range p.issues {
		finished[i] = raised.finish()
	}
	return finished
}

func cloneIssues(issues []*issue) []*issue {
	clones := make([]*issue, len(issues))
	for i, original := range issues {
		clone := *original
		clones[i] = &clone
	}
	return clones
}
