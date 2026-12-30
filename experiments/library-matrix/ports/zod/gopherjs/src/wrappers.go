// Schemas around another schema.

package main

import "github.com/gopherjs/gopherjs/js"

// wrapper has the facts of the inner schema, for kinds to embed.
type wrapper struct {
	leaf
	inner *schema
}

func (w wrapper) parts() ([]*schema, bool) { return []*schema{w.inner}, true }
func (w wrapper) findOptin() optin         { return w.inner.optin() }
func (w wrapper) findOptionalOut() bool    { return w.inner.isOptionalOut() }
func (w wrapper) findValues() *literalSet  { return w.inner.values() }

func (w wrapper) atLeastOptional() optin {
	if w.inner.optin() == defaulted {
		return defaulted
	}
	return optional
}

func (w wrapper) valuesWith(value literal) *literalSet {
	if values := w.inner.values(); values != nil {
		return values.with(value)
	}
	return nil
}

type optionalKind struct{ wrapper }

func (k optionalKind) findOptin() optin        { return k.atLeastOptional() }
func (k optionalKind) findOptionalOut() bool   { return true }
func (k optionalKind) findValues() *literalSet { return k.valuesWith(undefinedLiteral) }

func (k optionalKind) parse(_ *schema, p *payload, ctx *context) *payload {
	if p.value != js.Undefined {
		return k.inner.run(p, ctx)
	}
	if k.inner.optin() == defaulted {
		if result := k.inner.run(newPayload(p.value), ctx); !result.failed() {
			p.value = result.value
		}
	}
	return p
}

type nullableKind struct{ wrapper }

func (k nullableKind) findValues() *literalSet { return k.valuesWith(nullLiteral) }

func (k nullableKind) parse(_ *schema, p *payload, ctx *context) *payload {
	if p.value == nil {
		return p
	}
	return k.inner.run(p, ctx)
}

type defaultKind struct {
	wrapper
	value *js.Object
}

func (k defaultKind) findOptin() optin      { return defaulted }
func (k defaultKind) findOptionalOut() bool { return false }

func (k defaultKind) parse(_ *schema, p *payload, ctx *context) *payload {
	if p.value != js.Undefined {
		p = k.inner.run(p, ctx)
	}
	if p.value == js.Undefined {
		p.value = shallowClone(k.value)
	}
	return p
}

// catchKind gives catchValue the finished issues, as Zod does.
type catchKind struct {
	wrapper
	catchValue func(issues []zodIssue) *js.Object
}

func (k catchKind) findOptin() optin { return k.atLeastOptional() }

func (k catchKind) parse(_ *schema, p *payload, ctx *context) *payload {
	result := k.inner.run(newPayload(p.value), ctx)
	if result.failed() {
		p.value = k.catchValue(result.finish())
		return p
	}
	p.value = result.value
	p.memo = p.memo || result.memo
	return p
}

type transformKind struct {
	leaf
	change func(value *js.Object, p *payload) *js.Object
}

func (k transformKind) findOptin() optin { return optional }

func (k transformKind) parse(_ *schema, p *payload, ctx *context) *payload {
	ctx.guard(p.value)
	p.value = k.change(p.value, p)
	return p
}

type pipeKind struct {
	leaf
	in, out *schema
}

func (k pipeKind) parts() ([]*schema, bool)   { return []*schema{k.in, k.out}, true }
func (k pipeKind) findOptin() optin           { return k.in.optin() }
func (k pipeKind) findOptionalOut() bool      { return k.out.isOptionalOut() }
func (k pipeKind) findValues() *literalSet    { return k.in.values() }
func (k pipeKind) findPropValues() propValues { return k.in.propValues() }

func (k pipeKind) parse(_ *schema, p *payload, ctx *context) *payload {
	left := k.in.run(p, ctx)
	for _, i := range left.issues {
		if _, ok := i.details.(unrecognizedKeys); !ok {
			left.aborted = true
			return left
		}
	}
	return k.out.run(&payload{value: left.value, issues: left.issues}, ctx)
}

type lazyKind struct {
	leaf
	getter func() *schema
	cached *schema
}

func (k *lazyKind) inner() *schema {
	if k.cached == nil {
		k.cached = k.getter()
	}
	return k.cached
}

func (k *lazyKind) parts() ([]*schema, bool) {
	if k.cached == nil {
		return nil, false
	}
	return []*schema{k.cached}, true
}

func (k *lazyKind) findOptin() optin           { return k.inner().optin() }
func (k *lazyKind) findOptionalOut() bool      { return k.inner().isOptionalOut() }
func (k *lazyKind) findPropValues() propValues { return k.inner().propValues() }

func (k *lazyKind) parse(_ *schema, p *payload, ctx *context) *payload { return k.inner().run(p, ctx) }
