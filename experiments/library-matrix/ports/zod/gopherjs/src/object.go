package main

import "github.com/gopherjs/gopherjs/js"

type field struct {
	key    string
	schema *schema
}

// objectKind is Zod's interpreted object parser.
type objectKind struct {
	leaf
	fields   []field
	keySet   map[string]struct{}
	catchall *schema
}

func newObjectKind(fields []field, catchall *schema) *objectKind {
	keySet := make(map[string]struct{}, len(fields))
	for _, f := range fields {
		keySet[f.key] = struct{}{}
	}
	return &objectKind{fields: fields, keySet: keySet, catchall: catchall}
}

func (k *objectKind) has(key string) bool {
	_, ok := k.keySet[key]
	return ok
}

func (k *objectKind) parts() ([]*schema, bool) {
	parts := make([]*schema, 0, len(k.fields)+1)
	for _, f := range k.fields {
		parts = append(parts, f.schema)
	}
	if k.catchall != nil {
		parts = append(parts, k.catchall)
	}
	return parts, true
}

func (k *objectKind) findPropValues() propValues {
	props := propValues{}
	for _, f := range k.fields {
		values := f.schema.values()
		if values == nil {
			continue
		}
		if f.schema.optin() != required {
			values = values.with(undefinedLiteral)
		}
		props[f.key] = values
	}
	return props
}

func (k *objectKind) parseParts(s *schema, p *payload, ctx *context) *payload {
	input := p.value
	if !isObject(input) {
		return s.invalidType(p, "object")
	}
	output := newObject()
	p.value = ctx.alloc(input, output)
	for _, f := range k.fields {
		if f.key != "__proto__" {
			parseProperty(p, output, f.key, input, f.schema, ctx)
		}
	}
	if k.catchall != nil {
		k.parseCatchall(s, p, output, input, ctx)
	}
	return p
}

func parseProperty(p *payload, output *js.Object, key string, input *js.Object, property *schema, ctx *context) {
	optin := property.optin()
	isOptionalOut := property.isOptionalOut()
	result := property.run(newPayload(input.Get(key)), ctx)
	present := hasKey(input, key)
	failed := result.failed()
	if !present && isOptionalOut && (optin == optional || failed && optin != required) {
		return
	}
	if failed {
		p.adopt(name(key), result.issues)
	}
	if !present && optin == required {
		if !failed {
			missing := invalidType{expected: "nonoptional"}
			p.fail(&issue{details: missing, input: js.Undefined, path: []pathKey{name(key)}})
		}
	} else if result.value != js.Undefined || present || optin == defaulted && !isOptionalOut {
		output.Set(key, result.value)
	}
}

func (k *objectKind) parseCatchall(s *schema, p *payload, output, input *js.Object, ctx *context) {
	_, isNever := k.catchall.kind.(neverKind)
	var unrecognized []string
	for _, key := range keysOf(input) {
		switch {
		case k.has(key):
		case isNever:
			unrecognized = append(unrecognized, key)
		case key != "__proto__":
			parseProperty(p, output, key, input, k.catchall, ctx)
		}
	}
	if len(unrecognized) > 0 {
		p.fail(&issue{details: unrecognizedKeys{unrecognized}, input: input, inst: s.params, resume: resumes})
	}
}
