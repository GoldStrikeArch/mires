// Builds the described schema with the combinators, as libraries/zod/program.mjs does.

package main

import "github.com/gopherjs/gopherjs/js"

type builder struct{ definitions map[string]*schema }

func newBuilder(descriptions *js.Object) *builder {
	b := &builder{definitions: map[string]*schema{}}
	if descriptions != js.Undefined {
		for _, f := range b.fields(descriptions) {
			b.definitions[f.key] = f.schema
		}
	}
	return b
}

func optionalText(d *js.Object, key string) string {
	if value := d.Get(key); value != js.Undefined {
		return value.String()
	}
	return ""
}

func buildParams(d *js.Object) *params {
	p := &params{abort: d.Get("abort").Bool()}
	if value := d.Get("message"); value != js.Undefined {
		message := value.String()
		p.error = &message
	}
	return p
}

func (b *builder) build(d *js.Object) *schema {
	p := buildParams(d)
	checks := buildChecks(d.Get("checks"))
	schemaOf := func(k kind) *schema { return newSchema(k, p, checks) }
	containerOf := func(c container) *schema { return newSchema(&memoized{container: c}, p, checks) }
	// These schemas take no message.
	plain := func(k kind) *schema { return newSchema(k, &params{}, checks) }
	child := func(key string) *schema { return b.build(d.Get(key)) }
	inner := func() wrapper { return wrapper{inner: child("inner")} }

	coerce := d.Get("coerce").Bool()
	switch schemaType := d.Get("type").String(); schemaType {
	case "string":
		return schemaOf(stringKind{coerce: coerce})
	case "number":
		return schemaOf(numberKind{coerce: coerce})
	case "boolean":
		return schemaOf(booleanKind{coerce: coerce})
	case "int", "email", "url", "uuid":
		return newFormat(schemaType, p, checks)
	case "null":
		return schemaOf(nothingKind{accepted: nil, name: "null"})
	case "undefined":
		return schemaOf(nothingKind{accepted: js.Undefined, name: "undefined"})
	case "any", "unknown":
		return plain(anyKind{})
	case "never":
		return schemaOf(neverKind{})
	case "literal":
		return schemaOf(newLiteralKind(literalsOf(d.Get("values"))))
	case "enum":
		return schemaOf(newEnumKind(d.Get("values")))
	case "array":
		return containerOf(newArrayKind(child("element"), checks))
	case "tuple":
		k := &tupleKind{items: b.buildAll(d.Get("items"))}
		if d.Get("rest") != js.Undefined {
			k.rest = child("rest")
		}
		return containerOf(k)
	case "object":
		return containerOf(newObjectKind(b.fields(d.Get("shape")), b.catchall(d)))
	case "record":
		return containerOf(&recordKind{key: child("key"), value: child("value")})
	case "union":
		return schemaOf(&unionKind{alternatives{options: b.buildAll(d.Get("options"))}})
	case "discriminatedUnion":
		return schemaOf(newDiscriminatedUnionKind(d.Get("discriminator").String(), b.buildAll(d.Get("options"))))
	case "intersection":
		return plain(&intersectionKind{left: child("left"), right: child("right")})
	case "optional":
		return plain(optionalKind{inner()})
	case "nullable":
		return plain(nullableKind{inner()})
	case "default":
		return plain(defaultKind{inner(), d.Get("value")})
	case "catch":
		value := d.Get("value")
		return plain(catchKind{inner(), func([]zodIssue) *js.Object { return value }})
	case "transform":
		return plain(transformKind{change: named(transforms, d)})
	case "pipe":
		return plain(pipeKind{in: child("in"), out: child("out")})
	case "ref":
		definition := d.Get("name").String()
		return plain(&lazyKind{getter: func() *schema { return b.definitions[definition] }})
	default:
		panic("unknown schema type " + schemaType)
	}
}

func (b *builder) buildAll(descriptions *js.Object) []*schema {
	schemas := make([]*schema, descriptions.Length())
	for i := range schemas {
		schemas[i] = b.build(descriptions.Index(i))
	}
	return schemas
}

func (b *builder) fields(descriptions *js.Object) []field {
	keys := keysOf(descriptions)
	fields := make([]field, len(keys))
	for i, key := range keys {
		fields[i] = field{key, b.build(descriptions.Get(key))}
	}
	return fields
}

func (b *builder) catchall(d *js.Object) *schema {
	if catchall := d.Get("catchall"); catchall != js.Undefined {
		return b.build(catchall)
	}
	switch optionalText(d, "mode") {
	case "strict":
		return newSchema(neverKind{}, &params{}, nil)
	case "loose":
		return newSchema(anyKind{}, &params{}, nil)
	}
	return nil
}

func literalsOf(values *js.Object) []literal {
	literals := make([]literal, values.Length())
	for i := range literals {
		literals[i] = literalOf(values.Index(i))
	}
	return literals
}

func buildChecks(descriptions *js.Object) []check {
	if descriptions == js.Undefined {
		return nil
	}
	checks := make([]check, descriptions.Length())
	for i := range checks {
		checks[i] = buildCheck(descriptions.Index(i))
	}
	return checks
}

func buildCheck(d *js.Object) check {
	p := buildParams(d)
	value := d.Get("value")
	switch checkName := d.Get("check").String(); checkName {
	case "minLength":
		return lengthCheck{params: p, limit: value.Float(), atLeast: true}
	case "maxLength":
		return lengthCheck{params: p, limit: value.Float(), atMost: true}
	case "length":
		return lengthCheck{params: p, limit: value.Float(), atLeast: true, atMost: true}
	case "regex":
		pattern := newRegExp(d.Get("pattern").String(), optionalText(d, "flags"))
		shown := textOf(pattern)
		return patternCheck{p, pattern, stringFormat("regex", "match pattern "+shown, "pattern", shown)}
	case "includes", "startsWith", "endsWith":
		return newPartCheck(checkName, value.String(), p)
	case "trim", "toLowerCase":
		return overwrite{checkName}
	case "gt", "gte":
		return greaterThan{p, value.Float(), checkName == "gte"}
	case "lt", "lte":
		return lessThan{p, value.Float(), checkName == "lte"}
	case "multipleOf":
		return multipleOf{p, value.Float()}
	case "refine":
		return refine{p, named(refinements, d), pathOf(d.Get("path"))}
	case "superRefine":
		return superRefine{named(superRefinements, d)}
	default:
		panic("unknown check " + checkName)
	}
}

func pathOf(keys *js.Object) []pathKey {
	if keys == js.Undefined {
		return nil
	}
	path := make([]pathKey, keys.Length())
	for i := range path {
		if key := keys.Index(i); isNumber(key) {
			path[i] = index(key.Float())
		} else {
			path[i] = name(key.String())
		}
	}
	return path
}
