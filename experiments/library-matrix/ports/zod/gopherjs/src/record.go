package main

import "github.com/gopherjs/gopherjs/js"

var numericKey = newRegExp(`^-?\d+(?:\.\d+)?$`, "")

// recordKind is Zod's record parser.
type recordKind struct {
	leaf
	key, value *schema
}

func (k *recordKind) parts() ([]*schema, bool) { return []*schema{k.key, k.value}, true }

func (k *recordKind) parseParts(s *schema, p *payload, ctx *context) *payload {
	input := p.value
	if !isObject(input) || !isPlain(input) {
		return s.invalidType(p, "record")
	}
	values := k.key.values()
	output := newObject()
	p.value = ctx.alloc(input, output)
	if values != nil {
		k.parseListed(s, p, output, input, ctx, values)
	} else {
		k.parseOpen(s, p, output, input, ctx)
	}
	return p
}

// parseListed handles a key schema that lists its keys: each must be there and no other may.
func (k *recordKind) parseListed(s *schema, p *payload, output, input *js.Object, ctx *context, values *literalSet) {
	known := map[string]struct{}{}
	for _, l := range values.order {
		var path pathKey
		var key string
		switch l := l.(type) {
		case string:
			path, key = name(l), l
		case float64:
			path, key = index(l), numberText(l)
		default:
			continue
		}
		known[key] = struct{}{}
		if key == "__proto__" {
			continue
		}
		value := literalValue(l)
		if result := k.key.run(newPayload(value), ctx); result.failed() {
			failKey(s, p, result, path, value)
		} else {
			k.store(p, output, input, ctx, result.value, key, path)
		}
	}
	var unrecognized []string
	for _, key := range keysOf(input) {
		if _, ok := known[key]; !ok {
			unrecognized = append(unrecognized, key)
		}
	}
	if len(unrecognized) > 0 {
		p.fail(&issue{details: unrecognizedKeys{unrecognized}, input: input, inst: s.params, resume: resumes})
	}
}

func (k *recordKind) parseOpen(s *schema, p *payload, output, input *js.Object, ctx *context) {
	for _, key := range ownKeysOf(input) {
		if key == "__proto__" || !isEnumerable(input, key) {
			continue
		}
		value := jsText(key)
		result := k.key.run(newPayload(value), ctx)
		if numericKey.Call("test", value).Bool() && result.failed() {
			if retry := k.key.run(newPayload(jsNumber(numberOf(value))), ctx); !retry.failed() {
				result = retry
			}
		}
		if result.failed() {
			failKey(s, p, result, name(key), value)
		} else {
			k.store(p, output, input, ctx, result.value, key, name(key))
		}
	}
}

func failKey(s *schema, p *payload, result *payload, key pathKey, input *js.Object) {
	p.fail(&issue{details: invalidKey{result.finish()}, input: input, inst: s.params, path: []pathKey{key}})
}

// store parses the value of a key and stores it under the key that the key schema gave.
func (k *recordKind) store(p *payload, output, input *js.Object, ctx *context, outputKey *js.Object, key string, path pathKey) {
	stored := textOf(outputKey)
	if stored == "__proto__" {
		return
	}
	result := k.value.run(newPayload(input.Get(key)), ctx)
	if result.failed() {
		p.adopt(path, result.issues)
	}
	output.Set(stored, result.value)
}
