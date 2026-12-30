// Zod's intersection, with mergeValues.

package main

import (
	"fmt"

	"github.com/gopherjs/gopherjs/js"
)

// conflict is the path at which the two sides differ.
type conflict struct{ path []interface{} }

func (c *conflict) below(key interface{}) *conflict {
	return &conflict{append([]interface{}{key}, c.path...)}
}

func mergeValues(a, b *js.Object) (*js.Object, *conflict) {
	switch {
	case a == b:
		return a, nil
	case isObject(a) && isObject(b) && isPlain(a) && isPlain(b):
		return mergeFields(a, b)
	case isArray(a) && isArray(b) && a.Length() == b.Length():
		return mergeItems(a, b)
	}
	return nil, &conflict{}
}

func mergedKeys(object *js.Object) []string {
	var keys []string
	for _, key := range keysOf(object) {
		if key != "__proto__" {
			keys = append(keys, key)
		}
	}
	return keys
}

func contains(keys []string, key string) bool {
	for _, candidate := range keys {
		if candidate == key {
			return true
		}
	}
	return false
}

func mergeFields(a, b *js.Object) (*js.Object, *conflict) {
	aKeys, bKeys := mergedKeys(a), mergedKeys(b)
	merged := newObject()
	for _, key := range aKeys {
		merged.Set(key, a.Get(key))
	}
	for _, key := range bKeys {
		merged.Set(key, b.Get(key))
	}
	for _, key := range aKeys {
		if !contains(bKeys, key) {
			continue
		}
		value, conflict := mergeValues(a.Get(key), b.Get(key))
		if conflict != nil {
			return nil, conflict.below(key)
		}
		merged.Set(key, value)
	}
	return merged, nil
}

func mergeItems(a, b *js.Object) (*js.Object, *conflict) {
	merged := newArray()
	for i := 0; i < a.Length(); i++ {
		value, conflict := mergeValues(a.Index(i), b.Index(i))
		if conflict != nil {
			return nil, conflict.below(i)
		}
		merged.Call("push", value)
	}
	return merged, nil
}

type intersectionKind struct {
	leaf
	left, right *schema
}

func (k *intersectionKind) parts() ([]*schema, bool) { return []*schema{k.left, k.right}, true }

func (k *intersectionKind) parse(_ *schema, p *payload, ctx *context) *payload {
	input := p.value
	left := k.left.run(newPayload(input), ctx)
	right := k.right.run(newPayload(input), ctx)
	reconcileKeys(p, left, right)
	merged, conflict := mergeValues(left.value, right.value)
	if conflict == nil {
		p.value = merged
	} else if !p.isAborted(0) {
		panic(fmt.Sprint("Unmergable intersection. Error path: ", conflict.path))
	}
	return p
}

// side is a bit for each side of the intersection that rejected a key. It counts as rejected only when both did.
type side int

const (
	leftSide side = 1 << iota
	rightSide
	bothSides = leftSide | rightSide
)

// keyIssues collects the issues about keys of both sides.
type keyIssues struct {
	rejections   map[string]side
	order        []string
	invalid      map[string]*issue
	unrecognized *issue
	keys         []string
}

func (k *keyIssues) reject(key string, by side) {
	if _, ok := k.rejections[key]; !ok {
		k.order = append(k.order, key)
	}
	k.rejections[key] |= by
}

// collect tells if the issue is about keys.
func (k *keyIssues) collect(i *issue, by side) bool {
	switch d := i.details.(type) {
	case unrecognizedKeys:
		if len(i.path) != 0 {
			return false
		}
		if k.unrecognized == nil {
			k.unrecognized, k.keys = i, d.keys
		}
		for _, key := range d.keys {
			k.reject(key, by)
		}
		return true
	case invalidKey:
		if len(i.path) != 1 {
			return false
		}
		key := textOf(i.path[0].value())
		if k.invalid[key] == nil {
			k.invalid[key] = i
		}
		k.reject(key, by)
		return true
	}
	return false
}

func reconcileKeys(p, left, right *payload) {
	keys := &keyIssues{rejections: map[string]side{}, invalid: map[string]*issue{}}
	for _, i := range left.issues {
		if !keys.collect(i, leftSide) {
			p.fail(i)
		}
	}
	for _, i := range right.issues {
		if !keys.collect(i, rightSide) {
			p.fail(i)
		}
	}
	var aggregated, single []string
	for _, key := range keys.order {
		if keys.rejections[key] != bothSides {
			continue
		}
		if contains(keys.keys, key) {
			aggregated = append(aggregated, key)
		} else {
			single = append(single, key)
		}
	}
	if len(aggregated) > 0 {
		merged := *keys.unrecognized
		merged.details = unrecognizedKeys{aggregated}
		p.fail(&merged)
	}
	for _, key := range single {
		if i := keys.invalid[key]; i != nil {
			p.fail(i)
		}
	}
}
