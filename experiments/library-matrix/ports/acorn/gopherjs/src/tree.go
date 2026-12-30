// The ESTree JSON of the detail cases. The objects are the host's, because a Go map has no order.

package main

import "github.com/gopherjs/gopherjs/js"

// A treeSink writes the fields of a node to its JSON object.
type treeSink struct {
	offsets offsetTable
	json    *js.Object
}

func nodeJSON(offsets offsetTable, n *node) *js.Object {
	if n == nil {
		return nil
	}
	json := newObject()
	json.Set("type", typeNames[n.data.nodeType()])
	setSpan(json, offsets, &n.span)
	n.data.fields(&treeSink{offsets, json})
	return json
}

func commentJSON(offsets offsetTable, c *comment) *js.Object {
	json := newObject()
	if c.block {
		json.Set("type", "Block")
	} else {
		json.Set("type", "Line")
	}
	setSpan(json, offsets, &c.span)
	json.Set("value", toJSString(c.text))
	return json
}

func setSpan(json *js.Object, offsets offsetTable, s *span) {
	start, end := offsets.utf16(s.start), offsets.utf16(s.end)
	json.Set("start", start)
	json.Set("end", end)
	if s.loc != nil {
		loc := newObject()
		loc.Set("start", positionJSON(s.loc.start))
		loc.Set("end", positionJSON(s.loc.end))
		json.Set("loc", loc)
	}
	if s.hasRange {
		json.Set("range", js.S{start, end})
	}
}

func positionJSON(at *position) *js.Object {
	json := newObject()
	json.Set("line", at.line)
	json.Set("column", at.column)
	return json
}

func (t *treeSink) text(name, text string) { t.json.Set(name, toJSString(text)) }

func (t *treeSink) optionalText(name string, text *string) {
	if text == nil {
		t.json.Set(name, nil)
	} else {
		t.text(name, *text)
	}
}

func (t *treeSink) flag(name string, value bool) { t.json.Set(name, value) }

func (t *treeSink) child(name string, child *node) { t.json.Set(name, nodeJSON(t.offsets, child)) }

func (t *treeSink) list(name string, nodes []*node) {
	array := make(js.S, len(nodes))
	for i, n := range nodes {
		array[i] = nodeJSON(t.offsets, n)
	}
	t.json.Set(name, array)
}

func (t *treeSink) literal(value literalValue) {
	switch value := value.(type) {
	case nullValue:
		t.json.Set("value", nil)
	case boolValue:
		t.json.Set("value", bool(value))
	case numberValue:
		t.json.Set("value", float64(value))
	case stringValue:
		t.text("value", string(value))
	case bigIntValue:
		t.json.Set("value", nil)
		t.text("bigint", string(value))
	case *regExpValue:
		if value.valid {
			t.json.Set("value", newObject())
		} else {
			t.json.Set("value", nil)
		}
		regex := &treeSink{t.offsets, newObject()}
		regex.text("pattern", value.pattern)
		regex.text("flags", value.flags)
		t.json.Set("regex", regex.json)
	}
}
