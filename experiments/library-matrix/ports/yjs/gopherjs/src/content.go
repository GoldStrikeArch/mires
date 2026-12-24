// The contents of an item: yjs/src/structs/Content*.js.

package main

import "unicode/utf8"

// contentKind is the number the format gives a kind of content.
type contentKind uint8

const (
	contentDeleted contentKind = 1
	contentString  contentKind = 4
	contentType    contentKind = 7
	contentAny     contentKind = 8
)

// Content is a tagged record; the kind says which fields are used.
type Content struct {
	kind contentKind
	// length is the number of deleted elements, or of the UTF-16 units of str.
	length int
	str    string
	arr    []*Value
	typ    *Type
}

func newContentString(s string) *Content {
	return &Content{kind: contentString, str: s, length: utf16Len(s)}
}

func newContentType(t *Type) *Content { return &Content{kind: contentType, typ: t} }

func utf16Len(s string) int {
	units := 0
	for _, r := range s {
		units++
		if r >= 0x10000 {
			units++
		}
	}
	return units
}

func readContent(decoder *Decoder, info int) *Content {
	switch contentKind(info & 0x1f) {
	case contentDeleted:
		return &Content{kind: contentDeleted, length: decoder.readVarUint()}
	case contentString:
		return newContentString(decoder.readVarString())
	case contentType:
		return newContentType(newType(typeRef(decoder.readVarUint())))
	case contentAny:
		length := decoder.readVarUint()
		arr := make([]*Value, 0, length)
		for i := 0; i < length; i++ {
			arr = append(arr, decoder.readAny())
		}
		return &Content{kind: contentAny, arr: arr}
	}
	panic("Unexpected content")
}

func (c *Content) len() int {
	switch c.kind {
	case contentAny:
		return len(c.arr)
	case contentType:
		return 1
	}
	return c.length
}

func (c *Content) isCountable() bool { return c.kind != contentDeleted }

// at is getContent()[index].
func (c *Content) at(index int) *Value {
	switch c.kind {
	case contentAny:
		return c.arr[index]
	case contentString:
		right := (&Content{kind: contentString, str: c.str, length: c.length}).splice(index)
		right.splice(1)
		return stringValue(right.str)
	case contentType:
		return typeValue(c.typ)
	}
	return undefinedValue
}

// splice cuts this content at offset and returns the right part.
func (c *Content) splice(offset int) *Content {
	switch c.kind {
	case contentString:
		left, right := splitUTF16(c.str, c.length, offset)
		length := c.length
		c.str = left
		c.length = offset
		return &Content{kind: contentString, str: right, length: length - offset}
	case contentAny:
		right := &Content{kind: contentAny, arr: append([]*Value(nil), c.arr[offset:]...)}
		c.arr = append([]*Value(nil), c.arr[:offset]...)
		return right
	case contentDeleted:
		right := &Content{kind: contentDeleted, length: c.length - offset}
		c.length = offset
		return right
	}
	panic("a shared type cannot be split")
}

// splitUTF16 cuts s, which has the given number of UTF-16 units, after offset units.
func splitUTF16(s string, units, offset int) (string, string) {
	if len(s) == units {
		// one byte per unit
		return s[:offset], s[offset:]
	}
	at := 0
	for offset > 0 {
		r, size := utf8.DecodeRuneInString(s[at:])
		if r >= 0x10000 {
			if offset == 1 {
				// The split goes through a surrogate pair: both halves become U+FFFD.
				return s[:at] + "\uFFFD", "\uFFFD" + s[at+size:]
			}
			offset--
		}
		offset--
		at += size
	}
	return s[:at], s[at:]
}

// mergeWith appends right if it is of the same kind and that kind can be merged.
func (c *Content) mergeWith(right *Content) bool {
	if c.kind != right.kind {
		return false
	}
	switch c.kind {
	case contentString:
		c.str += right.str
		c.length += right.length
		return true
	case contentAny:
		arr := make([]*Value, len(c.arr)+len(right.arr))
		copy(arr[copy(arr, c.arr):], right.arr)
		c.arr = arr
		return true
	case contentDeleted:
		c.length += right.length
		return true
	}
	return false
}

func (c *Content) integrate(transaction *Transaction, item *Struct) {
	switch c.kind {
	case contentDeleted:
		transaction.deleteSet.add(item.id.client, item.id.clock, c.length)
		item.markDeleted()
	case contentType:
		c.typ.integrate(transaction.doc, item)
	}
}

func (c *Content) delete(transaction *Transaction) {
	if c.kind != contentType {
		return
	}
	for item := c.typ.start; item != nil; item = item.right {
		deleteChild(transaction, item)
	}
	for _, e := range c.typ.entries.entries {
		deleteChild(transaction, e.value)
	}
	transaction.changed.delete(c.typ)
}

func deleteChild(transaction *Transaction, item *Struct) {
	if !item.deleted() {
		item.delete(transaction)
	} else if item.id.clock < transaction.beforeState.get(item.id.client) {
		// It is deleted already and not in the transaction's delete set, but it is collected with its
		// parent, so it may have to be merged.
		transaction.mergeStructs = append(transaction.mergeStructs, item)
	}
}

func (c *Content) gc(store *StructStore) {
	if c.kind != contentType {
		return
	}
	for item := c.typ.start; item != nil; item = item.right {
		item.gc(store, true)
	}
	c.typ.start = nil
	for _, e := range c.typ.entries.entries {
		for item := e.value; item != nil; item = item.left {
			item.gc(store, true)
		}
	}
	c.typ.entries = newOrderedMap[string, *Struct]()
}

func (c *Content) write(encoder *Encoder, offset int) {
	switch c.kind {
	case contentDeleted:
		encoder.writeVarUint(c.length - offset)
	case contentString:
		if offset == 0 {
			encoder.writeVarString(c.str)
		} else {
			_, right := splitUTF16(c.str, c.length, offset)
			encoder.writeVarString(right)
		}
	case contentType:
		encoder.writeVarUint(int(c.typ.ref))
	case contentAny:
		encoder.writeVarUint(len(c.arr) - offset)
		for i := offset; i < len(c.arr); i++ {
			encoder.writeAny(c.arr[i])
		}
	}
}
