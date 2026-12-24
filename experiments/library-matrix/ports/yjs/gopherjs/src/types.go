// yjs/src/types: AbstractType with its search markers and list and map operations, YText, YArray
// and YMap.

package main

const maxSearchMarker = 80

// searchMarker remembers the index of an item, so that positions near it are found without a walk
// from the start of the list.
type searchMarker struct {
	p                *Struct
	index, timestamp int
}

func (m *searchMarker) overwrite(p *Struct, index, timestamp int) {
	m.p.setMarker(false)
	m.p = p
	p.setMarker(true)
	m.index = index
	m.timestamp = timestamp
}

func abs(n int) int {
	if n < 0 {
		return -n
	}
	return n
}

func (t *Type) markPosition(p *Struct, index int) *searchMarker {
	if len(t.searchMarker) >= maxSearchMarker {
		// overwrite the oldest marker
		marker := t.searchMarker[0]
		for _, b := range t.searchMarker[1:] {
			if marker.timestamp >= b.timestamp {
				marker = b
			}
		}
		marker.overwrite(p, index, t.doc.nextTimestamp())
		return marker
	}
	p.setMarker(true)
	marker := &searchMarker{p, index, t.doc.nextTimestamp()}
	t.searchMarker = append(t.searchMarker, marker)
	return marker
}

// findMarker returns a marker at or before index, or nil for "start from the beginning".
func (t *Type) findMarker(index int) *searchMarker {
	if t.start == nil || index == 0 || t.searchMarker == nil {
		return nil
	}
	p := t.start
	pindex := 0
	var marker *searchMarker
	if len(t.searchMarker) > 0 {
		// the closest marker
		marker = t.searchMarker[0]
		for _, b := range t.searchMarker[1:] {
			if abs(index-marker.index) >= abs(index-b.index) {
				marker = b
			}
		}
		p = marker.p
		pindex = marker.index
		marker.timestamp = t.doc.nextTimestamp()
	}
	// iterate to the right if possible
	for p.right != nil && pindex < index {
		if !p.deleted() && p.countable() {
			if index < pindex+p.length {
				break
			}
			pindex += p.length
		}
		p = p.right
	}
	// iterate to the left if necessary
	for p.left != nil && pindex > index {
		p = p.left
		if !p.deleted() && p.countable() {
			pindex -= p.length
		}
	}
	// p must not be mergeable with its left neighbour, or the marker would break
	for p.left != nil && p.left.id.client == p.id.client && p.left.id.clock+p.left.length == p.id.clock {
		p = p.left
		if !p.deleted() && p.countable() {
			pindex -= p.length
		}
	}
	if marker != nil && float64(abs(marker.index-pindex)) < float64(p.parent.length)/maxSearchMarker {
		// adjust the marker
		marker.overwrite(p, pindex, t.doc.nextTimestamp())
		return marker
	}
	return t.markPosition(p, pindex)
}

// updateMarkerChanges moves the markers after an insertion (length > 0) or a deletion (length < 0)
// at index.
func (t *Type) updateMarkerChanges(index, length int) {
	for i := len(t.searchMarker) - 1; i >= 0; i-- {
		m := t.searchMarker[i]
		if length > 0 {
			p := m.p
			p.setMarker(false)
			// go back to an item that counts, so that the positions can be compared
			for p != nil && (p.deleted() || !p.countable()) {
				p = p.left
				if p != nil && !p.deleted() && p.countable() {
					m.index -= p.length
				}
			}
			if p == nil || p.marker() {
				// there is no such item, or it has a marker
				last := len(t.searchMarker) - 1
				copy(t.searchMarker[i:], t.searchMarker[i+1:])
				t.searchMarker[last] = nil
				t.searchMarker = t.searchMarker[:last]
				continue
			}
			m.p = p
			p.setMarker(true)
		}
		if index < m.index || length > 0 && index == m.index {
			m.index = max(index, m.index+length)
		}
	}
}

// YEvent is what the observers of a type are told.
type YEvent struct {
	target      *Type
	transaction *Transaction
	// keysChanged has the map keys that changed, for a text or a map.
	keysChanged map[string]struct{}
	// childListChanged says whether the characters of a text changed.
	childListChanged bool
}

// typeRef is the number the format gives a kind of shared type.
type typeRef uint8

const (
	yArray typeRef = 0
	yMap   typeRef = 1
	yText  typeRef = 2
)

// Type is AbstractType with the fields of YArray, YMap and YText; ref says which of them it is.
type Type struct {
	ref typeRef
	// item holds this type; it is nil for a root type.
	item    *Struct
	entries *orderedMap[string, *Struct]
	start   *Struct
	doc     *Doc
	length  int
	// searchMarker is nil for a map.
	searchMarker []*searchMarker
	// prelimArray and prelimMap have what was inserted before the type is part of a document.
	prelimArray []*Value
	prelimMap   *orderedMap[string, *Value]
}

func newType(ref typeRef) *Type {
	t := &Type{ref: ref, entries: newOrderedMap[string, *Struct]()}
	switch ref {
	case yArray, yText:
		t.searchMarker = []*searchMarker{}
	case yMap:
		t.prelimMap = newOrderedMap[string, *Value]()
	default:
		panic("Unexpected type")
	}
	return t
}

func (t *Type) integrate(doc *Doc, item *Struct) {
	t.doc = doc
	t.item = item
	switch t.ref {
	case yArray:
		t.arrayInsert(0, t.prelimArray)
		t.prelimArray = nil
	case yMap:
		for _, e := range t.prelimMap.entries {
			t.mapSet(e.key, e.value)
		}
		t.prelimMap = nil
	}
}

func (t *Type) callObserver(transaction *Transaction, subs *parentSubs) {
	if !transaction.local && t.searchMarker != nil {
		t.searchMarker = t.searchMarker[:0]
	}
	event := &YEvent{target: t, transaction: transaction}
	switch t.ref {
	case yMap:
		event.keysChanged = subs.keys
	case yText:
		event.childListChanged = subs.list
		event.keysChanged = map[string]struct{}{}
		for key := range subs.keys {
			event.keysChanged[key] = struct{}{}
		}
	}
	// callTypeObservers: record the event under this type and all its parents.
	for {
		if list := transaction.changedParentTypes.get(t); list != nil {
			list.events = append(list.events, event)
		} else {
			transaction.changedParentTypes.set(t, &eventList{[]*YEvent{event}})
		}
		if t.item == nil {
			return
		}
		t = t.item.parent
	}
}

// insertItem creates the next item of this client and integrates it.
func (t *Type) insertItem(transaction *Transaction, left, right *Struct, isEntry bool, parentSub string, content *Content) *Struct {
	doc := transaction.doc
	var origin, rightOrigin *ID
	if left != nil {
		origin = left.lastID()
	}
	if right != nil {
		rightOrigin = right.id
	}
	id := &ID{doc.clientID, doc.store.getState(doc.clientID)}
	item := newItem(id, left, origin, right, rightOrigin, t, nil, isEntry, parentSub, content)
	item.integrate(transaction, 0)
	return item
}

// listGet is typeListGet: the element at index, or nil for undefined.
func (t *Type) listGet(index int) *Value {
	marker := t.findMarker(index)
	n := t.start
	if marker != nil {
		n = marker.p
		index -= marker.index
	}
	for ; n != nil; n = n.right {
		if !n.deleted() && n.countable() {
			if index < n.length {
				return n.content.at(index)
			}
			index -= n.length
		}
	}
	return nil
}

func (t *Type) listInsertAfter(transaction *Transaction, left *Struct, values []*Value) {
	right := t.start
	if left != nil {
		right = left.right
	}
	var plain []*Value
	for _, value := range values {
		if value.kind != kindType {
			plain = append(plain, value)
			continue
		}
		if len(plain) > 0 {
			left = t.insertItem(transaction, left, right, false, "", &Content{kind: contentAny, arr: plain})
			plain = nil
		}
		left = t.insertItem(transaction, left, right, false, "", newContentType(value.typ))
	}
	if len(plain) > 0 {
		t.insertItem(transaction, left, right, false, "", &Content{kind: contentAny, arr: plain})
	}
}

func (t *Type) listInsert(transaction *Transaction, startIndex int, values []*Value) {
	if startIndex > t.length {
		panic("Length exceeded!")
	}
	if startIndex == 0 {
		t.updateMarkerChanges(0, len(values))
		t.listInsertAfter(transaction, nil, values)
		return
	}
	index := startIndex
	marker := t.findMarker(index)
	n := t.start
	if marker != nil {
		n = marker.p
		index -= marker.index
		if index == 0 {
			// the left item that is not deleted, so that index can decrease
			n = n.prev()
			if n != nil && n.countable() && !n.deleted() {
				index += n.length
			}
		}
	}
	for ; n != nil; n = n.right {
		if !n.deleted() && n.countable() {
			if index <= n.length {
				if index < n.length {
					// insert in between
					transaction.doc.store.getItemCleanStart(transaction, &ID{n.id.client, n.id.clock + index})
				}
				break
			}
			index -= n.length
		}
	}
	t.updateMarkerChanges(startIndex, len(values))
	t.listInsertAfter(transaction, n, values)
}

func (t *Type) listDelete(transaction *Transaction, startIndex, startLength int) {
	if startLength == 0 {
		return
	}
	store := transaction.doc.store
	index, length := startIndex, startLength
	marker := t.findMarker(index)
	n := t.start
	if marker != nil {
		n = marker.p
		index -= marker.index
	}
	// find the first item to delete
	for ; n != nil && index > 0; n = n.right {
		if !n.deleted() && n.countable() {
			if index < n.length {
				store.getItemCleanStart(transaction, &ID{n.id.client, n.id.clock + index})
			}
			index -= n.length
		}
	}
	// delete items until done
	for ; length > 0 && n != nil; n = n.right {
		if !n.deleted() {
			if length < n.length {
				store.getItemCleanStart(transaction, &ID{n.id.client, n.id.clock + length})
			}
			n.delete(transaction)
			length -= n.length
		}
	}
	if length > 0 {
		panic("Length exceeded!")
	}
	t.updateMarkerChanges(startIndex, -startLength+length)
}

// The operations of YArray.

func (t *Type) arrayInsert(index int, values []*Value) {
	if t.doc == nil {
		tail := append([]*Value(nil), t.prelimArray[index:]...)
		t.prelimArray = append(append(t.prelimArray[:index], values...), tail...)
		return
	}
	initialCall := t.doc.begin("", true)
	t.listInsert(t.doc.transaction, index, values)
	t.doc.end(initialCall)
}

func (t *Type) arrayDelete(index, length int) {
	if t.doc == nil {
		t.prelimArray = append(t.prelimArray[:index], t.prelimArray[index+length:]...)
		return
	}
	initialCall := t.doc.begin("", true)
	t.listDelete(t.doc.transaction, index, length)
	t.doc.end(initialCall)
}

// The operations of YMap.

func (t *Type) mapSet(key string, value *Value) {
	if t.doc == nil {
		t.prelimMap.set(key, value)
		return
	}
	initialCall := t.doc.begin("", true)
	content := &Content{kind: contentAny, arr: []*Value{value}}
	if value.kind == kindType {
		content = newContentType(value.typ)
	}
	t.insertItem(t.doc.transaction, t.entries.get(key), nil, true, key, content)
	t.doc.end(initialCall)
}

func (t *Type) mapDelete(key string) {
	if t.doc == nil {
		t.prelimMap.delete(key)
		return
	}
	initialCall := t.doc.begin("", true)
	if item := t.entries.get(key); item != nil {
		item.delete(t.doc.transaction)
	}
	t.doc.end(initialCall)
}

// mapGet returns the value of key, or nil for undefined.
func (t *Type) mapGet(key string) *Value {
	item := t.entries.get(key)
	if item == nil || item.deleted() {
		return nil
	}
	return item.content.at(item.length - 1)
}

func (t *Type) mapKeys() []string {
	var keys []string
	for _, e := range t.entries.entries {
		if !e.value.deleted() {
			keys = append(keys, e.key)
		}
	}
	return keys
}

// The operations of YText.

// textPosition is between two items, with the number of characters before it.
type textPosition struct {
	left, right *Struct
	index       int
}

func (pos *textPosition) forward() {
	if !pos.right.deleted() {
		pos.index += pos.right.length
	}
	pos.left = pos.right
	pos.right = pos.right.right
}

func (t *Type) findPosition(transaction *Transaction, index int) *textPosition {
	pos := &textPosition{nil, t.start, 0}
	count := index
	if marker := t.findMarker(index); marker != nil {
		pos = &textPosition{marker.p.left, marker.p, marker.index}
		count -= marker.index
	}
	for pos.right != nil && count > 0 {
		right := pos.right
		if !right.deleted() {
			if count < right.length {
				// split right
				transaction.doc.store.getItemCleanStart(transaction, &ID{right.id.client, right.id.clock + count})
			}
			pos.index += right.length
			count -= right.length
		}
		pos.left = right
		pos.right = right.right
	}
	return pos
}

// skipDeleted is the walk of minimizeAttributeChanges and insertNegatedAttributes when no attribute
// is set: past the deleted items.
func (pos *textPosition) skipDeleted() {
	for pos.right != nil && pos.right.deleted() {
		pos.forward()
	}
}

func (t *Type) textInsert(index int, text string) {
	if text == "" {
		return
	}
	initialCall := t.doc.begin("", true)
	transaction := t.doc.transaction
	pos := t.findPosition(transaction, index)
	pos.skipDeleted()
	content := newContentString(text)
	t.updateMarkerChanges(pos.index, content.length)
	pos.right = t.insertItem(transaction, pos.left, pos.right, false, "", content)
	pos.forward()
	pos.skipDeleted()
	t.doc.end(initialCall)
}

// cleanupFormattingGap looks for formatting between start and the next visible character. This port
// has no formatting contents, so it only walks and finds nothing to clean up.
func cleanupFormattingGap(start *Struct) int {
	end := start
	for end != nil && (!end.countable() || end.deleted()) {
		end = end.right
	}
	cleanups := 0
	for n := start; n != nil && n != end; n = n.right {
		if !n.deleted() && !n.countable() {
			cleanups++
		}
	}
	return cleanups
}

func (t *Type) textDelete(index, startLength int) {
	if startLength == 0 {
		return
	}
	initialCall := t.doc.begin("", true)
	transaction := t.doc.transaction
	pos := t.findPosition(transaction, index)
	length := startLength
	start := pos.right
	for length > 0 && pos.right != nil {
		right := pos.right
		if !right.deleted() {
			if length < right.length {
				transaction.doc.store.getItemCleanStart(transaction, &ID{right.id.client, right.id.clock + length})
			}
			length -= right.length
			right.delete(transaction)
		}
		pos.forward()
	}
	if start != nil && cleanupFormattingGap(start) > 0 {
		panic("unexpected formatting")
	}
	t.updateMarkerChanges(pos.index, -startLength+length)
	t.doc.end(initialCall)
}

func (t *Type) textString() string {
	str := ""
	for n := t.start; n != nil; n = n.right {
		if !n.deleted() && n.countable() && n.content.kind == contentString {
			str += n.content.str
		}
	}
	return str
}
