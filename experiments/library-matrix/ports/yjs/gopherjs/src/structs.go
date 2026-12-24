// ID, AbstractStruct, GC and Item of yjs/src/structs.

package main

type ID struct {
	client, clock int
}

// sameID is compareIDs.
func sameID(a, b *ID) bool {
	return a == b || a != nil && b != nil && a.client == b.client && a.clock == b.clock
}

const (
	infoKeep      = 1
	infoCountable = 2
	infoDeleted   = 4
	infoMarker    = 8
)

// noClient is getMissing's answer when nothing is missing.
const noClient = -1

// Struct is an item, or a GC: a collected range, of which only the id and the length are used.
type Struct struct {
	id     *ID
	length int
	isGC   bool
	info   uint8
	// left and right are the neighbours, origin and rightOrigin the ids they had originally.
	left        *Struct
	origin      *ID
	right       *Struct
	rightOrigin *ID
	// parent holds the item. Until getMissing resolves it, a decoded item has parentID.
	parent   *Type
	parentID *ID
	// An entry of a map has the key parentSub; an element of a list has isEntry false.
	isEntry   bool
	parentSub string
	// redone is set by an undo manager only.
	redone  *ID
	content *Content
}

func newGC(id *ID, length int) *Struct {
	return &Struct{id: id, length: length, isGC: true, info: infoDeleted}
}

func newItem(id *ID, left *Struct, origin *ID, right *Struct, rightOrigin *ID, parent *Type, parentID *ID, isEntry bool, parentSub string, content *Content) *Struct {
	item := &Struct{
		id: id, length: content.len(), left: left, origin: origin, right: right, rightOrigin: rightOrigin,
		parent: parent, parentID: parentID, isEntry: isEntry, parentSub: parentSub, content: content,
	}
	if content.isCountable() {
		item.info = infoCountable
	}
	return item
}

func (s *Struct) deleted() bool   { return s.info&infoDeleted > 0 }
func (s *Struct) countable() bool { return s.info&infoCountable > 0 }
func (s *Struct) keep() bool      { return s.info&infoKeep > 0 }
func (s *Struct) marker() bool    { return s.info&infoMarker > 0 }
func (s *Struct) markDeleted()    { s.info |= infoDeleted }

func (s *Struct) setKeep(keep bool) {
	if s.keep() != keep {
		s.info ^= infoKeep
	}
}

func (s *Struct) setMarker(isMarked bool) {
	if s.marker() != isMarked {
		s.info ^= infoMarker
	}
}

func (s *Struct) lastID() *ID {
	if s.length == 1 {
		return s.id
	}
	return &ID{s.id.client, s.id.clock + s.length - 1}
}

// prev is the previous item that is not deleted.
func (s *Struct) prev() *Struct {
	n := s.left
	for n != nil && n.deleted() {
		n = n.left
	}
	return n
}

// splitItem splits left at diff and returns the right part, which the caller puts into the store.
func splitItem(transaction *Transaction, left *Struct, diff int) *Struct {
	client, clock := left.id.client, left.id.clock
	right := newItem(
		&ID{client, clock + diff}, left, &ID{client, clock + diff - 1}, left.right, left.rightOrigin,
		left.parent, nil, left.isEntry, left.parentSub, left.content.splice(diff),
	)
	if left.deleted() {
		right.markDeleted()
	}
	if left.keep() {
		right.setKeep(true)
	}
	if left.redone != nil {
		right.redone = &ID{left.redone.client, left.redone.clock + diff}
	}
	// The left item keeps its rightOrigin; changing it would break syncing.
	left.right = right
	if right.right != nil {
		right.right.left = right
	}
	transaction.mergeStructs = append(transaction.mergeStructs, right)
	if right.isEntry && right.right == nil {
		right.parent.entries.set(right.parentSub, right)
	}
	left.length = diff
	return right
}

// getMissing returns the client whose structs must be integrated first, or noClient; then the ids
// of this struct are resolved.
func (s *Struct) getMissing(transaction *Transaction, store *StructStore) int {
	if s.isGC {
		return noClient
	}
	client := s.id.client
	if o := s.origin; o != nil && o.client != client && o.clock >= store.getState(o.client) {
		return o.client
	}
	if o := s.rightOrigin; o != nil && o.client != client && o.clock >= store.getState(o.client) {
		return o.client
	}
	if p := s.parentID; p != nil && p.client != client && p.clock >= store.getState(p.client) {
		return p.client
	}
	// All missing ids are here, now find the items. A neighbour that was collected takes this item
	// with it: without a parent it is integrated as a GC.
	isCollected := false
	if s.origin != nil {
		if left := store.getItemCleanEnd(transaction, s.origin); left.isGC {
			isCollected = true
		} else {
			s.left = left
			s.origin = left.lastID()
		}
	}
	if s.rightOrigin != nil {
		if right := store.getItemCleanStart(transaction, s.rightOrigin); right.isGC {
			isCollected = true
		} else {
			s.right = right
			s.rightOrigin = right.id
		}
	}
	if isCollected {
		s.parent = nil
	} else if s.parentID != nil {
		// The parent has no type any more when it was deleted and collected.
		if parentItem := store.find(s.parentID); parentItem.isGC || parentItem.content.kind != contentType {
			s.parent = nil
		} else {
			s.parent = parentItem.content.typ
		}
	} else if s.parent == nil {
		neighbour := s.left
		if neighbour == nil {
			neighbour = s.right
		}
		if neighbour != nil {
			s.parent = neighbour.parent
			s.isEntry = neighbour.isEntry
			s.parentSub = neighbour.parentSub
		}
	}
	s.parentID = nil
	return noClient
}

// firstEntry is the leftmost item of the key parentSub, or nil.
func (t *Type) firstEntry(parentSub string) *Struct {
	o := t.entries.get(parentSub)
	for o != nil && o.left != nil {
		o = o.left
	}
	return o
}

func (s *Struct) integrate(transaction *Transaction, offset int) {
	store := transaction.doc.store
	if s.isGC {
		if offset > 0 {
			s.id.clock += offset
			s.length -= offset
		}
		store.addStruct(s)
		return
	}
	if offset > 0 {
		s.id.clock += offset
		s.left = store.getItemCleanEnd(transaction, &ID{s.id.client, s.id.clock - 1})
		s.origin = s.left.lastID()
		s.content = s.content.splice(offset)
		s.length -= offset
	}
	parent := s.parent
	if parent == nil {
		// Without a parent, a GC takes the item's place.
		newGC(s.id, s.length).integrate(transaction, 0)
		return
	}
	left, right := s.left, s.right
	if left == nil && (right == nil || right.left != nil) || left != nil && left.right != right {
		// Set o to the first conflicting item.
		var o *Struct
		if left != nil {
			o = left.right
		} else if s.isEntry {
			o = parent.firstEntry(s.parentSub)
		} else {
			o = parent.start
		}
		conflictingItems := map[*Struct]struct{}{}
		itemsBeforeOrigin := map[*Struct]struct{}{}
		// Let c in conflictingItems, b in itemsBeforeOrigin
		// ***{origin}bbbb{this}{c,b}{c,b}{o}***
		// Note that conflictingItems is a subset of itemsBeforeOrigin
		for o != nil && o != right {
			itemsBeforeOrigin[o] = struct{}{}
			conflictingItems[o] = struct{}{}
			if sameID(s.origin, o.origin) {
				// case 1
				if o.id.client < s.id.client {
					left = o
					clear(conflictingItems)
				} else if sameID(s.rightOrigin, o.rightOrigin) {
					// Both have the same integration points: the id decides which comes first.
					break
				}
			} else if o.origin != nil && contains(itemsBeforeOrigin, store.find(o.origin)) {
				// case 2
				if !contains(conflictingItems, store.find(o.origin)) {
					left = o
					clear(conflictingItems)
				}
			} else {
				break
			}
			o = o.right
		}
		s.left = left
	}
	// Reconnect left and right, and update the parent's entries or start.
	if left != nil {
		right = left.right
		left.right = s
	} else if s.isEntry {
		right = parent.firstEntry(s.parentSub)
	} else {
		right = parent.start
		parent.start = s
	}
	s.right = right
	if right != nil {
		right.left = s
	} else if s.isEntry {
		// This is the current value of the key; the one before it goes.
		parent.entries.set(s.parentSub, s)
		if left != nil {
			left.delete(transaction)
		}
	}
	if !s.isEntry && s.countable() && !s.deleted() {
		parent.length += s.length
	}
	store.addStruct(s)
	s.content.integrate(transaction, s)
	transaction.addChangedType(parent, s.isEntry, s.parentSub)
	if parent.item != nil && parent.item.deleted() || s.isEntry && right != nil {
		// The parent is deleted, or this is not the current value of the key.
		s.delete(transaction)
	}
}

func contains(set map[*Struct]struct{}, s *Struct) bool {
	_, ok := set[s]
	return ok
}

// mergeWith merges right into this struct if they are contiguous.
func (s *Struct) mergeWith(right *Struct) bool {
	if s.isGC || right.isGC {
		if s.isGC != right.isGC {
			return false
		}
		s.length += right.length
		return true
	}
	if !(sameID(right.origin, s.lastID()) &&
		s.right == right &&
		sameID(s.rightOrigin, right.rightOrigin) &&
		s.id.client == right.id.client &&
		s.id.clock+s.length == right.id.clock &&
		s.deleted() == right.deleted() &&
		s.redone == nil &&
		right.redone == nil &&
		s.content.mergeWith(right.content)) {
		return false
	}
	for _, marker := range s.parent.searchMarker {
		if marker.p == right {
			// right is about to be forgotten
			marker.p = s
			if !s.deleted() && s.countable() {
				marker.index -= s.length
			}
		}
	}
	if right.keep() {
		s.setKeep(true)
	}
	s.right = right.right
	if s.right != nil {
		s.right.left = s
	}
	s.length += right.length
	return true
}

func (s *Struct) delete(transaction *Transaction) {
	if s.deleted() {
		return
	}
	if s.countable() && !s.isEntry {
		s.parent.length -= s.length
	}
	s.markDeleted()
	transaction.deleteSet.add(s.id.client, s.id.clock, s.length)
	transaction.addChangedType(s.parent, s.isEntry, s.parentSub)
	s.content.delete(transaction)
}

func (s *Struct) gc(store *StructStore, parentGCd bool) {
	if !s.deleted() {
		panic("only deleted items are collected")
	}
	if s.isGC {
		return
	}
	s.content.gc(store)
	if parentGCd {
		store.replaceStruct(s, newGC(s.id, s.length))
	} else {
		s.content = &Content{kind: contentDeleted, length: s.length}
	}
}

func (s *Struct) write(encoder *Encoder, offset int) {
	if s.isGC {
		encoder.write(0)
		encoder.writeVarUint(s.length - offset)
		return
	}
	origin := s.origin
	if offset > 0 {
		origin = &ID{s.id.client, s.id.clock + offset - 1}
	}
	info := byte(s.content.kind) & 0x1f
	if origin != nil {
		info |= 0x80
	}
	if s.rightOrigin != nil {
		info |= 0x40
	}
	if s.isEntry {
		info |= 0x20
	}
	encoder.write(info)
	if origin != nil {
		encoder.writeID(origin)
	}
	if s.rightOrigin != nil {
		encoder.writeID(s.rightOrigin)
	}
	if origin == nil && s.rightOrigin == nil {
		if parentItem := s.parent.item; parentItem == nil {
			// a root type: write its key
			encoder.writeParentInfo(true)
			encoder.writeVarString(s.parent.doc.findRootTypeKey(s.parent))
		} else {
			encoder.writeParentInfo(false)
			encoder.writeID(parentItem.id)
		}
		if s.isEntry {
			encoder.writeVarString(s.parentSub)
		}
	}
	s.content.write(encoder, offset)
}
