// yjs/src/utils/encoding.js: writing and reading updates and state vectors.

package main

import "slices"

// ascendingClients returns the keys of a client map, lower ids first.
func ascendingClients[V any](m *orderedMap[int, V]) []int {
	clients := make([]int, 0, len(m.entries))
	for _, e := range m.entries {
		clients = append(clients, e.key)
	}
	slices.Sort(clients)
	return clients
}

func descendingClients[V any](m *orderedMap[int, V]) []int {
	clients := ascendingClients(m)
	slices.Reverse(clients)
	return clients
}

func writeStructs(encoder *Encoder, structs []*Struct, client, clock int) {
	clock = max(clock, structs[0].id.clock) // make sure the first id exists
	startNewStructs := findIndexSS(structs, clock)
	encoder.writeVarUint(len(structs) - startNewStructs)
	encoder.writeVarUint(client)
	encoder.writeVarUint(clock)
	firstStruct := structs[startNewStructs]
	firstStruct.write(encoder, clock-firstStruct.id.clock)
	for i := startNewStructs + 1; i < len(structs); i++ {
		structs[i].write(encoder, 0)
	}
}

// writeClientsStructs writes every struct that vector does not have.
func writeClientsStructs(encoder *Encoder, store *StructStore, vector *stateVector) {
	sm := newOrderedMap[int, int]()
	for _, e := range vector.entries {
		if store.getState(e.key) > e.value {
			sm.set(e.key, e.value)
		}
	}
	for _, e := range store.stateVector().entries {
		if !vector.has(e.key) {
			sm.set(e.key, 0)
		}
	}
	encoder.writeVarUint(len(sm.entries))
	// Higher client ids first, which helps the conflict resolution.
	for _, client := range descendingClients(sm) {
		writeStructs(encoder, store.clients.get(client).structs, client, sm.get(client))
	}
}

// structRefs is the structs an update has for one client, and how many of them have been taken.
type structRefs struct {
	refs []*Struct
	i    int
}

func (r *structRefs) isEmpty() bool { return r.i == len(r.refs) }

func (r *structRefs) next() *Struct {
	s := r.refs[r.i]
	r.i++
	return s
}

func readStruct(decoder *Decoder, doc *Doc, id *ID) *Struct {
	info := decoder.readUint8()
	if info&0x1f == 0 {
		return newGC(id, decoder.readVarUint())
	}
	var origin, rightOrigin, parentID *ID
	var parent *Type
	isEntry, parentSub := false, ""
	if info&0x80 != 0 {
		origin = decoder.readID()
	}
	if info&0x40 != 0 {
		rightOrigin = decoder.readID()
	}
	if info&0xc0 == 0 {
		// An item without neighbours names its parent: a root type by its key, or an item.
		if decoder.readParentInfo() {
			parent = doc.opened(decoder.readVarString())
		} else {
			parentID = decoder.readID()
		}
		if info&0x20 != 0 {
			isEntry = true
			parentSub = decoder.readVarString()
		}
	}
	return newItem(id, nil, origin, nil, rightOrigin, parent, parentID, isEntry, parentSub, readContent(decoder, info))
}

func readClientsStructRefs(decoder *Decoder, doc *Doc) *orderedMap[int, *structRefs] {
	clientRefs := newOrderedMap[int, *structRefs]()
	numOfStateUpdates := decoder.readVarUint()
	for i := 0; i < numOfStateUpdates; i++ {
		numberOfStructs := decoder.readVarUint()
		refs := make([]*Struct, 0, numberOfStructs)
		client := decoder.readVarUint()
		clock := decoder.readVarUint()
		for j := 0; j < numberOfStructs; j++ {
			s := readStruct(decoder, doc, &ID{client, clock})
			refs = append(refs, s)
			clock += s.length
		}
		clientRefs.set(client, &structRefs{refs: refs})
	}
	return clientRefs
}

// structTargets hands out the structs of an update, the highest client first.
type structTargets struct {
	refs *orderedMap[int, *structRefs]
	ids  []int
}

// next returns the structs of the highest client that has some left, or nil.
func (t *structTargets) next() *structRefs {
	for len(t.ids) > 0 {
		target := t.refs.get(t.ids[len(t.ids)-1])
		if !target.isEmpty() {
			return target
		}
		t.ids = t.ids[:len(t.ids)-1]
	}
	return nil
}

// integrateStructs integrates the structs of an update in causal order. Yjs keeps structs whose
// dependencies are missing for later; here every update arrives after the ones it depends on.
func integrateStructs(transaction *Transaction, store *StructStore, clientsStructRefs *orderedMap[int, *structRefs]) {
	var stack []*Struct
	// Take the higher id first: the lower id will probably not conflict with it.
	targets := &structTargets{clientsStructRefs, ascendingClients(clientsStructRefs)}
	target := targets.next()
	if target == nil {
		return
	}
	stackHead := target.next()
	// caching the state because it is used very often
	state := map[int]int{}
	for {
		id := stackHead.id
		localClock, isKnown := state[id.client]
		if !isKnown {
			localClock = store.getState(id.client)
			state[id.client] = localClock
		}
		offset := localClock - id.clock
		if offset < 0 {
			panic("an update of the same client is missing")
		}
		if missing := stackHead.getMissing(transaction, store); missing != noClient {
			stack = append(stack, stackHead)
			// take the struct that has to come first
			refs := clientsStructRefs.get(missing)
			if refs == nil || refs.isEmpty() {
				panic("the update depends on one that is missing")
			}
			stackHead = refs.next()
			continue
		}
		if offset == 0 || offset < stackHead.length {
			stackHead.integrate(transaction, offset)
			state[id.client] = id.clock + stackHead.length
		}
		// the next struct
		if len(stack) > 0 {
			stackHead = stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			continue
		}
		if target.isEmpty() {
			target = targets.next()
			if target == nil {
				return
			}
		}
		stackHead = target.next()
	}
}

func applyUpdate(doc *Doc, update []byte, origin string) {
	decoder := &Decoder{bytes: update}
	initialCall := doc.begin(origin, false)
	transaction := doc.transaction
	transaction.local = false
	refs := readClientsStructRefs(decoder, doc)
	integrateStructs(transaction, doc.store, refs)
	readAndApplyDeleteSet(decoder, transaction, doc.store)
	doc.end(initialCall)
}

func decodeStateVector(bytes []byte) *stateVector {
	decoder := &Decoder{bytes: bytes}
	vector := newOrderedMap[int, int]()
	for i := decoder.readVarUint(); i > 0; i-- {
		client := decoder.readVarUint()
		vector.set(client, decoder.readVarUint())
	}
	return vector
}

// encodeStateAsUpdate writes what a peer with the encoded state vector does not have.
func encodeStateAsUpdate(doc *Doc, encodedTargetStateVector []byte) []byte {
	target := decodeStateVector(encodedTargetStateVector)
	encoder := newEncoder()
	writeClientsStructs(encoder, doc.store, target)
	deleteSetOf(doc.store).write(encoder)
	return encoder.toBytes()
}

// encodeState writes the whole document.
func encodeState(doc *Doc) []byte { return encodeStateAsUpdate(doc, []byte{0}) }

func encodeStateVector(doc *Doc) []byte {
	encoder := newEncoder()
	vector := doc.store.stateVector()
	encoder.writeVarUint(len(vector.entries))
	for _, client := range descendingClients(vector) {
		encoder.writeVarUint(client)
		encoder.writeVarUint(vector.get(client))
	}
	return encoder.toBytes()
}
