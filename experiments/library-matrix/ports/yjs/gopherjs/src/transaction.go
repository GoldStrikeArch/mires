// yjs/src/utils/Transaction.js

package main

// parentSubs are the parts of a type that changed: the list, and the keys of the map.
type parentSubs struct {
	list bool
	keys map[string]struct{}
}

type eventList struct {
	events []*YEvent
}

type Transaction struct {
	doc         *Doc
	deleteSet   *DeleteSet
	beforeState *stateVector
	afterState  *stateVector
	// changed has the types that changed, with the parts that changed.
	changed *orderedMap[*Type, *parentSubs]
	// changedParentTypes has the events of the changed types, for each of their parents.
	changedParentTypes *orderedMap[*Type, *eventList]
	mergeStructs       []*Struct
	origin             string
	local              bool
}

func newTransaction(doc *Doc, origin string, local bool) *Transaction {
	return &Transaction{
		doc:                doc,
		deleteSet:          newDeleteSet(),
		beforeState:        doc.store.stateVector(),
		afterState:         newOrderedMap[int, int](),
		changed:            newOrderedMap[*Type, *parentSubs](),
		changedParentTypes: newOrderedMap[*Type, *eventList](),
		origin:             origin,
		local:              local,
	}
}

func (tr *Transaction) addChangedType(t *Type, isEntry bool, parentSub string) {
	item := t.item
	if item == nil || item.id.clock < tr.beforeState.get(item.id.client) && !item.deleted() {
		subs := tr.changed.get(t)
		if subs == nil {
			subs = &parentSubs{keys: map[string]struct{}{}}
			tr.changed.set(t, subs)
		}
		if isEntry {
			subs.keys[parentSub] = struct{}{}
		} else {
			subs.list = true
		}
	}
}

// begin and end enclose the body of upstream's transact(doc, f): GopherJS makes every function that
// calls a function value resumable. begin starts a transaction unless one is running, and reports
// whether it did; end cleans that one up and broadcasts it.
func (doc *Doc) begin(origin string, local bool) bool {
	if doc.transaction != nil {
		return false
	}
	doc.transaction = newTransaction(doc, origin, local)
	doc.transactionCleanups = append(doc.transactionCleanups, doc.transaction)
	if len(doc.transactionCleanups) == 1 {
		doc.emit("beforeAllTransactions", nil, "")
	}
	doc.emit("beforeTransaction", nil, "")
	return true
}

func (doc *Doc) end(initialCall bool) {
	if !initialCall {
		return
	}
	finishCleanup := doc.transaction == doc.transactionCleanups[0]
	doc.transaction = nil
	// Otherwise an observer started this one, and the loop that called it cleans it up.
	if finishCleanup {
		cleanupTransactions(doc, 0)
	}
}

func writeUpdateMessage(encoder *Encoder, transaction *Transaction) bool {
	isChanged := len(transaction.deleteSet.clients.entries) > 0
	for _, e := range transaction.afterState.entries {
		if isChanged {
			break
		}
		isChanged = transaction.beforeState.get(e.key) != e.value
	}
	if !isChanged {
		return false
	}
	transaction.deleteSet.sortAndMerge()
	writeClientsStructs(encoder, transaction.doc.store, transaction.beforeState)
	transaction.deleteSet.write(encoder)
	return true
}

// tryToMergeWithLefts merges the struct at pos with the ones to its left and returns how many were
// merged.
func tryToMergeWithLefts(list *structList, pos int) int {
	structs := list.structs
	right := structs[pos]
	i := pos
	for ; i > 0; i-- {
		left := structs[i-1]
		if left.deleted() != right.deleted() || !left.mergeWith(right) {
			break
		}
		if right.isEntry && right.parent.entries.get(right.parentSub) == right {
			right.parent.entries.set(right.parentSub, left)
		}
		right = left
	}
	merged := pos - i
	if merged > 0 {
		list.remove(pos+1-merged, merged)
	}
	return merged
}

func tryGCDeleteSet(ds *DeleteSet, store *StructStore) {
	for _, e := range ds.clients.entries {
		structs := store.clients.get(e.key).structs
		for di := len(e.value.items) - 1; di >= 0; di-- {
			item := e.value.items[di]
			end := item.clock + item.len
			for si := findIndexSS(structs, item.clock); si < len(structs); si++ {
				s := structs[si]
				if s.id.clock >= end {
					break
				}
				if !s.isGC && s.deleted() && !s.keep() {
					s.gc(store, false)
				}
			}
		}
	}
}

func tryMergeDeleteSet(ds *DeleteSet, store *StructStore) {
	// from right to left, so that no merge target is missed
	for _, e := range ds.clients.entries {
		list := store.clients.get(e.key)
		for di := len(e.value.items) - 1; di >= 0; di-- {
			item := e.value.items[di]
			// start with the struct next to the last deleted one
			si := min(len(list.structs)-1, 1+findIndexSS(list.structs, item.clock+item.len-1))
			for si > 0 && list.structs[si].id.clock >= item.clock {
				si -= 1 + tryToMergeWithLefts(list, si)
			}
		}
	}
}

func cleanupTransactions(doc *Doc, i int) {
	if i >= len(doc.transactionCleanups) {
		return
	}
	transaction := doc.transactionCleanups[i]
	store := doc.store
	ds := transaction.deleteSet
	ds.sortAndMerge()
	transaction.afterState = store.stateVector()
	doc.emit("beforeObserverCalls", nil, "")
	for _, e := range transaction.changed.entries {
		if e.key.item == nil || !e.key.item.deleted() {
			e.key.callObserver(transaction, e.value)
		}
	}
	doc.emit("afterTransaction", nil, "")
	// Replace deleted contents; this is where content is really removed.
	tryGCDeleteSet(ds, store)
	tryMergeDeleteSet(ds, store)
	// merge the new structs of every client
	for _, e := range transaction.afterState.entries {
		beforeClock := transaction.beforeState.get(e.key)
		if beforeClock != e.value {
			list := store.clients.get(e.key)
			firstChangePos := max(findIndexSS(list.structs, beforeClock), 1)
			for pos := len(list.structs) - 1; pos >= firstChangePos; {
				pos -= 1 + tryToMergeWithLefts(list, pos)
			}
		}
	}
	// merge what was split
	for m := len(transaction.mergeStructs) - 1; m >= 0; m-- {
		id := transaction.mergeStructs[m].id
		list := store.clients.get(id.client)
		pos := findIndexSS(list.structs, id.clock)
		if pos+1 < len(list.structs) && tryToMergeWithLefts(list, pos+1) > 1 {
			continue // two were merged, the next check is not needed
		}
		if pos > 0 {
			tryToMergeWithLefts(list, pos)
		}
	}
	if !transaction.local && transaction.afterState.get(doc.clientID) != transaction.beforeState.get(doc.clientID) {
		panic("another client uses this client id")
	}
	doc.emit("afterTransactionCleanup", nil, "")
	if doc.observers["update"] != nil {
		encoder := newEncoder()
		if writeUpdateMessage(encoder, transaction) {
			doc.emit("update", encoder.toBytes(), transaction.origin)
		}
	}
	if len(doc.transactionCleanups) <= i+1 {
		doc.transactionCleanups = nil
		doc.emit("afterAllTransactions", nil, "")
	} else {
		cleanupTransactions(doc, i+1)
	}
}
