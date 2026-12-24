// yjs/src/utils/DeleteSet.js

package main

type deleteItem struct {
	clock, len int
}

type deleteList struct {
	items []*deleteItem
}

type DeleteSet struct {
	clients *orderedMap[int, *deleteList]
}

func newDeleteSet() *DeleteSet { return &DeleteSet{newOrderedMap[int, *deleteList]()} }

func (ds *DeleteSet) add(client, clock, length int) {
	item := &deleteItem{clock, length}
	if list := ds.clients.get(client); list != nil {
		list.items = append(list.items, item)
	} else {
		ds.clients.set(client, &deleteList{[]*deleteItem{item}})
	}
}

// sortByClock is a stable merge sort. GopherJS turns the callers of a sort that calls a comparison
// function into resumable functions, so the comparison is written out.
func sortByClock(items, buffer []*deleteItem) {
	if len(items) < 2 {
		return
	}
	half := len(items) >> 1
	sortByClock(items[:half], buffer)
	sortByClock(items[half:], buffer)
	if items[half-1].clock <= items[half].clock {
		return
	}
	left := buffer[:copy(buffer, items[:half])]
	i, j, k := 0, half, 0
	for i < len(left) {
		if j < len(items) && items[j].clock < left[i].clock {
			items[k] = items[j]
			j++
		} else {
			items[k] = left[i]
			i++
		}
		k++
	}
}

func (ds *DeleteSet) sortAndMerge() {
	for _, e := range ds.clients.entries {
		dels := e.value.items
		if len(dels) > 1 {
			sortByClock(dels, make([]*deleteItem, len(dels)>>1))
		}
		// i is the current item, j the position after the last one that is kept
		j := 1
		for i := 1; i < len(dels); i++ {
			left, right := dels[j-1], dels[i]
			if left.clock+left.len >= right.clock {
				dels[j-1] = &deleteItem{left.clock, max(left.len, right.clock+right.len-left.clock)}
			} else {
				if j < i {
					dels[j] = right
				}
				j++
			}
		}
		clear(dels[j:])
		e.value.items = dels[:j]
	}
}

// deleteSetOf returns the ranges of deleted structs of a store.
func deleteSetOf(store *StructStore) *DeleteSet {
	ds := newDeleteSet()
	for _, e := range store.clients.entries {
		structs := e.value.structs
		var items []*deleteItem
		for i := 0; i < len(structs); i++ {
			s := structs[i]
			if s.deleted() {
				length := s.length
				for i+1 < len(structs) && structs[i+1].deleted() {
					i++
					length += structs[i].length
				}
				items = append(items, &deleteItem{s.id.clock, length})
			}
		}
		if len(items) > 0 {
			ds.clients.set(e.key, &deleteList{items})
		}
	}
	return ds
}

func (ds *DeleteSet) write(encoder *Encoder) {
	encoder.writeVarUint(len(ds.clients.entries))
	// higher client ids first, so that the result is deterministic
	for _, client := range descendingClients(ds.clients) {
		items := ds.clients.get(client).items
		encoder.writeVarUint(client)
		encoder.writeVarUint(len(items))
		for _, item := range items {
			encoder.writeVarUint(item.clock)
			encoder.writeVarUint(item.len)
		}
	}
}

// readAndApplyDeleteSet deletes what an update says is deleted.
func readAndApplyDeleteSet(decoder *Decoder, transaction *Transaction, store *StructStore) {
	numClients := decoder.readVarUint()
	for c := 0; c < numClients; c++ {
		client := decoder.readVarUint()
		numberOfDeletes := decoder.readVarUint()
		list := store.clients.get(client)
		if list == nil {
			list = &structList{}
		}
		state := store.getState(client)
		for d := 0; d < numberOfDeletes; d++ {
			clock := decoder.readVarUint()
			clockEnd := clock + decoder.readVarUint()
			if state < clockEnd {
				panic("the update deletes structs that are missing")
			}
			index := findIndexSS(list.structs, clock)
			// split the first item if necessary
			if s := list.structs[index]; !s.deleted() && s.id.clock < clock {
				index++
				list.insert(index, splitItem(transaction, s, clock-s.id.clock))
			}
			for index < len(list.structs) {
				s := list.structs[index]
				if s.id.clock >= clockEnd {
					break
				}
				if !s.deleted() {
					if clockEnd < s.id.clock+s.length {
						list.insert(index+1, splitItem(transaction, s, clockEnd-s.id.clock))
					}
					s.delete(transaction)
				}
				index++
			}
		}
	}
}
