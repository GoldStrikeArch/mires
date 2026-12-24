// yjs/src/utils/StructStore.js

package main

import "math"

// structList is the structs of one client, ordered by clock.
type structList struct {
	structs []*Struct
}

func (l *structList) insert(index int, s *Struct) {
	l.structs = append(l.structs, nil)
	copy(l.structs[index+1:], l.structs[index:])
	l.structs[index] = s
}

func (l *structList) remove(index, count int) {
	length := len(l.structs) - count
	copy(l.structs[index:], l.structs[index+count:])
	clear(l.structs[length:])
	l.structs = l.structs[:length]
}

// stateVector has the next expected clock of every client.
type stateVector = orderedMap[int, int]

type StructStore struct {
	clients *orderedMap[int, *structList]
}

func (s *StructStore) stateVector() *stateVector {
	vector := newOrderedMap[int, int]()
	for _, e := range s.clients.entries {
		last := e.value.structs[len(e.value.structs)-1]
		vector.set(e.key, last.id.clock+last.length)
	}
	return vector
}

func (s *StructStore) getState(client int) int {
	list := s.clients.get(client)
	if list == nil {
		return 0
	}
	last := list.structs[len(list.structs)-1]
	return last.id.clock + last.length
}

func (s *StructStore) addStruct(added *Struct) {
	list := s.clients.get(added.id.client)
	if list == nil {
		s.clients.set(added.id.client, &structList{[]*Struct{added}})
		return
	}
	last := list.structs[len(list.structs)-1]
	if last.id.clock+last.length != added.id.clock {
		panic("a struct is missing")
	}
	list.structs = append(list.structs, added)
}

// findIndexSS finds the struct that contains clock by a binary search whose first pivot is a guess.
func findIndexSS(structs []*Struct, clock int) int {
	left, right := 0, len(structs)-1
	mid := structs[right]
	midclock := mid.id.clock
	if midclock == clock {
		return right
	}
	midindex := int(math.Floor(float64(clock) / float64(midclock+mid.length-1) * float64(right)))
	for left <= right {
		mid = structs[midindex]
		midclock = mid.id.clock
		if midclock <= clock {
			if clock < midclock+mid.length {
				return midindex
			}
			left = midindex + 1
		} else {
			right = midindex - 1
		}
		midindex = (left + right) >> 1
	}
	panic("no struct has this clock")
}

func (s *StructStore) find(id *ID) *Struct {
	structs := s.clients.get(id.client).structs
	return structs[findIndexSS(structs, id.clock)]
}

// getItemCleanStart returns the struct that starts at id; an item that only contains it is split.
func (s *StructStore) getItemCleanStart(transaction *Transaction, id *ID) *Struct {
	list := s.clients.get(id.client)
	index := findIndexSS(list.structs, id.clock)
	found := list.structs[index]
	if found.id.clock < id.clock && !found.isGC {
		index++
		list.insert(index, splitItem(transaction, found, id.clock-found.id.clock))
	}
	return list.structs[index]
}

// getItemCleanEnd returns the struct that ends at id; an item that only contains it is split.
func (s *StructStore) getItemCleanEnd(transaction *Transaction, id *ID) *Struct {
	list := s.clients.get(id.client)
	index := findIndexSS(list.structs, id.clock)
	found := list.structs[index]
	if id.clock != found.id.clock+found.length-1 && !found.isGC {
		list.insert(index+1, splitItem(transaction, found, id.clock-found.id.clock+1))
	}
	return found
}

func (s *StructStore) replaceStruct(old, replacement *Struct) {
	structs := s.clients.get(old.id.client).structs
	structs[findIndexSS(structs, old.id.clock)] = replacement
}
