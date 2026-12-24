package main

// The constants and small tools of TrieUtils.js that the map and the list share.
const (
	shiftStep = 5
	trieSize  = 32
	mask      = 31
)

// ownerID is an identity: a mutation session changes the nodes with its owner in place. It has a
// field because pointers to zero-size values may be equal.
type ownerID struct{ session bool }

// ref is `MakeRef`: a flag that an update sets for its caller.
type ref struct{ value bool }

func (r *ref) set() {
	if r != nil {
		r.value = true
	}
}

// slotAt is the slot of a hash or a raw list index in a node at the level.
func slotAt(index, level int32) int32 { return int32(uint32(index)>>uint32(level)) & mask }
