package scene

import (
	"cmp"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/ordered"
)

// element/fractionalIndex.ts: keeps the index of every element in line with the array order.

// gap has elements without a valid index, and the positions of the elements that bound them.
type gap struct {
	lower     int
	positions []int
	upper     int
}

// bound is an index that bounds a gap, and where it is.
type bound struct {
	index    string
	position int
}

type newIndex struct {
	element *element.Element
	index   string
}

func CompareByIndex(a, b *element.Element) int {
	if a.Index != "" && b.Index != "" && a.Index != b.Index {
		return cmp.Compare(a.Index, b.Index)
	}
	return cmp.Compare(a.ID, b.ID)
}

// syncInvalidIndices gives a new index to every element whose index does not fit its position.
func syncInvalidIndices(elements []*element.Element) {
	indices, err := generateIndices(elements, invalidGaps(elements))
	if err != nil {
		panic(err) // The bounds of a gap are in order.
	}
	assignIndices(indices)
}

// SyncMovedIndices gives new indices to the moved elements only; to every wrong one if that is not enough.
func SyncMovedIndices(elements []*element.Element, moved *element.Map) {
	indices, err := generateIndices(elements, movedGaps(elements, moved))
	if err != nil || !areValid(withIndices(elements, indices)) {
		syncInvalidIndices(elements)
		return
	}
	assignIndices(indices)
}

func withIndices(elements []*element.Element, indices *ordered.Map[newIndex]) []*element.Element {
	next := make([]*element.Element, len(elements))
	for i, e := range elements {
		next[i] = e
		if update, ok := indices.Get(e.ID); ok {
			next[i] = e.WithIndex(update.index)
		}
	}
	return next
}

func isValid(index, predecessor, successor string) bool {
	return index != "" && (predecessor == "" || predecessor < index) && (successor == "" || index < successor)
}

// isBeyond tells whether a candidate is a tighter lower bound, or a later upper bound.
func isBeyond(candidate, bound string) bool {
	return candidate != "" && (bound == "" || candidate > bound)
}

func indexAt(elements []*element.Element, position int) string {
	if position < 0 || position >= len(elements) {
		return ""
	}
	return elements[position].Index
}

func areValid(elements []*element.Element) bool {
	for i, e := range elements {
		if !isValid(e.Index, indexAt(elements, i-1), indexAt(elements, i+1)) {
			return false
		}
	}
	return true
}

func positionsFrom(start, end int) []int {
	positions := make([]int, 0, end-start)
	for position := start; position < end; position++ {
		positions = append(positions, position)
	}
	return positions
}

func movedGaps(elements []*element.Element, moved *element.Map) []gap {
	var gaps []gap
	isMoved := func(position int) bool { return position < len(elements) && moved.Has(elements[position].ID) }
	for position := 0; position < len(elements); position++ {
		if !isMoved(position) {
			continue
		}
		start := position
		for isMoved(position) {
			position++
		}
		gaps = append(gaps, gap{start - 1, positionsFrom(start, position), position})
	}
	return gaps
}

// lowerBound searches from the last bound that was found, and so does upperBound.
func lowerBound(elements []*element.Element, last, position int) bound {
	index, candidate := indexAt(elements, last), indexAt(elements, position-1)
	if isBeyond(candidate, index) {
		return bound{candidate, position - 1}
	}
	return bound{index, last}
}

func upperBound(elements []*element.Element, last, position int) bound {
	index := indexAt(elements, last)
	if index != "" && position < last {
		return bound{index, last}
	}
	next := last + 1
	for ; next < len(elements); next++ {
		if candidate := indexAt(elements, next); isBeyond(candidate, index) {
			return bound{candidate, next}
		}
	}
	return bound{"", next}
}

func invalidGaps(elements []*element.Element) []gap {
	var gaps []gap
	lower, upper := bound{"", -1}, bound{"", 0}
	fits := func(position int, lower, upper bound) bool {
		return isValid(elements[position].Index, lower.index, upper.index)
	}
	for position := 0; position < len(elements); {
		lower = lowerBound(elements, lower.position, position)
		upper = upperBound(elements, upper.position, position)
		start, first := position, lower.position
		position++
		if fits(start, lower, upper) {
			continue
		}
		for ; position < len(elements); position++ {
			nextLower := lowerBound(elements, lower.position, position)
			nextUpper := upperBound(elements, upper.position, position)
			if fits(position, nextLower, nextUpper) {
				break
			}
			lower, upper = nextLower, nextUpper
		}
		gaps = append(gaps, gap{first, positionsFrom(start, position), upper.position})
	}
	return gaps
}

// generateIndices returns new indices for the elements in the gaps, by id and in the order of the gaps.
func generateIndices(elements []*element.Element, gaps []gap) (*ordered.Map[newIndex], error) {
	indices := ordered.New[newIndex]()
	for _, gap := range gaps {
		keys, err := keysBetween(indexAt(elements, gap.lower), indexAt(elements, gap.upper), len(gap.positions))
		if err != nil {
			return nil, err
		}
		for i, key := range keys {
			e := elements[gap.positions[i]]
			indices.Set(e.ID, newIndex{e, key})
		}
	}
	return indices, nil
}

func assignIndices(indices *ordered.Map[newIndex]) {
	for _, update := range indices.Values() {
		update.element.Mutate(&element.Update{Index: update.index})
	}
}
