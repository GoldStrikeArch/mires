package scene

import (
	"slices"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/lists"
)

// element/zindex.ts: moves the selected elements through the z-order.

type Direction int

const (
	Left Direction = iota // Towards the back.
	Right
)

// run is a range of neighboring positions, both ends included.
type run struct{ first, last int }

func at(elements []*element.Element, positions []int) []*element.Element {
	found := make([]*element.Element, len(positions))
	for i, position := range positions {
		found[i] = elements[position]
	}
	return found
}

func MoveByOne(elements []*element.Element, ids IDs, direction Direction) []*element.Element {
	positions := positionsToMove(elements, SelectedElements(elements, ids))
	targets := element.MapOf(at(elements, positions))
	runs := contiguousRuns(positions)
	if direction == Right {
		slices.Reverse(runs)
	}
	for _, run := range runs {
		elements = moveRun(elements, run, direction)
	}
	SyncMovedIndices(elements, targets)
	return elements
}

func MoveToEnd(elements []*element.Element, ids IDs, direction Direction) []*element.Element {
	selected := element.MapOf(SelectedElements(elements, ids))
	positions := positionsToMove(elements, lists.Filter(elements, func(e *element.Element) bool { return selected.Has(e.ID) }))
	targets := element.MapOf(at(elements, positions))
	start, end := 0, 0
	if direction == Right {
		start, end = 0, len(elements)
	}
	if len(positions) > 0 {
		if direction == Left {
			end = positions[len(positions)-1] + 1
		} else {
			start = positions[0]
		}
	}
	var displaced []*element.Element
	for i := start; i < end; i++ {
		if !slices.Contains(positions, i) {
			displaced = append(displaced, elements[i])
		}
	}
	middle := [][]*element.Element{targets.Values(), displaced}
	if direction == Right {
		slices.Reverse(middle)
	}
	moved := lists.Concat(elements[:start], middle[0], middle[1], elements[end:])
	SyncMovedIndices(moved, targets)
	return moved
}

func moveRun(elements []*element.Element, run run, direction Direction) []*element.Element {
	boundary := run.first
	if direction == Right {
		boundary = run.last
	}
	target, ok := targetPosition(elements, boundary, direction)
	if !ok || target == boundary {
		return elements
	}
	moving, after := elements[run.first:run.last+1], elements[run.last+1:]
	if direction == Left {
		return lists.Concat(elements[:target], moving, elements[target:run.first], after)
	}
	return lists.Concat(elements[:run.first], elements[run.last+1:target+1], moving, elements[target+1:])
}

// positionsToMove returns the positions of the elements to move, and of deleted elements between two of
// them.
func positionsToMove(elements, toMove []*element.Element) []int {
	ids := element.MapOf(toMove)
	var positions, deleted []int
	deletedFrom := -1
	for position, e := range elements {
		switch {
		case ids.Has(e.ID):
			positions = append(append(positions, deleted...), position)
			deleted = nil
			deletedFrom = position + 1
		case e.IsDeleted && deletedFrom == position:
			deleted = append(deleted, position)
			deletedFrom = position + 1
		default:
			deleted = nil
		}
	}
	return positions
}

func contiguousRuns(positions []int) []run {
	var runs []run
	for _, position := range positions {
		if len(runs) > 0 && runs[len(runs)-1].last == position-1 {
			runs[len(runs)-1].last = position
		} else {
			runs = append(runs, run{position, position})
		}
	}
	return runs
}

// targetPosition returns where a run moves to: past the next visible element, or past its whole group.
func targetPosition(elements []*element.Element, boundary int, direction Direction) (int, bool) {
	candidate, step := boundary+1, 1
	if direction == Left {
		candidate, step = max(0, boundary-1), -1
	}
	for candidate >= 0 && candidate < len(elements) && elements[candidate].IsDeleted {
		candidate += step
	}
	if candidate < 0 || candidate >= len(elements) {
		return 0, false
	}
	groupIDs := elements[candidate].GroupIDs
	if len(groupIDs) == 0 {
		return candidate, true
	}
	siblings := ElementsInGroup(elements, groupIDs[len(groupIDs)-1])
	if direction == Left {
		return slices.Index(elements, siblings[0]), true
	}
	return slices.Index(elements, siblings[len(siblings)-1]), true
}
