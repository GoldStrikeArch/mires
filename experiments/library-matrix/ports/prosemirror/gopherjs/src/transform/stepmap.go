package transform

// mapRange is a range that a step replaced.
type mapRange struct{ start, oldSize, newSize int }

// StepMap maps positions through the ranges that a step replaced. An inverted map shares the ranges
// and swaps their sizes.
type StepMap struct {
	ranges   []mapRange
	inverted bool
}

var EmptyMap = &StepMap{}

func newStepMap(ranges ...mapRange) *StepMap { return &StepMap{ranges: ranges} }

// Deletion tells what was deleted around a position, as a set of flags.
type Deletion int

const (
	deletedBefore Deletion = 1 << iota
	deletedAfter
	deletedAcross
	deletedSide
)

// MapResult is a mapped position with what was deleted around it.
type MapResult struct {
	Pos      int
	deletion Deletion
	recover  *recovery
}

// recovery tells where a position inside a replaced range was: enough to find it again in the
// inverse of the map.
type recovery struct{ index, offset int }

// Deleted reports whether the content on the side that the position was associated with is gone.
func (r *MapResult) Deleted() bool       { return r.deletion&deletedSide != 0 }
func (r *MapResult) DeletedBefore() bool { return r.deletion&(deletedBefore|deletedAcross) != 0 }
func (r *MapResult) DeletedAfter() bool  { return r.deletion&(deletedAfter|deletedAcross) != 0 }
func (r *MapResult) DeletedAcross() bool { return r.deletion&deletedAcross != 0 }

func (m *StepMap) invert() *StepMap { return &StepMap{m.ranges, !m.inverted} }

func (m *StepMap) sizes(r mapRange) (oldSize, newSize int) {
	if m.inverted {
		return r.newSize, r.oldSize
	}
	return r.oldSize, r.newSize
}

// Numbers returns the ranges as start, old size and new size.
func (m *StepMap) Numbers() []int {
	var numbers []int
	for _, r := range m.ranges {
		numbers = append(numbers, r.start, r.oldSize, r.newSize)
	}
	return numbers
}

func (m *StepMap) recover(r *recovery) int {
	diff := 0
	if !m.inverted {
		for _, earlier := range m.ranges[:r.index] {
			diff += earlier.newSize - earlier.oldSize
		}
	}
	return m.ranges[r.index].start + diff + r.offset
}

// Map maps a position. With assoc below zero, it stays before inserted content.
func (m *StepMap) Map(pos, assoc int) int {
	diff := 0
	for _, r := range m.ranges {
		start := r.start
		if m.inverted {
			start -= diff
		}
		if start > pos {
			break
		}
		oldSize, newSize := m.sizes(r)
		if pos <= start+oldSize {
			return start + diff + offsetInRange(pos, assoc, start, oldSize, newSize)
		}
		diff += newSize - oldSize
	}
	return pos + diff
}

func offsetInRange(pos, assoc, start, oldSize, newSize int) int {
	side := assoc
	if oldSize > 0 && pos == start {
		side = -1
	} else if oldSize > 0 && pos == start+oldSize {
		side = 1
	}
	if side < 0 {
		return 0
	}
	return newSize
}

// MapResult is Map with what was deleted around the position.
func (m *StepMap) MapResult(pos, assoc int) *MapResult {
	diff := 0
	for i, r := range m.ranges {
		start := r.start
		if m.inverted {
			start -= diff
		}
		if start > pos {
			break
		}
		oldSize, newSize := m.sizes(r)
		end := start + oldSize
		if pos <= end {
			result := &MapResult{Pos: start + diff + offsetInRange(pos, assoc, start, oldSize, newSize)}
			keptEdge := end
			if assoc < 0 {
				keptEdge = start
			}
			switch {
			case oldSize == 0:
			case pos == start:
				result.deletion = deletedAfter
			case pos == end:
				result.deletion = deletedBefore
			default:
				result.deletion = deletedAcross
			}
			if pos != keptEdge {
				result.deletion |= deletedSide
				result.recover = &recovery{i, pos - start}
			}
			return result
		}
		diff += newSize - oldSize
	}
	return &MapResult{Pos: pos + diff}
}

// ChangedRange is a replaced range with its positions before and after the map.
type ChangedRange struct{ OldStart, OldEnd, NewStart, NewEnd int }

func (m *StepMap) ChangedRanges() []ChangedRange {
	var changed []ChangedRange
	diff := 0
	for _, r := range m.ranges {
		oldStart, newStart := r.start, r.start+diff
		if m.inverted {
			oldStart, newStart = r.start-diff, r.start
		}
		oldSize, newSize := m.sizes(r)
		changed = append(changed, ChangedRange{oldStart, oldStart + oldSize, newStart, newStart + newSize})
		diff += newSize - oldSize
	}
	return changed
}

// rangeCursor goes over the ranges of a map, with positions in the documents before (A) and after
// it (B).
type rangeCursor struct {
	stepMap           *StepMap
	index             int
	fromA, fromB      int
	deleted, inserted int
	offset            int // What the ranges before this one add up to.
}

const pastEnd = 1e9

func newRangeCursor(m *StepMap) *rangeCursor {
	c := &rangeCursor{stepMap: m}
	c.next()
	return c
}

func (c *rangeCursor) next() {
	c.offset += c.inserted - c.deleted
	if c.index == len(c.stepMap.ranges) {
		c.fromA, c.fromB, c.deleted, c.inserted = pastEnd, pastEnd, 0, 0
		return
	}
	r := c.stepMap.ranges[c.index]
	c.index++
	c.deleted, c.inserted = c.stepMap.sizes(r)
	if c.stepMap.inverted {
		c.fromA, c.fromB = r.start-c.offset, r.start
	} else {
		c.fromA, c.fromB = r.start, r.start+c.offset
	}
}

// Compose returns one map with the effect of m followed by other.
func (m *StepMap) Compose(other *StepMap) *StepMap {
	if len(m.ranges) == 0 {
		return other
	}
	if len(other.ranges) == 0 {
		return m
	}
	first, second := newRangeCursor(m), newRangeCursor(other)
	composed := &StepMap{}
	for first.fromA != pastEnd || second.fromA != pastEnd {
		// The current range goes up to end in the middle document.
		var from, end, deleted, inserted int
		if first.fromB < second.fromA {
			from, deleted, inserted = first.fromA, first.deleted, first.inserted
			end = first.fromB + first.inserted
			first.next()
		} else {
			from, deleted, inserted = second.fromA-first.offset, second.deleted, second.inserted
			end = second.fromA + second.deleted
			second.next()
		}
		for {
			var touching *rangeCursor
			var start, size int
			if first.fromB < second.fromA && first.fromB < end {
				touching, start, size = first, first.fromB, first.inserted
			} else if second.fromA < end {
				touching, start, size = second, second.fromA, second.deleted
			} else {
				break
			}
			overlap := min(start+size, end) - start
			deleted += touching.deleted - overlap
			inserted += touching.inserted - overlap
			end = max(end, start+size)
			touching.next()
		}
		composed.ranges = append(composed.ranges, mapRange{from, deleted, inserted})
	}
	return composed
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
