package transform

// Mapping is a pipeline of step maps. A mirror records that one map undoes another: a position
// deleted by the first is then recovered at the second.
type Mapping struct {
	Maps     []*StepMap
	mirrors  []mirror
	from, to int
	ownsData bool // False while the slices are shared with the mapping that this is a slice of.
}

type mirror struct{ a, b int }

const noMirror = -1

func newMapping() *Mapping { return &Mapping{ownsData: true} }

// Slice returns a mapping of the maps from an index on.
func (m *Mapping) Slice(from int) *Mapping {
	return &Mapping{Maps: m.Maps, mirrors: m.mirrors, from: from, to: len(m.Maps)}
}

func (m *Mapping) appendMap(stepMap *StepMap, mirrors int) {
	if !m.ownsData {
		m.Maps = append([]*StepMap{}, m.Maps...)
		m.mirrors = append([]mirror(nil), m.mirrors...)
		m.ownsData = true
	}
	m.Maps = append(m.Maps, stepMap)
	m.to = len(m.Maps)
	if mirrors != noMirror {
		m.SetMirror(len(m.Maps)-1, mirrors)
	}
}

// SetMirror records that the maps at two indices undo each other.
func (m *Mapping) SetMirror(a, b int) { m.mirrors = append(m.mirrors, mirror{a, b}) }

func (m *Mapping) mirrorOf(n int) int {
	for _, pair := range m.mirrors {
		if pair.a == n {
			return pair.b
		}
		if pair.b == n {
			return pair.a
		}
	}
	return noMirror
}

// mirrorAhead returns the later map that undoes the map at n, if it is part of this slice.
func (m *Mapping) mirrorAhead(n int) int {
	if found := m.mirrorOf(n); found > n && found < m.to {
		return found
	}
	return noMirror
}

func (m *Mapping) Invert() *Mapping {
	inverse := newMapping()
	total := m.to - m.from
	for i := m.to - 1; i >= m.from; i-- {
		found := m.mirrorAhead(i)
		if found != noMirror {
			found = total - (found - m.from) - 1
		}
		inverse.appendMap(m.Maps[i].invert(), found)
	}
	return inverse
}

// Map maps a position. With assoc below zero, it stays before inserted content.
func (m *Mapping) Map(pos, assoc int) int {
	if len(m.mirrors) > 0 {
		return m.MapResult(pos, assoc).Pos
	}
	for _, stepMap := range m.Maps[m.from:m.to] {
		pos = stepMap.Map(pos, assoc)
	}
	return pos
}

// MapResult is Map with what was deleted around the position.
func (m *Mapping) MapResult(pos, assoc int) *MapResult {
	var deletion Deletion
	for i := m.from; i < m.to; i++ {
		result := m.Maps[i].MapResult(pos, assoc)
		if result.recover != nil {
			if found := m.mirrorAhead(i); found != noMirror {
				i = found
				pos = m.Maps[found].recover(result.recover)
				continue
			}
		}
		deletion |= result.deletion
		pos = result.Pos
	}
	return &MapResult{Pos: pos, deletion: deletion}
}
