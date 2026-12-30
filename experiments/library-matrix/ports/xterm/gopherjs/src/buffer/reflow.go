package buffer

import "slices"

// Rewrapping of wrapped lines when the width changes. A group is a line and the wrapped lines below
// it.

type lineRange struct{ start, count int }

type insertion struct {
	start int
	lines []*Line
}

// wrappedLen returns the length of a line of a group, without the empty last cell that a wide
// character leaves when it wraps.
func wrappedLen(group []*Line, index, cols int) int {
	line := group[index]
	if index == len(group)-1 {
		return line.trimmedLength()
	}
	endsEmpty := !line.HasContent(cols-1) && line.Width(cols-1) == 1
	if endsEmpty && group[index+1].Width(0) == 2 {
		return cols - 1
	}
	return cols
}

// unwrapLines moves cells up within every group and returns the lines that are left empty.
func unwrapLines(lines *Lines, oldCols, newCols, cursorRow int, empty *Cell, reflowCursorLine bool) []lineRange {
	var toRemove []lineRange
	for y := 0; y < lines.Len()-1; {
		group := []*Line{lines.At(y)}
		end := y + 1
		for ; end < lines.Len() && lines.At(end).IsWrapped; end++ {
			group = append(group, lines.At(end))
		}
		hasCursor := cursorRow >= y && cursorRow < end
		if len(group) > 1 && (reflowCursorLine || !hasCursor) {
			if removable := unwrapGroup(group, oldCols, newCols, empty); removable > 0 {
				toRemove = append(toRemove, lineRange{end - removable, removable})
			}
		}
		y = end
	}
	return toRemove
}

// unwrapGroup returns how many lines at the end of the group are left empty.
func unwrapGroup(group []*Line, oldCols, newCols int, empty *Cell) int {
	to, toCol := 0, wrappedLen(group, 0, oldCols)
	from, fromCol := 1, 0
	for from < len(group) {
		fromLen := wrappedLen(group, from, oldCols)
		count := min(fromLen-fromCol, newCols-toCol)
		group[to].CopyCellsFrom(group[from], fromCol, toCol, count, false)
		toCol += count
		if toCol == newCols {
			to++
			toCol = 0
		}
		fromCol += count
		if fromCol == fromLen {
			from++
			fromCol = 0
		}
		// A wide character must not be cut at the end of the line above.
		if toCol == 0 && to != 0 && group[to-1].Width(newCols-1) == 2 {
			group[to].CopyCellsFrom(group[to-1], newCols-1, toCol, 1, false)
			toCol++
			group[to-1].SetCell(newCols-1, empty)
		}
	}
	group[to].ReplaceCells(toCol, newCols, empty, false)

	removable := 0
	for i := len(group) - 1; i > 0 && (i > to || group[i].trimmedLength() == 0); i-- {
		removable++
	}
	return removable
}

// removeLines takes the emptied lines out in one pass and returns how many there were.
func removeLines(lines *Lines, ranges []lineRange) int {
	var kept []*Line
	removed := 0
	for index := 0; index < lines.Len(); {
		if len(ranges) > 0 && ranges[0].start == index {
			count := ranges[0].count
			ranges = ranges[1:]
			lines.markers.onDelete(index-removed, count)
			index += count
			removed += count
		} else {
			kept = append(kept, lines.At(index))
			index++
		}
	}
	for i, line := range kept {
		lines.Set(i, line)
	}
	lines.length = len(kept)
	return removed
}

// narrowerLens returns the line lengths of a group at a smaller width. A line is one cell shorter
// if a wide character would be cut.
func narrowerLens(group []*Line, oldCols, newCols int) []int {
	needed := 0
	for i := range group {
		needed += wrappedLen(group, i, oldCols)
	}
	var lens []int
	col, line := 0, 0
	for available := 0; available < needed; {
		if needed-available < newCols {
			return append(lens, needed-available)
		}
		col += newCols
		if oldLen := wrappedLen(group, line, oldCols); col > oldLen {
			col -= oldLen
			line++
		}
		length := newCols
		if group[line].Width(col-1) == 2 {
			col--
			length--
		}
		lens = append(lens, length)
		available += length
	}
	return lens
}

// wrapGroup rewraps a group to a smaller width. It returns the lines that are needed in addition,
// and how many there are: -1 if a line of empty cells needs none at all.
func wrapGroup(group []*Line, oldCols, newCols int, empty *Cell) (added []*Line, count int) {
	oldCount := len(group)
	from, fromCol := oldCount-1, group[oldCount-1].trimmedLength()
	lens := narrowerLens(group, oldCols, newCols)
	for len(group) < len(lens) {
		group = append(group, NewLine(newCols, empty, true))
	}

	// Backwards, because the cells move down within the same lines.
	to, toCol := len(lens)-1, 0
	if to >= 0 {
		toCol = lens[to]
	}
	for from >= 0 && to >= 0 {
		count := min(fromCol, toCol)
		group[to].CopyCellsFrom(group[from], fromCol-count, toCol-count, count, true)
		toCol -= count
		if toCol == 0 {
			to--
			if to >= 0 {
				toCol = lens[to]
			}
		}
		fromCol -= count
		if fromCol == 0 {
			from--
			fromCol = wrappedLen(group, max(from, 0), oldCols)
		}
	}

	// A wide character that moved to the next line leaves an empty cell.
	for i, length := range lens {
		if length < newCols {
			group[i].SetCell(length, empty)
		}
	}
	return group[oldCount:], len(lens) - oldCount
}

// insertLines puts the added lines into the list in one pass, dropping lines at the start that do
// not fit. insertions start with the last one.
func insertLines(lines *Lines, insertions []insertion, inserted int) {
	originals := make([]*Line, lines.Len())
	for i := range originals {
		originals[i] = lines.At(i)
	}
	var events []lineRange
	original := len(originals) - 1
	insertedSoFar := 0
	lines.length = min(lines.maxLen(), len(originals)+inserted)
	for index := lines.length - 1; index >= 0; {
		if len(insertions) > 0 && insertions[0].start > original+insertedSoFar {
			added := insertions[0].lines
			insertions = insertions[1:]
			for i := len(added) - 1; i >= 0; i-- {
				lines.setUnchecked(index, added[i])
				index--
			}
			events = append(events, lineRange{original + 1, len(added)})
			insertedSoFar += len(added)
		} else {
			lines.Set(index, originals[original])
			index--
			original--
		}
	}
	slices.Reverse(events)
	emitted := 0
	for _, event := range events {
		lines.markers.onInsert(event.start+emitted, event.count)
		emitted += event.count
	}
	if overflow := len(originals) + inserted - lines.maxLen(); overflow > 0 {
		lines.markers.onTrim(overflow)
	}
}
