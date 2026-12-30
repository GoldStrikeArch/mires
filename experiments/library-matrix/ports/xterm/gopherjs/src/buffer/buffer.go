package buffer

import "matrix/xterm/src/charset"

const tabStopWidth = 8

// Options are the terminal options that the screens depend on.
type Options struct {
	Scrollback       int
	ReflowCursorLine bool
}

// SavedCursor is what DECSC saves.
type SavedCursor struct {
	X, Y    int
	Fg, Bg  uint32
	Charset charset.Charset
}

// Buffer is one screen with its scrollback.
type Buffer struct {
	Lines   *Lines
	Markers *Markers
	// First row of the viewport and first row of the screen, as indexes into Lines.
	YDisp, YBase int
	// Cursor, relative to the screen. X is one past the last column before a wrap.
	X, Y                    int
	ScrollTop, ScrollBottom int
	Tabs                    map[int]bool
	Saved                   SavedCursor

	hasScrollback bool
	options       Options
	links         *Links
	cols, rows    int
}

func newBuffer(hasScrollback bool, options Options, links *Links, cols, rows int) *Buffer {
	b := &Buffer{hasScrollback: hasScrollback, options: options, links: links, cols: cols, rows: rows}
	b.clear()
	return b
}

// Row returns the index in Lines of the cursor's row.
func (b *Buffer) Row() int { return b.YBase + b.Y }

// CursorLine returns the line the cursor is on.
func (b *Buffer) CursorLine() *Line { return b.Lines.At(b.Row()) }

// BlankLine returns a line of empty cells.
func (b *Buffer) BlankLine(attributes Attributes, isWrapped bool) *Line {
	return NewLine(b.cols, NewCell(0, attributes), isWrapped)
}

func (b *Buffer) maxLines(rows int) int {
	if b.hasScrollback {
		return rows + b.options.Scrollback
	}
	return rows
}

func (b *Buffer) fillViewportRows(attributes Attributes) {
	if b.Lines.Len() > 0 {
		return
	}
	for i := 0; i < b.rows; i++ {
		b.Lines.push(b.BlankLine(attributes, false))
	}
}

// clear leaves what DECSC saved.
func (b *Buffer) clear() {
	b.YDisp, b.YBase, b.X, b.Y = 0, 0, 0, 0
	b.Markers = &Markers{links: b.links}
	b.Lines = newLines(b.maxLines(b.rows), b.Markers)
	b.ScrollTop, b.ScrollBottom = 0, b.rows-1
	b.Tabs = map[int]bool{}
	b.addTabStops(0)
}

func (b *Buffer) resize(newCols, newRows int) {
	empty := NewCell(0, Attributes{})
	newMaxLen := b.maxLines(newRows)
	if newMaxLen > b.Lines.maxLen() {
		b.Lines.setMaxLen(newMaxLen)
	}

	if b.Lines.Len() > 0 {
		if b.cols < newCols {
			b.resizeLines(newCols, empty)
		}
		addToY := b.resizeRows(newCols, newRows, empty)
		if newMaxLen < b.Lines.maxLen() {
			if excess := b.Lines.Len() - newMaxLen; excess > 0 {
				b.Lines.TrimStart(excess)
				b.YBase = max(b.YBase-excess, 0)
				b.YDisp = max(b.YDisp-excess, 0)
				b.Saved.Y = max(b.Saved.Y-excess, 0)
			}
			b.Lines.setMaxLen(newMaxLen)
		}
		b.X = min(b.X, newCols-1)
		b.Y = min(b.Y, newRows-1) + addToY
		b.Saved.X = min(b.Saved.X, newCols-1)
		b.ScrollTop = 0
	}
	b.ScrollBottom = newRows - 1

	if b.hasScrollback {
		if newCols > b.cols {
			b.reflowLarger(newCols, newRows, empty)
		} else if newCols < b.cols {
			b.reflowSmaller(newCols, newRows, empty)
			b.resizeLines(newCols, empty)
		}
	}
	b.cols, b.rows = newCols, newRows
}

func (b *Buffer) resizeLines(cols int, empty *Cell) {
	for i := 0; i < b.Lines.Len(); i++ {
		b.Lines.At(i).resize(cols, empty)
	}
}

// resizeRows adds or removes rows and returns how far the cursor moves down for it.
func (b *Buffer) resizeRows(newCols, newRows int, empty *Cell) (addToY int) {
	for i := b.rows; i < newRows; i++ {
		if b.Lines.Len() >= newRows+b.YBase {
			continue
		}
		if b.YBase > 0 && b.Lines.Len() <= b.YBase+b.Y+addToY+1 {
			// There is scrollback and nothing below the cursor: scroll up.
			b.YBase--
			addToY++
			if b.YDisp > 0 {
				b.YDisp--
			}
		} else {
			b.Lines.push(NewLine(newCols, empty, false))
		}
	}
	for i := b.rows; i > newRows; i-- {
		if b.Lines.Len() <= newRows+b.YBase {
			continue
		}
		if b.Lines.Len() > b.YBase+b.Y+1 {
			// A line below the cursor.
			b.Lines.pop()
		} else {
			b.YBase++
			b.YDisp++
		}
	}
	return addToY
}

func (b *Buffer) reflowLarger(newCols, newRows int, empty *Cell) {
	toRemove := unwrapLines(b.Lines, b.cols, newCols, b.Row(), empty, b.options.ReflowCursorLine)
	if len(toRemove) == 0 {
		return
	}
	removed := removeLines(b.Lines, toRemove)
	for i := 0; i < removed; i++ {
		if b.YBase == 0 {
			if b.Y > 0 {
				b.Y--
			}
			if b.Lines.Len() < newRows {
				b.Lines.push(NewLine(newCols, empty, false))
			}
		} else {
			if b.YDisp == b.YBase {
				b.YDisp--
			}
			b.YBase--
		}
	}
	b.Saved.Y = max(b.Saved.Y-removed, 0)
}

func (b *Buffer) reflowSmaller(newCols, newRows int, empty *Cell) {
	var insertions []insertion
	inserted := 0
	// Backwards, because lines at the start may be trimmed.
	for end := b.Lines.Len(); end > 0; {
		start := end - 1
		last := b.Lines.At(start)
		if last == nil || !last.IsWrapped && last.trimmedLength() <= newCols {
			end = start
			continue
		}
		for start > 0 && b.Lines.At(start).IsWrapped {
			start--
		}
		if hasCursor := b.Row() >= start && b.Row() < end; b.options.ReflowCursorLine || !hasCursor {
			group := make([]*Line, end-start)
			for i := range group {
				group[i] = b.Lines.At(start + i)
			}
			added, count := wrapGroup(group, b.cols, newCols, empty)
			filled := b.Lines.Len()
			if b.YBase == 0 && b.Y != b.Lines.Len()-1 {
				filled = b.Y
			}
			trimmed := max(0, filled-b.Lines.maxLen()+count)
			if count > 0 {
				insertions = append(insertions, insertion{end + inserted, added})
				inserted += count
			}
			for i := trimmed; i < count; i++ {
				b.moveViewportDown(newRows, inserted)
			}
			b.Saved.Y = min(b.Saved.Y+count, b.YBase+newRows-1)
		}
		end = start
	}
	if len(insertions) > 0 {
		insertLines(b.Lines, insertions, inserted)
	}
}

// moveViewportDown makes room on the screen for one of the inserted lines.
func (b *Buffer) moveViewportDown(newRows, inserted int) {
	switch {
	case b.YBase > 0:
		if b.YBase < min(b.Lines.maxLen(), b.Lines.Len()+inserted)-newRows {
			if b.YBase == b.YDisp {
				b.YDisp++
			}
			b.YBase++
		}
	case b.Y < newRows-1:
		b.Y++
		b.Lines.pop()
	default:
		b.YBase++
		b.YDisp++
	}
}

func (b *Buffer) addTabStops(from int) {
	for col := from; col < b.cols; col += tabStopWidth {
		b.Tabs[col] = true
	}
}

// extendTabStops continues the tab stops after a resize from the last one before col.
func (b *Buffer) extendTabStops(col int) {
	if !b.Tabs[col] {
		col = b.PreviousStop(col)
	}
	b.addTabStops(col)
}

// PreviousStop returns the tab stop before a column.
func (b *Buffer) PreviousStop(from int) int {
	col := from - 1
	for !b.Tabs[col] && col > 0 {
		col--
	}
	return b.clampCol(col)
}

// NextStop returns the tab stop after a column.
func (b *Buffer) NextStop(from int) int {
	col := from + 1
	for !b.Tabs[col] && col < b.cols {
		col++
	}
	return b.clampCol(col)
}

func (b *Buffer) clampCol(col int) int { return min(max(col, 0), b.cols-1) }
