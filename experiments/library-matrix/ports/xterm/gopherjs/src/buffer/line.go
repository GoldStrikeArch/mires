package buffer

import (
	"maps"
	"slices"
	"strings"
)

// 32-bit words per cell: content, foreground, background.
const (
	cellSize = 3
	fgWord   = 1
	bgWord   = 2
)

// Line is one row of cells. Combined text and extended attributes live beside the packed words and
// are only meaningful where a cell's flags say so.
type Line struct {
	data     []uint32
	combined map[int]string
	extended map[int]ExtendedAttrs
	length   int
	// IsWrapped says that the line continues the one above.
	IsWrapped bool
}

// NewLine returns a line of cols cells like fill.
func NewLine(cols int, fill *Cell, isWrapped bool) *Line {
	l := &Line{
		data:      make([]uint32, cols*cellSize),
		combined:  map[int]string{},
		extended:  map[int]ExtendedAttrs{},
		length:    cols,
		IsWrapped: isWrapped,
	}
	for i := 0; i < cols; i++ {
		l.SetCell(i, fill)
	}
	return l
}

func (l *Line) clone() *Line {
	return &Line{
		data:      slices.Clone(l.data[:l.length*cellSize]),
		combined:  maps.Clone(l.combined),
		extended:  maps.Clone(l.extended),
		length:    l.length,
		IsWrapped: l.IsWrapped,
	}
}

// Len returns the number of cells.
func (l *Line) Len() int { return l.length }

// word reads a word of a cell. Reads outside of the line are 0 and writes outside are dropped: a
// wide character cut off at the end of a line reports a trimmed length one past the line, and the
// cursor may stand past the last column.
func (l *Line) word(index, word int) uint32 {
	if index < 0 || index >= l.length {
		return 0
	}
	return l.data[index*cellSize+word]
}

func (l *Line) write(index int, content, fg, bg uint32) {
	if index < 0 || index >= l.length {
		return
	}
	cell := index * cellSize
	l.data[cell] = content
	l.data[cell+fgWord] = fg
	l.data[cell+bgWord] = bg
}

// Width returns 2 for a wide character and 0 for the cell after it.
func (l *Line) Width(index int) int { return int(l.word(index, 0) >> widthShift) }

// HasWidth reports whether a cell is not the second half of a wide character.
func (l *Line) HasWidth(index int) bool { return l.word(index, 0)&widthMask != 0 }

// HasContent reports whether a cell holds a character.
func (l *Line) HasContent(index int) bool { return l.word(index, 0)&contentMask != 0 }

func (l *Line) isProtected(index int) bool { return l.word(index, bgWord)&BgProtected != 0 }

// Text returns the text of a cell, empty for an empty cell.
func (l *Line) Text(index int) string {
	content := l.word(index, 0)
	if content&isCombined != 0 {
		return l.combined[index]
	}
	if codepoint := content & codepointMask; codepoint != 0 {
		return string(rune(codepoint))
	}
	return ""
}

// LoadCell copies a cell into cell.
func (l *Line) LoadCell(index int, cell *Cell) {
	cell.Content = l.word(index, 0)
	cell.Fg = l.word(index, fgWord)
	cell.Bg = l.word(index, bgWord)
	if cell.IsCombined() {
		cell.Combined = l.combined[index]
	}
	if cell.HasExtended() {
		cell.Extended = l.extended[index]
	}
}

// SetCell replaces a cell.
func (l *Line) SetCell(index int, cell *Cell) {
	if cell.IsCombined() {
		l.combined[index] = cell.Combined
	}
	if cell.HasExtended() {
		l.extended[index] = cell.Extended
	}
	l.write(index, cell.Content, cell.Fg, cell.Bg)
}

// SetCodepoint replaces a cell by a single code point.
func (l *Line) SetCodepoint(index int, codepoint rune, width int, attributes *Attributes) {
	if attributes.HasExtended() {
		l.extended[index] = attributes.Extended
	}
	l.write(index, uint32(codepoint)|uint32(width)<<widthShift, attributes.Fg, attributes.Bg)
}

// AddCodepoint stacks a combining character onto a cell. A width of 0 keeps the cell's width.
func (l *Line) AddCodepoint(index int, codepoint rune, width int) {
	content := l.word(index, 0)
	switch {
	case content&isCombined != 0:
		l.combined[index] += string(codepoint)
	case content&codepointMask != 0:
		l.combined[index] = string([]rune{rune(content & codepointMask), codepoint})
		content = content&^codepointMask | isCombined
	default:
		content = uint32(codepoint) | 1<<widthShift
	}
	if width != 0 {
		content = content&^widthMask | uint32(width)<<widthShift
	}
	l.write(index, content, l.word(index, fgWord), l.word(index, bgWord))
}

// clearHalf replaces one half of a wide character by an empty cell.
func (l *Line) clearHalf(index int, fill *Cell) {
	l.SetCodepoint(index, 0, 1, &fill.Attributes)
}

// InsertCells moves the cells from at on to the right.
func (l *Line) InsertCells(at, count int, fill *Cell) {
	at %= l.length
	if at > 0 && l.Width(at-1) == 2 {
		l.clearHalf(at-1, fill)
	}
	if count < l.length-at {
		cell := NewCell(0, fill.Attributes)
		for i := l.length - at - count - 1; i >= 0; i-- {
			l.LoadCell(at+i, cell)
			l.SetCell(at+count+i, cell)
		}
		for i := 0; i < count; i++ {
			l.SetCell(at+i, fill)
		}
	} else {
		for i := at; i < l.length; i++ {
			l.SetCell(i, fill)
		}
	}
	if l.Width(l.length-1) == 2 {
		l.clearHalf(l.length-1, fill)
	}
}

// DeleteCells moves the cells after the deleted ones to the left.
func (l *Line) DeleteCells(at, count int, fill *Cell) {
	at %= l.length
	if count < l.length-at {
		cell := NewCell(0, fill.Attributes)
		for i := 0; i < l.length-at-count; i++ {
			l.LoadCell(at+count+i, cell)
			l.SetCell(at+i, cell)
		}
		for i := l.length - count; i < l.length; i++ {
			l.SetCell(i, fill)
		}
	} else {
		for i := at; i < l.length; i++ {
			l.SetCell(i, fill)
		}
	}
	if at > 0 && l.Width(at-1) == 2 {
		l.clearHalf(at-1, fill)
	}
	if l.Width(at) == 0 && !l.HasContent(at) {
		l.clearHalf(at, fill)
	}
}

// ReplaceCells replaces the cells from start to end.
func (l *Line) ReplaceCells(start, end int, fill *Cell, respectProtect bool) {
	if start > 0 && l.Width(start-1) == 2 && !(respectProtect && l.isProtected(start-1)) {
		l.clearHalf(start-1, fill)
	}
	if end < l.length && l.Width(end-1) == 2 && !(respectProtect && l.isProtected(end)) {
		l.clearHalf(end, fill)
	}
	for i := start; i < min(end, l.length); i++ {
		if !(respectProtect && l.isProtected(i)) {
			l.SetCell(i, fill)
		}
	}
}

// resize changes the number of cells. Shrinking keeps the array, so growing back is free of copies.
func (l *Line) resize(cols int, fill *Cell) {
	oldLength := l.length
	l.length = cols
	if cols > oldLength {
		if len(l.data) < cols*cellSize {
			data := make([]uint32, cols*cellSize)
			copy(data, l.data)
			l.data = data
		}
		for i := oldLength; i < cols; i++ {
			l.SetCell(i, fill)
		}
	} else if cols < oldLength {
		maps.DeleteFunc(l.combined, func(index int, _ string) bool { return index >= cols })
		maps.DeleteFunc(l.extended, func(index int, _ ExtendedAttrs) bool { return index >= cols })
	}
}

// Fill replaces every cell.
func (l *Line) Fill(fill *Cell, respectProtect bool) {
	if respectProtect {
		for i := 0; i < l.length; i++ {
			if !l.isProtected(i) {
				l.SetCell(i, fill)
			}
		}
		return
	}
	l.combined = map[int]string{}
	l.extended = map[int]ExtendedAttrs{}
	for i := 0; i < l.length; i++ {
		l.SetCell(i, fill)
	}
}

func (l *Line) copyFrom(line *Line) {
	if l.length == line.length {
		copy(l.data, line.data[:line.length*cellSize])
	} else {
		l.data = slices.Clone(line.data[:line.length*cellSize])
	}
	l.length = line.length
	l.combined = maps.Clone(line.combined)
	l.extended = maps.Clone(line.extended)
	l.IsWrapped = line.IsWrapped
}

func (l *Line) trimmedLength() int {
	for i := l.length - 1; i >= 0; i-- {
		if l.HasContent(i) {
			return i + l.Width(i)
		}
	}
	return 0
}

// CopyCellsFrom copies cells of a line, which may be this one, and all of its combined text from
// sourceCol on.
func (l *Line) CopyCellsFrom(source *Line, sourceCol, col, count int, reverse bool) {
	if reverse {
		for i := count - 1; i >= 0; i-- {
			l.copyCell(source, sourceCol+i, col+i)
		}
	} else {
		for i := 0; i < count; i++ {
			l.copyCell(source, sourceCol+i, col+i)
		}
	}
	if len(source.combined) == 0 {
		return
	}
	indexes := make([]int, 0, len(source.combined))
	for index := range source.combined {
		if index >= sourceCol {
			indexes = append(indexes, index)
		}
	}
	// In ascending order: within one line, text may be overwritten before it is read.
	slices.Sort(indexes)
	for _, index := range indexes {
		l.combined[index-sourceCol+col] = source.combined[index]
	}
}

func (l *Line) copyCell(source *Line, from, to int) {
	bg := source.word(from, bgWord)
	l.write(to, source.word(from, 0), source.word(from, fgWord), bg)
	if bg&bgHasExtended != 0 {
		l.extended[to] = source.extended[from]
	}
}

// TrimmedText returns the text of the line up to its last cell with content.
func (l *Line) TrimmedText() string {
	var text strings.Builder
	end := min(l.length, l.trimmedLength())
	for col := 0; col < end; col += max(l.Width(col), 1) {
		if cell := l.Text(col); cell != "" {
			text.WriteString(cell)
		} else {
			text.WriteByte(' ')
		}
	}
	return text.String()
}
