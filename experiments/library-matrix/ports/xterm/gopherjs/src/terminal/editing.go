package terminal

import (
	"matrix/xterm/src/buffer"
	"matrix/xterm/src/parser"
)

// Erasing, inserting, deleting and scrolling of cells and lines.

func (h *Handler) eraseCells(y, start, end int, clearWrap, respectProtect bool) {
	b := h.Screens.Active
	line := b.Lines.At(b.YBase + y)
	if line == nil {
		return
	}
	line.ReplaceCells(start, end, h.eraseCell(), respectProtect)
	if clearWrap {
		line.IsWrapped = false
	}
}

func (h *Handler) resetLine(y int, respectProtect bool) {
	b := h.Screens.Active
	line := b.Lines.At(b.YBase + y)
	if line == nil {
		return
	}
	line.Fill(h.eraseCell(), respectProtect)
	b.Markers.ClearLine(b.YBase + y)
	line.IsWrapped = false
}

func (h *Handler) eraseInDisplay(p *parser.Params, respectProtect bool) {
	b := h.Screens.Active
	cols, rows := h.Screens.Cols, h.Screens.Rows
	h.restrictCursorTo(cols)
	switch p.At(0) {
	case 0:
		h.DirtyRows.mark(b.Y)
		h.eraseCells(b.Y, b.X, cols, b.X == 0, respectProtect)
		for y := b.Y + 1; y < rows; y++ {
			h.resetLine(y, respectProtect)
		}
		h.DirtyRows.mark(rows)
	case 1:
		h.DirtyRows.mark(b.Y)
		h.eraseCells(b.Y, 0, b.X+1, true, respectProtect)
		if b.X+1 >= cols {
			// The original leaves out the scrollback here and changes line Y+1 of it.
			b.Lines.At(b.Y + 1).IsWrapped = false
		}
		for y := b.Y - 1; y >= 0; y-- {
			h.resetLine(y, respectProtect)
		}
		h.DirtyRows.mark(0)
	case 2:
		h.DirtyRows.mark(rows - 1)
		for y := rows - 1; y >= 0; y-- {
			h.resetLine(y, respectProtect)
		}
		h.DirtyRows.mark(0)
	case 3:
		if scrollback := b.Lines.Len() - rows; scrollback > 0 {
			b.Lines.TrimStart(scrollback)
			b.YBase = max(b.YBase-scrollback, 0)
			b.YDisp = max(b.YDisp-scrollback, 0)
		}
	}
}

func (h *Handler) eraseInLine(p *parser.Params, respectProtect bool) {
	b := h.Screens.Active
	cols := h.Screens.Cols
	h.restrictCursorTo(cols)
	switch p.At(0) {
	case 0:
		h.eraseCells(b.Y, b.X, cols, b.X == 0, respectProtect)
	case 1:
		h.eraseCells(b.Y, 0, b.X+1, false, respectProtect)
	case 2:
		h.eraseCells(b.Y, 0, cols, true, respectProtect)
	}
	h.markCursorRow()
}

func (h *Handler) insertChars(p *parser.Params) {
	b := h.Screens.Active
	h.restrictCursor()
	if line := b.CursorLine(); line != nil {
		line.InsertCells(b.X, p.Count(), h.eraseCell())
		h.markCursorRow()
	}
}

func (h *Handler) deleteChars(p *parser.Params) {
	b := h.Screens.Active
	h.restrictCursor()
	if line := b.CursorLine(); line != nil {
		line.DeleteCells(b.X, p.Count(), h.eraseCell())
		h.markCursorRow()
	}
}

func (h *Handler) eraseChars(p *parser.Params) {
	b := h.Screens.Active
	h.restrictCursor()
	if line := b.CursorLine(); line != nil {
		line.ReplaceCells(b.X, offset(b.X, p.Count()), h.eraseCell(), false)
		h.markCursorRow()
	}
}

func (h *Handler) isInScrollRegion() bool {
	b := h.Screens.Active
	return b.Y >= b.ScrollTop && b.Y <= b.ScrollBottom
}

// rotateLines repeatedly takes one line out and puts a blank one in elsewhere.
func (h *Handler) rotateLines(count, from, to int, attributes buffer.Attributes) {
	b := h.Screens.Active
	for ; count > 0; count-- {
		b.Lines.Remove(b.YBase + from)
		b.Lines.Insert(b.YBase+to, b.BlankLine(attributes, false))
	}
}

func (h *Handler) insertLines(p *parser.Params) {
	b := h.Screens.Active
	h.restrictCursor()
	if h.isInScrollRegion() {
		h.rotateLines(p.Count(), b.ScrollBottom, b.Y, h.eraseAttributes())
		h.DirtyRows.markRange(b.Y, b.ScrollBottom)
		b.X = 0
	}
}

func (h *Handler) deleteLines(p *parser.Params) {
	b := h.Screens.Active
	h.restrictCursor()
	if h.isInScrollRegion() {
		h.rotateLines(p.Count(), b.Y, b.ScrollBottom, h.eraseAttributes())
		h.DirtyRows.markRange(b.Y, b.ScrollBottom)
		b.X = 0
	}
}

func (h *Handler) scrollUp(p *parser.Params) {
	b := h.Screens.Active
	h.rotateLines(p.Count(), b.ScrollTop, b.ScrollBottom, h.eraseAttributes())
	h.markScrollRegion()
}

func (h *Handler) scrollDown(p *parser.Params) {
	b := h.Screens.Active
	h.rotateLines(p.Count(), b.ScrollBottom, b.ScrollTop, buffer.Attributes{})
	h.markScrollRegion()
}

// editRegion changes every line of the scroll region if the cursor is inside of it.
func (h *Handler) editRegion(edit func(line *buffer.Line)) {
	if !h.isInScrollRegion() {
		return
	}
	b := h.Screens.Active
	for y := b.ScrollTop; y <= b.ScrollBottom; y++ {
		line := b.Lines.At(b.YBase + y)
		edit(line)
		line.IsWrapped = false
	}
	h.markScrollRegion()
}

func (h *Handler) scrollLeft(p *parser.Params) {
	h.editRegion(func(line *buffer.Line) { line.DeleteCells(0, p.Count(), h.eraseCell()) })
}

func (h *Handler) scrollRight(p *parser.Params) {
	h.editRegion(func(line *buffer.Line) { line.InsertCells(0, p.Count(), h.eraseCell()) })
}

func (h *Handler) insertColumns(p *parser.Params) {
	h.editRegion(func(line *buffer.Line) { line.InsertCells(h.Screens.Active.X, p.Count(), h.eraseCell()) })
}

func (h *Handler) deleteColumns(p *parser.Params) {
	h.editRegion(func(line *buffer.Line) { line.DeleteCells(h.Screens.Active.X, p.Count(), h.eraseCell()) })
}

// selectProtected is DECSCA.
func (h *Handler) selectProtected(p *parser.Params) {
	switch p.At(0) {
	case 1:
		h.Attributes.Bg |= buffer.BgProtected
	case 0, 2:
		h.Attributes.Bg &^= buffer.BgProtected
	}
}

// screenAlignmentPattern is DECALN: it fills the screen with E.
func (h *Handler) screenAlignmentPattern() {
	b := h.Screens.Active
	cell := buffer.NewCell('E', buffer.Attributes{Fg: h.Attributes.Fg, Bg: h.Attributes.Bg})
	h.setCursor(0, 0)
	for y := 0; y < h.Screens.Rows; y++ {
		if line := b.Lines.At(b.Row() + y); line != nil {
			line.Fill(cell, false)
			line.IsWrapped = false
		}
	}
	h.DirtyRows.markRange(0, h.Screens.Rows-1)
	h.setCursor(0, 0)
}
