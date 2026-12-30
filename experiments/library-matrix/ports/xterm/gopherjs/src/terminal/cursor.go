package terminal

import (
	"matrix/xterm/src/buffer"
	"matrix/xterm/src/parser"
)

// Cursor movement, tab stops, line feeds and what DECSC keeps.

func (h *Handler) lineFeed() {
	b := h.Screens.Active
	h.markCursorRow()
	if h.ConvertEOL {
		b.X = 0
	}
	b.Y++
	if b.Y == b.ScrollBottom+1 {
		b.Y--
		h.scroll(false)
	} else if b.Y >= h.Screens.Rows {
		b.Y = h.Screens.Rows - 1
	} else {
		b.CursorLine().IsWrapped = false
	}
	if b.X >= h.Screens.Cols {
		b.X--
	}
	h.markCursorRow()
}

func (h *Handler) carriageReturn() { h.Screens.Active.X = 0 }

func (h *Handler) backspace() {
	b := h.Screens.Active
	if !h.Modes.ReverseWraparound {
		h.restrictCursor()
		if b.X > 0 {
			b.X--
		}
		return
	}
	h.restrictCursorTo(h.Screens.Cols)
	if b.X > 0 {
		b.X--
	} else if b.Y > b.ScrollTop && b.Y <= b.ScrollBottom && b.CursorLine().IsWrapped {
		b.CursorLine().IsWrapped = false
		b.Y--
		b.X = h.Screens.Cols - 1
		// A wide character that did not fit leaves an empty last cell.
		if line := b.CursorLine(); line.HasWidth(b.X) && !line.HasContent(b.X) {
			b.X--
		}
	}
	h.restrictCursor()
}

func (h *Handler) tab() {
	if b := h.Screens.Active; b.X < h.Screens.Cols {
		b.X = b.NextStop(b.X)
	}
}

func (h *Handler) index() {
	b := h.Screens.Active
	h.restrictCursor()
	b.Y++
	if b.Y == b.ScrollBottom+1 {
		b.Y--
		h.scroll(false)
	} else if b.Y >= h.Screens.Rows {
		b.Y = h.Screens.Rows - 1
	}
	h.restrictCursor()
}

func (h *Handler) nextLine() {
	h.Screens.Active.X = 0
	h.index()
}

func (h *Handler) reverseIndex() {
	b := h.Screens.Active
	h.restrictCursor()
	if b.Y == b.ScrollTop {
		b.Lines.ShiftUp(b.Row(), b.ScrollBottom-b.ScrollTop)
		b.Lines.Set(b.Row(), b.BlankLine(h.eraseAttributes(), false))
		h.markScrollRegion()
	} else {
		b.Y--
		h.restrictCursor()
	}
}

func (h *Handler) tabSet() {
	b := h.Screens.Active
	b.Tabs[b.X] = true
}

func (h *Handler) tabClear(p *parser.Params) {
	b := h.Screens.Active
	switch p.At(0) {
	case 0:
		delete(b.Tabs, b.X)
	case 3:
		clear(b.Tabs)
	}
}

func (h *Handler) cursorForwardTab(p *parser.Params) {
	b := h.Screens.Active
	if b.X >= h.Screens.Cols {
		return
	}
	for i := 0; i < p.Count(); i++ {
		b.X = b.NextStop(b.X)
	}
}

func (h *Handler) cursorBackwardTab(p *parser.Params) {
	b := h.Screens.Active
	if b.X >= h.Screens.Cols {
		return
	}
	for i := 0; i < p.Count(); i++ {
		b.X = b.PreviousStop(b.X)
	}
}

func (h *Handler) cursorUp(p *parser.Params) {
	count := p.Count()
	if b := h.Screens.Active; b.Y >= b.ScrollTop {
		count = min(count, b.Y-b.ScrollTop)
	}
	h.moveCursor(0, -count)
}

func (h *Handler) cursorDown(p *parser.Params) {
	count := p.Count()
	if b := h.Screens.Active; b.Y <= b.ScrollBottom {
		count = min(count, b.ScrollBottom-b.Y)
	}
	h.moveCursor(0, count)
}

func (h *Handler) cursorForward(p *parser.Params) { h.moveCursor(p.Count(), 0) }

func (h *Handler) cursorBackward(p *parser.Params) { h.moveCursor(-p.Count(), 0) }

func (h *Handler) cursorNextLine(p *parser.Params) {
	h.cursorDown(p)
	h.Screens.Active.X = 0
}

func (h *Handler) cursorPrecedingLine(p *parser.Params) {
	h.cursorUp(p)
	h.Screens.Active.X = 0
}

func (h *Handler) cursorCharAbsolute(p *parser.Params) {
	h.setCursor(p.Count()-1, h.Screens.Active.Y)
}

func (h *Handler) cursorPosition(p *parser.Params) {
	x := 0
	if p.Len() >= 2 {
		x = max(p.At(1), 1) - 1
	}
	h.setCursor(x, p.Count()-1)
}

func (h *Handler) linePositionAbsolute(p *parser.Params) {
	h.setCursor(h.Screens.Active.X, p.Count()-1)
}

func (h *Handler) verticalPositionRelative(p *parser.Params) { h.moveCursor(0, p.Count()) }

func (h *Handler) setScrollRegion(p *parser.Params) {
	b := h.Screens.Active
	top := p.Count()
	bottom := 0
	if p.Len() >= 2 {
		bottom = p.At(1)
	}
	if bottom == 0 || bottom > h.Screens.Rows {
		bottom = h.Screens.Rows
	}
	if bottom > top {
		b.ScrollTop, b.ScrollBottom = top-1, bottom-1
		h.setCursor(0, 0)
	}
}

func (h *Handler) saveCursor() {
	b := h.Screens.Active
	b.Saved = buffer.SavedCursor{
		X: b.X, Y: b.Row(), Fg: h.Attributes.Fg, Bg: h.Attributes.Bg, Charset: h.charsets.active,
	}
}

// restoreCursor leaves the extended attributes, which are not saved.
func (h *Handler) restoreCursor() {
	b := h.Screens.Active
	b.X = b.Saved.X
	b.Y = max(b.Saved.Y-b.YBase, 0)
	h.Attributes.Fg, h.Attributes.Bg = b.Saved.Fg, b.Saved.Bg
	h.charsets.active = b.Saved.Charset
	h.restrictCursor()
}
