// Package terminal is the core that turns bytes into a screen.
package terminal

import (
	"math"

	"matrix/xterm/src/buffer"
	"matrix/xterm/src/charset"
	"matrix/xterm/src/parser"
)

// DirtyRows are the rows a write has touched, for a renderer.
type DirtyRows struct{ Start, End int }

func (d *DirtyRows) mark(y int) {
	if y < d.Start {
		d.Start = y
	} else if y > d.End {
		d.End = y
	}
}

func (d *DirtyRows) markRange(first, last int) {
	d.Start = min(d.Start, first, last)
	d.End = max(d.End, first, last)
}

// charsetSlots are the designated sets G0 to G3 and the one in use.
type charsetSlots struct {
	designated [4]charset.Charset
	level      int
	active     charset.Charset
}

func (s *charsetSlots) setLevel(level int) {
	s.level = level
	s.active = s.designated[level]
}

func (s *charsetSlots) designate(level int, charset charset.Charset) {
	s.designated[level] = charset
	if s.level == level {
		s.active = charset
	}
}

// Handler is the state that sequences act on. Its methods are grouped by topic in the files of this
// package.
type Handler struct {
	Screens       *buffer.Service
	Links         *buffer.Links
	DirtyRows     DirtyRows
	Attributes    buffer.Attributes
	Modes         Modes
	MouseProtocol MouseProtocol
	MouseEncoding MouseEncoding

	// These survive a reset.
	CursorHidden bool
	ConvertEOL   bool
	CursorBlink  bool
	WindowTitle  string
	IconName     string

	charsets charsetSlots
	parser   *parser.Parser
	onReply  func(reply string)
}

func newHandler(options buffer.Options, cols, rows int, onReply func(reply string)) *Handler {
	links := buffer.NewLinks()
	h := &Handler{
		Screens: buffer.NewService(options, links, cols, rows),
		Links:   links,
		Modes:   defaultModes(),
		onReply: onReply,
	}
	h.parser = parser.New(h.print)
	h.registerCSI()
	h.registerExecute()
	h.registerESC()
	h.registerStrings()
	return h
}

// eraseAttributes returns the attributes of erased cells, which keep the background colour and
// nothing else.
func (h *Handler) eraseAttributes() buffer.Attributes {
	return buffer.Attributes{Bg: h.Attributes.Bg & buffer.ColorMask}
}

func (h *Handler) eraseCell() *buffer.Cell { return buffer.NewCell(0, h.eraseAttributes()) }

// fullReset is RIS.
func (h *Handler) fullReset() {
	h.parser.Reset()
	h.Attributes = buffer.Attributes{}
	h.Screens.Reset()
	h.markScrollRegion()
	h.charsets = charsetSlots{}
	h.Modes = defaultModes()
	h.MouseProtocol = MouseNone
	h.MouseEncoding = MouseEncodingDefault
}

func (h *Handler) markCursorRow() { h.DirtyRows.mark(h.Screens.Active.Y) }

func (h *Handler) markScrollRegion() {
	b := h.Screens.Active
	h.DirtyRows.markRange(b.ScrollTop, b.ScrollBottom)
}

func (h *Handler) scroll(isWrapped bool) {
	h.Screens.Scroll(h.eraseAttributes(), isWrapped)
	h.markScrollRegion()
}

func clamp(value, low, high int) int { return min(max(value, low), high) }

// restrictCursor moves the cursor into the screen, or into the scroll region in origin mode.
func (h *Handler) restrictCursor() { h.restrictCursorTo(h.Screens.Cols - 1) }

func (h *Handler) restrictCursorTo(maxCol int) {
	b := h.Screens.Active
	b.X = clamp(b.X, 0, maxCol)
	if h.Modes.Origin {
		b.Y = clamp(b.Y, b.ScrollTop, b.ScrollBottom)
	} else {
		b.Y = clamp(b.Y, 0, h.Screens.Rows-1)
	}
	h.markCursorRow()
}

func (h *Handler) setCursor(x, y int) {
	b := h.Screens.Active
	h.markCursorRow()
	b.X, b.Y = x, y
	if h.Modes.Origin {
		b.Y = offset(b.ScrollTop, y)
	}
	h.restrictCursor()
	h.markCursorRow()
}

func (h *Handler) moveCursor(x, y int) {
	b := h.Screens.Active
	h.restrictCursor()
	h.setCursor(offset(b.X, x), offset(b.Y, y))
}

// offset moves a position on the screen, which is not negative, by a parameter of any size.
func offset(position, by int) int {
	if by > math.MaxInt32-position {
		return math.MaxInt32
	}
	return position + by
}
