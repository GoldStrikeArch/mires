package terminal

import (
	"matrix/xterm/src/buffer"
	"matrix/xterm/src/parser"
	"matrix/xterm/src/width"
)

// print puts a run of characters into the grid.
func (h *Handler) print(data []rune) {
	b := h.Screens.Active
	attributes := &h.Attributes
	charset := h.charsets.active
	cols := h.Screens.Cols
	line := b.CursorLine()
	h.markCursorRow()

	// Printing over the second half of a wide character clears the first.
	if b.X > 0 && len(data) > 0 && line.Width(b.X-1) == 2 {
		line.SetCodepoint(b.X-1, 0, 1, attributes)
	}

	preceding := h.parser.Preceding
	for _, code := range data {
		if code < 127 && charset != nil {
			code = charset.Translate(code)
		}
		properties := width.Of(code, preceding)
		cells := properties.Width()
		oldCells := 0
		if properties.ShouldJoin() {
			oldCells = preceding.Width()
		}
		preceding = properties

		if id := attributes.Extended.URLID; id != 0 {
			h.Links.AddLine(b.Markers, id, b.Row())
		}

		if b.X+cells-oldCells > cols {
			if h.Modes.Wraparound {
				// The last cells move along when the character that is being extended no longer fits.
				oldLine := line
				oldCol := b.X - oldCells
				h.wrapCursor(oldCells)
				line = b.CursorLine()
				if oldCells > 0 {
					line.CopyCellsFrom(oldLine, oldCol, 0, oldCells, false)
				}
				for col := oldCol; col < cols; col++ {
					oldLine.SetCodepoint(col, 0, 1, attributes)
				}
			} else {
				b.X = cols - 1
				if cells == 2 {
					continue
				}
			}
		}

		if properties.ShouldJoin() && b.X > 0 {
			target := b.X - 1
			if line.Width(target) == 0 {
				target--
			}
			line.AddCodepoint(target, code, cells)
			for ; oldCells < cells; oldCells++ {
				line.SetCodepoint(b.X, 0, 0, attributes)
				b.X++
			}
			continue
		}

		if h.Modes.Insert {
			line.InsertCells(b.X, cells-oldCells, buffer.NewCell(0, *attributes))
			if line.Width(cols-1) == 2 {
				line.SetCodepoint(cols-1, 0, 1, attributes)
			}
		}

		line.SetCodepoint(b.X, code, cells, attributes)
		b.X++
		for ; cells > 1; cells-- {
			line.SetCodepoint(b.X, 0, 0, attributes)
			b.X++
		}
	}
	h.parser.Preceding = preceding

	// What is left of a wide character whose first half was overwritten.
	if b.X < cols && len(data) > 0 && line.Width(b.X) == 0 && !line.HasContent(b.X) {
		line.SetCodepoint(b.X, 0, 1, attributes)
	}
	h.markCursorRow()
}

// wrapCursor continues in a column of the next row.
func (h *Handler) wrapCursor(col int) {
	b := h.Screens.Active
	b.X = col
	b.Y++
	if b.Y == b.ScrollBottom+1 {
		b.Y--
		h.scroll(true)
		return
	}
	b.Y = min(b.Y, h.Screens.Rows-1)
	b.CursorLine().IsWrapped = true
}

// repeatPrecedingCharacter is REP.
func (h *Handler) repeatPrecedingCharacter(p *parser.Params) {
	b := h.Screens.Active
	cells := h.parser.Preceding.Width()
	if h.parser.Preceding == 0 {
		return
	}
	codepoints := []rune(b.CursorLine().Text(b.X - cells))
	data := make([]rune, 0, len(codepoints)*p.Count())
	for i := 0; i < p.Count(); i++ {
		data = append(data, codepoints...)
	}
	h.print(data)
}
