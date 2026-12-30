package terminal

import "matrix/xterm/src/buffer"

const (
	// maxParseLen is the number of code units decoded and parsed at a time.
	maxParseLen = 131072

	minimumCols = 2
	minimumRows = 1
)

// Terminal takes bytes in and keeps a grid of cells.
type Terminal struct {
	*Handler
	utf16      utf16Decoder
	utf8       utf8Decoder
	codepoints []rune
}

// New returns a terminal that answers queries through onReply.
func New(options buffer.Options, cols, rows int, onReply func(reply string)) *Terminal {
	return &Terminal{Handler: newHandler(options, max(cols, minimumCols), max(rows, minimumRows), onReply)}
}

// WriteUTF16 processes output that is a string in JavaScript.
func (t *Terminal) WriteUTF16(data []uint16) {
	t.startWrite(len(data))
	for len(data) > 0 {
		chunk := data[:min(len(data), maxParseLen)]
		size := t.utf16.decode(chunk, t.codepoints)
		t.parser.Parse(t.codepoints[:size])
		data = data[len(chunk):]
	}
}

// Write processes output in UTF-8.
func (t *Terminal) Write(data []byte) {
	t.startWrite(len(data))
	for len(data) > 0 {
		chunk := data[:min(len(data), maxParseLen)]
		size := t.utf8.decode(chunk, t.codepoints)
		t.parser.Parse(t.codepoints[:size])
		data = data[len(chunk):]
	}
}

func (t *Terminal) startWrite(length int) {
	// A character that was kept from the last chunk comes on top.
	if needed := min(length, maxParseLen) + 1; len(t.codepoints) < needed {
		t.codepoints = make([]rune, needed)
	}
	y := t.Screens.Active.Y
	t.DirtyRows = DirtyRows{y, y}
}

// Resize changes the size and rewraps the lines.
func (t *Terminal) Resize(cols, rows int) {
	if cols != t.Screens.Cols || rows != t.Screens.Rows {
		t.Screens.Resize(max(cols, minimumCols), max(rows, minimumRows))
	}
}
