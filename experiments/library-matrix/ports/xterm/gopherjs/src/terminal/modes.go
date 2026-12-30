package terminal

import (
	"matrix/xterm/src/buffer"
	"matrix/xterm/src/parser"
)

// MouseProtocol is a mouse tracking protocol, by the events it reports.
type MouseProtocol int

const (
	MouseNone MouseProtocol = iota
	MouseX10
	MouseVT200
	MouseDrag
	MouseAny
)

func (p MouseProtocol) String() string {
	return [...]string{"NONE", "X10", "VT200", "DRAG", "ANY"}[p]
}

// MouseEncoding is the format of mouse reports.
type MouseEncoding int

const (
	MouseEncodingDefault MouseEncoding = iota
	MouseEncodingSGR
	MouseEncodingSGRPixels
)

func (e MouseEncoding) String() string {
	return [...]string{"DEFAULT", "SGR", "SGR_PIXELS"}[e]
}

// CursorShape is what DECSCUSR selects.
type CursorShape int

const (
	CursorDefault CursorShape = iota
	CursorBlock
	CursorUnderline
	CursorBar
)

func (s CursorShape) String() string {
	return [...]string{"default", "block", "underline", "bar"}[s]
}

// Modes are the modes that DECSTR and RIS reset.
type Modes struct {
	Insert                bool
	ApplicationCursorKeys bool
	ApplicationKeypad     bool
	BracketedPaste        bool
	Origin                bool
	ReverseWraparound     bool
	SendFocus             bool
	SynchronizedOutput    bool
	Wraparound            bool
	CursorShape           CursorShape
	CursorShapeBlink      bool
}

func defaultModes() Modes { return Modes{Wraparound: true} }

// changeMode returns the handler of SM or RM.
func (h *Handler) changeMode(enabled bool) func(p *parser.Params) {
	return func(p *parser.Params) {
		for i := 0; i < p.Len(); i++ {
			switch p.At(i) {
			case 4:
				h.Modes.Insert = enabled
			case 20:
				h.ConvertEOL = enabled
			}
		}
	}
}

// setModePrivate is DECSET.
func (h *Handler) setModePrivate(p *parser.Params) {
	for i := 0; i < p.Len(); i++ {
		switch mode := p.At(i); mode {
		case 1:
			h.Modes.ApplicationCursorKeys = true
		case 2:
			for level := 0; level < 4; level++ {
				h.charsets.designate(level, nil)
			}
		case 6:
			h.Modes.Origin = true
			h.setCursor(0, 0)
		case 7:
			h.Modes.Wraparound = true
		case 9:
			h.MouseProtocol = MouseX10
		case 12:
			h.CursorBlink = true
		case 25:
			h.CursorHidden = false
		case 45:
			h.Modes.ReverseWraparound = true
		case 66:
			h.Modes.ApplicationKeypad = true
		case 1000:
			h.MouseProtocol = MouseVT200
		case 1002:
			h.MouseProtocol = MouseDrag
		case 1003:
			h.MouseProtocol = MouseAny
		case 1004:
			h.Modes.SendFocus = true
		case 1006:
			h.MouseEncoding = MouseEncodingSGR
		case 1016:
			h.MouseEncoding = MouseEncodingSGRPixels
		case 1048:
			h.saveCursor()
		case 47, 1047, 1049:
			if mode == 1049 {
				h.saveCursor()
			}
			if h.Screens.ActivateAlternate(h.eraseAttributes()) {
				h.markScrollRegion()
			}
		case 2004:
			h.Modes.BracketedPaste = true
		case 2026:
			h.Modes.SynchronizedOutput = true
		}
	}
}

// resetModePrivate is DECRST.
func (h *Handler) resetModePrivate(p *parser.Params) {
	for i := 0; i < p.Len(); i++ {
		switch mode := p.At(i); mode {
		case 1:
			h.Modes.ApplicationCursorKeys = false
		case 6:
			h.Modes.Origin = false
			h.setCursor(0, 0)
		case 7:
			h.Modes.Wraparound = false
		case 12:
			h.CursorBlink = false
		case 25:
			h.CursorHidden = true
		case 45:
			h.Modes.ReverseWraparound = false
		case 66:
			h.Modes.ApplicationKeypad = false
		case 9, 1000, 1002, 1003:
			h.MouseProtocol = MouseNone
		case 1004:
			h.Modes.SendFocus = false
		case 1006, 1016:
			h.MouseEncoding = MouseEncodingDefault
		case 1048:
			h.restoreCursor()
		case 47, 1047, 1049:
			if h.Screens.ActivateNormal() {
				h.markScrollRegion()
			}
			if mode == 1049 {
				h.restoreCursor()
			}
		case 2004:
			h.Modes.BracketedPaste = false
		case 2026:
			h.Modes.SynchronizedOutput = false
		}
	}
}

// setCursorStyle is DECSCUSR.
func (h *Handler) setCursorStyle(p *parser.Params) {
	style := p.At(0)
	switch style {
	case 0:
		h.Modes.CursorShape = CursorDefault
	case 1, 2:
		h.Modes.CursorShape = CursorBlock
	case 3, 4:
		h.Modes.CursorShape = CursorUnderline
	case 5, 6:
		h.Modes.CursorShape = CursorBar
	}
	h.Modes.CursorShapeBlink = style%2 == 1
}

// softReset is DECSTR.
func (h *Handler) softReset() {
	b := h.Screens.Active
	h.CursorHidden = false
	b.ScrollTop = 0
	b.ScrollBottom = h.Screens.Rows - 1
	h.Attributes = buffer.Attributes{}
	h.Modes = defaultModes()
	h.charsets = charsetSlots{}
	b.Saved = buffer.SavedCursor{Y: b.YBase}
}
