package terminal

import (
	"strconv"
	"strings"

	"matrix/xterm/src/parser"
)

// Links and answers to queries.

// modeState is what DECRQM answers for a mode.
type modeState int

const (
	modeNotRecognized modeState = iota
	modeSet
	modeReset
	modePermanentlySet
	modePermanentlyReset
)

func stateOf(value bool) modeState {
	if value {
		return modeSet
	}
	return modeReset
}

func pair(first, second int) string { return strconv.Itoa(first) + ";" + strconv.Itoa(second) }

func (h *Handler) deviceAttributesPrimary(p *parser.Params) {
	if p.At(0) == 0 {
		h.onReply("\x1b[?1;2c")
	}
}

func (h *Handler) deviceAttributesSecondary(p *parser.Params) {
	if p.At(0) == 0 {
		h.onReply("\x1b[>0;276;0c")
	}
}

func (h *Handler) deviceStatus(p *parser.Params) {
	b := h.Screens.Active
	switch p.At(0) {
	case 5:
		h.onReply("\x1b[0n")
	case 6:
		h.onReply("\x1b[" + pair(b.Y+1, b.X+1) + "R")
	}
}

func (h *Handler) deviceStatusPrivate(p *parser.Params) {
	b := h.Screens.Active
	if p.At(0) == 6 {
		h.onReply("\x1b[?" + pair(b.Y+1, b.X+1) + "R")
	}
}

func (h *Handler) requestMode(p *parser.Params) {
	mode := p.At(0)
	state := modeNotRecognized
	switch mode {
	case 2:
		state = modePermanentlyReset
	case 4:
		state = stateOf(h.Modes.Insert)
	case 12:
		state = modePermanentlySet
	case 20:
		state = stateOf(h.ConvertEOL)
	}
	h.onReply("\x1b[" + pair(mode, int(state)) + "$y")
}

func (h *Handler) privateModeState(mode int) modeState {
	switch mode {
	case 1:
		return stateOf(h.Modes.ApplicationCursorKeys)
	case 6:
		return stateOf(h.Modes.Origin)
	case 7:
		return stateOf(h.Modes.Wraparound)
	case 8:
		return modePermanentlySet
	case 9:
		return stateOf(h.MouseProtocol == MouseX10)
	case 12:
		return stateOf(h.CursorBlink)
	case 25:
		return stateOf(!h.CursorHidden)
	case 45:
		return stateOf(h.Modes.ReverseWraparound)
	case 66:
		return stateOf(h.Modes.ApplicationKeypad)
	case 67, 1005, 1015:
		return modePermanentlyReset
	case 1000:
		return stateOf(h.MouseProtocol == MouseVT200)
	case 1002:
		return stateOf(h.MouseProtocol == MouseDrag)
	case 1003:
		return stateOf(h.MouseProtocol == MouseAny)
	case 1004:
		return stateOf(h.Modes.SendFocus)
	case 1006:
		return stateOf(h.MouseEncoding == MouseEncodingSGR)
	case 1016:
		return stateOf(h.MouseEncoding == MouseEncodingSGRPixels)
	case 1048:
		return modeSet
	case 47, 1047, 1049:
		return stateOf(h.Screens.IsAlternate())
	case 2004:
		return stateOf(h.Modes.BracketedPaste)
	case 2026:
		return stateOf(h.Modes.SynchronizedOutput)
	}
	return modeNotRecognized
}

func (h *Handler) requestModePrivate(p *parser.Params) {
	mode := p.At(0)
	h.onReply("\x1b[?" + pair(mode, int(h.privateModeState(mode))) + "$y")
}

// requestStatusString is DECRQSS.
func (h *Handler) requestStatusString(request string, _ *parser.Params) bool {
	status := "P0$r"
	switch request {
	case `"q`:
		status = `P1$r0"q`
		if h.Attributes.IsProtected() {
			status = `P1$r1"q`
		}
	case `"p`:
		status = `P1$r61;1"p`
	case "r":
		b := h.Screens.Active
		status = "P1$r" + pair(b.ScrollTop+1, b.ScrollBottom+1) + "r"
	case "m":
		status = "P1$r0m"
	case " q":
		// The style option is a block, 2, or 1 if it blinks.
		status = "P1$r2 q"
		if h.CursorBlink {
			status = "P1$r1 q"
		}
	}
	h.onReply("\x1b" + status + "\x1b\\")
	return true
}

// setHyperlink is OSC 8: `params;uri` opens a link and `;` closes it.
func (h *Handler) setHyperlink(data string) bool {
	params, uri, ok := strings.Cut(data, ";")
	if !ok {
		return true
	}
	params = strings.TrimSpace(params)
	if uri != "" {
		h.openHyperlink(params, uri)
		return true
	}
	if params != "" {
		return false
	}
	h.setURLID(0)
	return true
}

func (h *Handler) openHyperlink(params, uri string) {
	if h.Attributes.Extended.URLID != 0 {
		h.setURLID(0)
	}
	id := ""
	for _, param := range strings.Split(params, ":") {
		if value, ok := strings.CutPrefix(param, "id="); ok {
			id = value
			break
		}
	}
	b := h.Screens.Active
	h.setURLID(h.Links.Register(b.Markers, id, uri, b.Row()))
}

func (h *Handler) setURLID(id int) {
	h.Attributes.UpdateExtended(h.Attributes.Extended.WithURLID(id))
}
