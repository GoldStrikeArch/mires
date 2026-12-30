package terminal

import (
	"matrix/xterm/src/charset"
	"matrix/xterm/src/parser"
)

// Which sequence runs which handler.

func (h *Handler) registerCSI() {
	handlers := map[string]func(p *parser.Params){
		"@":   h.insertChars,
		" @":  h.scrollLeft,
		"A":   h.cursorUp,
		" A":  h.scrollRight,
		"B":   h.cursorDown,
		"C":   h.cursorForward,
		"D":   h.cursorBackward,
		"E":   h.cursorNextLine,
		"F":   h.cursorPrecedingLine,
		"G":   h.cursorCharAbsolute,
		"H":   h.cursorPosition,
		"I":   h.cursorForwardTab,
		"J":   func(p *parser.Params) { h.eraseInDisplay(p, false) },
		"?J":  func(p *parser.Params) { h.eraseInDisplay(p, true) },
		"K":   func(p *parser.Params) { h.eraseInLine(p, false) },
		"?K":  func(p *parser.Params) { h.eraseInLine(p, true) },
		"L":   h.insertLines,
		"M":   h.deleteLines,
		"P":   h.deleteChars,
		"S":   h.scrollUp,
		"T":   h.scrollDown,
		"X":   h.eraseChars,
		"Z":   h.cursorBackwardTab,
		"`":   h.cursorCharAbsolute,
		"a":   h.cursorForward,
		"b":   h.repeatPrecedingCharacter,
		"c":   h.deviceAttributesPrimary,
		">c":  h.deviceAttributesSecondary,
		"d":   h.linePositionAbsolute,
		"e":   h.verticalPositionRelative,
		"f":   h.cursorPosition,
		"g":   h.tabClear,
		"h":   h.changeMode(true),
		"?h":  h.setModePrivate,
		"l":   h.changeMode(false),
		"?l":  h.resetModePrivate,
		"m":   h.charAttributes,
		"n":   h.deviceStatus,
		"?n":  h.deviceStatusPrivate,
		"!p":  func(*parser.Params) { h.softReset() },
		" q":  h.setCursorStyle,
		"r":   h.setScrollRegion,
		"s":   func(*parser.Params) { h.saveCursor() },
		"u":   func(*parser.Params) { h.restoreCursor() },
		"'}":  h.insertColumns,
		"'~":  h.deleteColumns,
		"\"q": h.selectProtected,
		"$p":  h.requestMode,
		"?$p": h.requestModePrivate,
	}
	for id, handler := range handlers {
		handler := handler
		h.parser.OnCSI(id, func(p *parser.Params) bool {
			handler(p)
			return true
		})
	}
}

func (h *Handler) registerExecute() {
	h.parser.OnExecute('\b', h.backspace)
	h.parser.OnExecute('\t', h.tab)
	for _, code := range "\n\v\f" {
		h.parser.OnExecute(code, h.lineFeed)
	}
	h.parser.OnExecute('\r', h.carriageReturn)
	h.parser.OnExecute(0x0e, func() { h.charsets.setLevel(1) })
	h.parser.OnExecute(0x0f, func() { h.charsets.setLevel(0) })
	h.parser.OnExecute(0x84, h.index)
	h.parser.OnExecute(0x85, h.nextLine)
	h.parser.OnExecute(0x88, h.tabSet)
}

func (h *Handler) registerESC() {
	h.parser.OnESC("7", h.saveCursor)
	h.parser.OnESC("8", h.restoreCursor)
	h.parser.OnESC("D", h.index)
	h.parser.OnESC("E", h.nextLine)
	h.parser.OnESC("H", h.tabSet)
	h.parser.OnESC("M", h.reverseIndex)
	h.parser.OnESC("=", func() { h.Modes.ApplicationKeypad = true })
	h.parser.OnESC(">", func() { h.Modes.ApplicationKeypad = false })
	h.parser.OnESC("c", h.fullReset)
	h.parser.OnESC("#8", h.screenAlignmentPattern)

	for id, level := range map[string]int{"n": 2, "o": 3, "|": 3, "}": 2, "~": 1} {
		level := level
		h.parser.OnESC(id, func() { h.charsets.setLevel(level) })
	}
	for _, id := range []string{"%@", "%G"} {
		h.parser.OnESC(id, func() {
			h.charsets.setLevel(0)
			h.charsets.designate(0, nil)
		})
	}
	// Intermediates that designate a character set, with the slot they designate it to.
	slots := map[byte]int{'(': 0, ')': 1, '*': 2, '+': 3, '-': 1, '.': 2}
	for final, set := range charset.ByFinalByte {
		for intermediate, slot := range slots {
			set, slot := set, slot
			h.parser.OnESC(string([]byte{intermediate, final}), func() { h.charsets.designate(slot, set) })
		}
	}
}

func (h *Handler) registerStrings() {
	h.parser.OnOSC(0, func(data string) bool {
		h.WindowTitle = data
		h.IconName = data
		return true
	})
	h.parser.OnOSC(1, func(data string) bool {
		h.IconName = data
		return true
	})
	h.parser.OnOSC(2, func(data string) bool {
		h.WindowTitle = data
		return true
	})
	h.parser.OnOSC(8, h.setHyperlink)
	h.parser.OnDCS("$q", h.requestStatusString)
}
