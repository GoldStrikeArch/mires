package input

import parser.EscapeSequenceParser

/** Intermediates that designate a character set, with the slot they designate it to. */
private val CHARSET_SLOTS = mapOf('(' to 0, ')' to 1, '*' to 2, '+' to 3, '-' to 1, '.' to 2)

/** Which sequence runs which handler. */
fun InputHandler.registerHandlers() {
    registerCsi(parser)
    registerExecute(parser)
    registerEsc(parser)
    parser.onOsc(0) { setTitle(it) && setIconName(it) }
    parser.onOsc(1, ::setIconName)
    parser.onOsc(2, ::setTitle)
    parser.onOsc(8, ::setHyperlink)
    parser.onDcs("\$q") { data, _ -> requestStatusString(data) }
}

private fun InputHandler.registerCsi(parser: EscapeSequenceParser) {
    parser.onCsi("@", ::insertChars)
    parser.onCsi(" @", ::scrollLeft)
    parser.onCsi("A", ::cursorUp)
    parser.onCsi(" A", ::scrollRight)
    parser.onCsi("B", ::cursorDown)
    parser.onCsi("C", ::cursorForward)
    parser.onCsi("D", ::cursorBackward)
    parser.onCsi("E", ::cursorNextLine)
    parser.onCsi("F", ::cursorPrecedingLine)
    parser.onCsi("G", ::cursorCharAbsolute)
    parser.onCsi("H", ::cursorPosition)
    parser.onCsi("I", ::cursorForwardTab)
    parser.onCsi("J") { eraseInDisplay(it, respectProtect = false) }
    parser.onCsi("?J") { eraseInDisplay(it, respectProtect = true) }
    parser.onCsi("K") { eraseInLine(it, respectProtect = false) }
    parser.onCsi("?K") { eraseInLine(it, respectProtect = true) }
    parser.onCsi("L", ::insertLines)
    parser.onCsi("M", ::deleteLines)
    parser.onCsi("P", ::deleteChars)
    parser.onCsi("S", ::scrollUp)
    parser.onCsi("T", ::scrollDown)
    parser.onCsi("X", ::eraseChars)
    parser.onCsi("Z", ::cursorBackwardTab)
    parser.onCsi("`", ::cursorCharAbsolute)
    parser.onCsi("a", ::cursorForward)
    parser.onCsi("b", ::repeatPrecedingCharacter)
    parser.onCsi("c", ::deviceAttributesPrimary)
    parser.onCsi(">c", ::deviceAttributesSecondary)
    parser.onCsi("d", ::linePositionAbsolute)
    parser.onCsi("e", ::verticalPositionRelative)
    parser.onCsi("f", ::cursorPosition)
    parser.onCsi("g", ::tabClear)
    parser.onCsi("h") { changeMode(it, enabled = true) }
    parser.onCsi("?h", ::setModePrivate)
    parser.onCsi("l") { changeMode(it, enabled = false) }
    parser.onCsi("?l", ::resetModePrivate)
    parser.onCsi("m", ::charAttributes)
    parser.onCsi("n", ::deviceStatus)
    parser.onCsi("?n", ::deviceStatusPrivate)
    parser.onCsi("!p") { softReset() }
    parser.onCsi(" q", ::setCursorStyle)
    parser.onCsi("r", ::setScrollRegion)
    parser.onCsi("s") {
        saveCursor()
        true
    }
    parser.onCsi("u") {
        restoreCursor()
        true
    }
    parser.onCsi("'}", ::insertColumns)
    parser.onCsi("'~", ::deleteColumns)
    parser.onCsi("\"q", ::selectProtected)
    parser.onCsi("\$p", ::requestMode)
    parser.onCsi("?\$p", ::requestModePrivate)
}

private fun InputHandler.registerExecute(parser: EscapeSequenceParser) {
    parser.onExecute(0x08, ::backspace)
    parser.onExecute(0x09, ::tab)
    for (code in 0x0a..0x0c) parser.onExecute(code, ::lineFeed)
    parser.onExecute(0x0d, ::carriageReturn)
    parser.onExecute(0x0e) { charsets.setLevel(1) }
    parser.onExecute(0x0f) { charsets.setLevel(0) }
    parser.onExecute(0x84, ::index)
    parser.onExecute(0x85, ::nextLine)
    parser.onExecute(0x88, ::tabSet)
}

private fun InputHandler.registerEsc(parser: EscapeSequenceParser) {
    parser.onEsc("7", ::saveCursor)
    parser.onEsc("8", ::restoreCursor)
    parser.onEsc("D", ::index)
    parser.onEsc("E", ::nextLine)
    parser.onEsc("H", ::tabSet)
    parser.onEsc("M", ::reverseIndex)
    parser.onEsc("=") { modes.applicationKeypad = true }
    parser.onEsc(">") { modes.applicationKeypad = false }
    parser.onEsc("c", ::fullReset)
    for ((id, level) in listOf("n" to 2, "o" to 3, "|" to 3, "}" to 2, "~" to 1)) {
        parser.onEsc(id) { charsets.setLevel(level) }
    }
    for (id in listOf("%@", "%G")) {
        parser.onEsc(id) {
            charsets.setLevel(0)
            charsets.designate(0, null)
        }
    }
    for ((finalByte, charset) in CHARSETS) {
        for ((intermediate, slot) in CHARSET_SLOTS) {
            parser.onEsc("$intermediate$finalByte") { charsets.designate(slot, charset) }
        }
    }
    parser.onEsc("#8", ::screenAlignmentPattern)
}
