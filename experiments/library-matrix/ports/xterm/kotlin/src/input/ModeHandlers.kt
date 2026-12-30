package input

import buffer.Attributes
import buffer.SavedCursor
import parser.Params

// Setting and resetting modes.

/** SM and RM. */
fun InputHandler.changeMode(params: Params, enabled: Boolean): Boolean {
    for (i in 0 until params.length) {
        when (params[i]) {
            4 -> modes.insert = enabled
            20 -> convertEol = enabled
        }
    }
    return true
}

/** DECSET. */
fun InputHandler.setModePrivate(params: Params): Boolean {
    for (i in 0 until params.length) {
        when (val mode = params[i]) {
            1 -> modes.applicationCursorKeys = true
            2 -> for (level in 0..3) charsets.designate(level, null)
            6 -> {
                modes.origin = true
                setCursor(0, 0)
            }
            7 -> modes.wraparound = true
            9 -> mouseProtocol = MouseProtocol.X10
            12 -> cursorBlink = true
            25 -> cursorHidden = false
            45 -> modes.reverseWraparound = true
            66 -> modes.applicationKeypad = true
            1000 -> mouseProtocol = MouseProtocol.VT200
            1002 -> mouseProtocol = MouseProtocol.DRAG
            1003 -> mouseProtocol = MouseProtocol.ANY
            1004 -> modes.sendFocus = true
            1006 -> mouseEncoding = MouseEncoding.SGR
            1016 -> mouseEncoding = MouseEncoding.SGR_PIXELS
            1048 -> saveCursor()
            47, 1047, 1049 -> {
                if (mode == 1049) saveCursor()
                if (service.buffers.activateAlternate(eraseAttributes)) markScrollRegion()
            }
            2004 -> modes.bracketedPaste = true
            2026 -> modes.synchronizedOutput = true
        }
    }
    return true
}

/** DECRST. */
fun InputHandler.resetModePrivate(params: Params): Boolean {
    for (i in 0 until params.length) {
        when (val mode = params[i]) {
            1 -> modes.applicationCursorKeys = false
            6 -> {
                modes.origin = false
                setCursor(0, 0)
            }
            7 -> modes.wraparound = false
            12 -> cursorBlink = false
            25 -> cursorHidden = true
            45 -> modes.reverseWraparound = false
            66 -> modes.applicationKeypad = false
            9, 1000, 1002, 1003 -> mouseProtocol = MouseProtocol.NONE
            1004 -> modes.sendFocus = false
            1006, 1016 -> mouseEncoding = MouseEncoding.DEFAULT
            1048 -> restoreCursor()
            47, 1047, 1049 -> {
                if (service.buffers.activateNormal()) markScrollRegion()
                if (mode == 1049) restoreCursor()
            }
            2004 -> modes.bracketedPaste = false
            2026 -> modes.synchronizedOutput = false
        }
    }
    return true
}

/** DECSCUSR. */
fun InputHandler.setCursorStyle(params: Params): Boolean {
    val style = params[0]
    when (style) {
        0 -> modes.cursorShape = null
        1, 2 -> modes.cursorShape = CursorShape.BLOCK
        3, 4 -> modes.cursorShape = CursorShape.UNDERLINE
        5, 6 -> modes.cursorShape = CursorShape.BAR
    }
    modes.cursorShapeBlink = style % 2 == 1
    return true
}

/** DECSTR. */
fun InputHandler.softReset(): Boolean {
    cursorHidden = false
    buffer.scrollTop = 0
    buffer.scrollBottom = service.rows - 1
    attributes = Attributes()
    modes = Modes()
    charsets.reset()
    buffer.saved = SavedCursor(y = buffer.ybase)
    return true
}
