package input

import buffer.SavedCursor
import parser.Params

// Cursor movement, tab stops, line feeds and what DECSC keeps.

fun InputHandler.lineFeed() {
    markCursorRow()
    if (convertEol) buffer.x = 0
    buffer.y++
    if (buffer.y == buffer.scrollBottom + 1) {
        buffer.y--
        scroll()
    } else if (buffer.y >= service.rows) {
        buffer.y = service.rows - 1
    } else {
        buffer.cursorLine.isWrapped = false
    }
    if (buffer.x >= service.cols) buffer.x--
    markCursorRow()
}

fun InputHandler.carriageReturn() {
    buffer.x = 0
}

fun InputHandler.backspace() {
    if (!modes.reverseWraparound) {
        restrictCursor()
        if (buffer.x > 0) buffer.x--
        return
    }
    restrictCursor(service.cols)
    if (buffer.x > 0) {
        buffer.x--
    } else if (buffer.y > buffer.scrollTop && buffer.y <= buffer.scrollBottom && buffer.cursorLine.isWrapped) {
        buffer.cursorLine.isWrapped = false
        buffer.y--
        buffer.x = service.cols - 1
        // A wide character that did not fit leaves an empty last cell.
        val line = buffer.cursorLine
        if (line.hasWidth(buffer.x) && !line.hasContent(buffer.x)) buffer.x--
    }
    restrictCursor()
}

fun InputHandler.tab() {
    if (buffer.x < service.cols) buffer.x = buffer.nextStop(buffer.x)
}

fun InputHandler.index() {
    restrictCursor()
    buffer.y++
    if (buffer.y == buffer.scrollBottom + 1) {
        buffer.y--
        scroll()
    } else if (buffer.y >= service.rows) {
        buffer.y = service.rows - 1
    }
    restrictCursor()
}

fun InputHandler.nextLine() {
    buffer.x = 0
    index()
}

fun InputHandler.reverseIndex() {
    restrictCursor()
    val buffer = buffer
    if (buffer.y == buffer.scrollTop) {
        buffer.lines.shiftUp(buffer.row, buffer.scrollBottom - buffer.scrollTop)
        buffer.lines[buffer.row] = buffer.blankLine(eraseAttributes)
        markScrollRegion()
    } else {
        buffer.y--
        restrictCursor()
    }
}

fun InputHandler.tabSet() {
    buffer.tabs += buffer.x
}

fun InputHandler.tabClear(params: Params): Boolean {
    when (params[0]) {
        0 -> buffer.tabs -= buffer.x
        3 -> buffer.tabs.clear()
    }
    return true
}

fun InputHandler.cursorForwardTab(params: Params): Boolean {
    if (buffer.x < service.cols) repeat(params.count) { buffer.x = buffer.nextStop(buffer.x) }
    return true
}

fun InputHandler.cursorBackwardTab(params: Params): Boolean {
    if (buffer.x < service.cols) repeat(params.count) { buffer.x = buffer.previousStop(buffer.x) }
    return true
}

fun InputHandler.cursorUp(params: Params): Boolean {
    val toTop = buffer.y - buffer.scrollTop
    moveCursor(0, -if (toTop >= 0) minOf(toTop, params.count) else params.count)
    return true
}

fun InputHandler.cursorDown(params: Params): Boolean {
    val toBottom = buffer.scrollBottom - buffer.y
    moveCursor(0, if (toBottom >= 0) minOf(toBottom, params.count) else params.count)
    return true
}

fun InputHandler.cursorForward(params: Params): Boolean {
    moveCursor(params.count, 0)
    return true
}

fun InputHandler.cursorBackward(params: Params): Boolean {
    moveCursor(-params.count, 0)
    return true
}

fun InputHandler.cursorNextLine(params: Params): Boolean {
    cursorDown(params)
    buffer.x = 0
    return true
}

fun InputHandler.cursorPrecedingLine(params: Params): Boolean {
    cursorUp(params)
    buffer.x = 0
    return true
}

fun InputHandler.cursorCharAbsolute(params: Params): Boolean {
    setCursor(params.count - 1, buffer.y)
    return true
}

fun InputHandler.cursorPosition(params: Params): Boolean {
    setCursor(if (params.length >= 2) maxOf(params[1], 1) - 1 else 0, params.count - 1)
    return true
}

fun InputHandler.linePositionAbsolute(params: Params): Boolean {
    setCursor(buffer.x, params.count - 1)
    return true
}

fun InputHandler.verticalPositionRelative(params: Params): Boolean {
    moveCursor(0, params.count)
    return true
}

fun InputHandler.setScrollRegion(params: Params): Boolean {
    val top = params.count
    var bottom = if (params.length < 2) 0 else params[1]
    if (bottom == 0 || bottom > service.rows) bottom = service.rows
    if (bottom > top) {
        buffer.scrollTop = top - 1
        buffer.scrollBottom = bottom - 1
        setCursor(0, 0)
    }
    return true
}

fun InputHandler.saveCursor() {
    buffer.saved = SavedCursor(buffer.x, buffer.row, attributes.fg, attributes.bg, charsets.charset)
}

/** Extended attributes are not saved. */
fun InputHandler.restoreCursor() {
    val saved = buffer.saved
    buffer.x = saved.x
    buffer.y = maxOf(saved.y - buffer.ybase, 0)
    attributes.fg = saved.fg
    attributes.bg = saved.bg
    charsets.charset = saved.charset
    restrictCursor()
}
