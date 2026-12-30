package input

import buffer.Attributes
import buffer.BgFlags
import buffer.BufferLine
import buffer.Cell
import parser.Params

// Erasing, inserting, deleting and scrolling of cells and lines.

private fun InputHandler.eraseInLine(
    y: Int,
    start: Int,
    end: Int,
    clearWrap: Boolean,
    respectProtect: Boolean,
) {
    val line = buffer.lines[buffer.ybase + y] ?: return
    line.replaceCells(start, end, eraseCell, respectProtect)
    if (clearWrap) line.isWrapped = false
}

private fun InputHandler.resetLine(y: Int, respectProtect: Boolean) {
    val line = buffer.lines[buffer.ybase + y] ?: return
    line.fill(eraseCell, respectProtect)
    buffer.markers.clearLine(buffer.ybase + y)
    line.isWrapped = false
}

fun InputHandler.eraseInDisplay(params: Params, respectProtect: Boolean): Boolean {
    val cols = service.cols
    val rows = service.rows
    restrictCursor(cols)
    val x = buffer.x
    val y = buffer.y
    when (params[0]) {
        0 -> {
            dirtyRows.mark(y)
            eraseInLine(y, x, cols, clearWrap = x == 0, respectProtect)
            for (row in y + 1 until rows) resetLine(row, respectProtect)
            dirtyRows.mark(rows)
        }
        1 -> {
            dirtyRows.mark(y)
            eraseInLine(y, 0, x + 1, clearWrap = true, respectProtect)
            // The original leaves out the scrollback here and changes line y + 1 of it.
            if (x + 1 >= cols) buffer.lines[y + 1]!!.isWrapped = false
            for (row in y - 1 downTo 0) resetLine(row, respectProtect)
            dirtyRows.mark(0)
        }
        2 -> {
            dirtyRows.mark(rows - 1)
            for (row in rows - 1 downTo 0) resetLine(row, respectProtect)
            dirtyRows.mark(0)
        }
        3 -> {
            val scrollback = buffer.lines.length - rows
            if (scrollback > 0) {
                buffer.lines.trimStart(scrollback)
                buffer.ybase = maxOf(buffer.ybase - scrollback, 0)
                buffer.ydisp = maxOf(buffer.ydisp - scrollback, 0)
            }
        }
    }
    return true
}

fun InputHandler.eraseInLine(params: Params, respectProtect: Boolean): Boolean {
    val cols = service.cols
    restrictCursor(cols)
    val x = buffer.x
    val y = buffer.y
    when (params[0]) {
        0 -> eraseInLine(y, x, cols, clearWrap = x == 0, respectProtect)
        1 -> eraseInLine(y, 0, x + 1, clearWrap = false, respectProtect)
        2 -> eraseInLine(y, 0, cols, clearWrap = true, respectProtect)
    }
    markCursorRow()
    return true
}

/** Changes the cursor's line, starting at the cursor. */
private inline fun InputHandler.editLine(edit: BufferLine.(x: Int) -> Unit): Boolean {
    restrictCursor()
    val line = buffer.lines[buffer.row] ?: return true
    line.edit(buffer.x)
    markCursorRow()
    return true
}

fun InputHandler.insertChars(params: Params) = editLine { x -> insertCells(x, params.count, eraseCell) }

fun InputHandler.deleteChars(params: Params) = editLine { x -> deleteCells(x, params.count, eraseCell) }

fun InputHandler.eraseChars(params: Params) =
    editLine { x -> replaceCells(x, x + minOf(params.count, length), eraseCell) }

private val InputHandler.isOutsideScrollRegion get() = buffer.y !in buffer.scrollTop..buffer.scrollBottom

/** Repeatedly takes one line out and puts a blank one in elsewhere. */
private fun InputHandler.rotateLines(count: Int, from: Int, to: Int, attributes: Attributes) {
    val buffer = buffer
    repeat(count) {
        buffer.lines.removeAt(buffer.ybase + from)
        buffer.lines.insert(buffer.ybase + to, buffer.blankLine(attributes))
    }
}

fun InputHandler.insertLines(params: Params): Boolean {
    restrictCursor()
    if (isOutsideScrollRegion) return true
    rotateLines(params.count, from = buffer.scrollBottom, to = buffer.y, eraseAttributes)
    dirtyRows.markRange(buffer.y, buffer.scrollBottom)
    buffer.x = 0
    return true
}

fun InputHandler.deleteLines(params: Params): Boolean {
    restrictCursor()
    if (isOutsideScrollRegion) return true
    rotateLines(params.count, from = buffer.y, to = buffer.scrollBottom, eraseAttributes)
    dirtyRows.markRange(buffer.y, buffer.scrollBottom)
    buffer.x = 0
    return true
}

fun InputHandler.scrollUp(params: Params): Boolean {
    rotateLines(params.count, from = buffer.scrollTop, to = buffer.scrollBottom, eraseAttributes)
    markScrollRegion()
    return true
}

fun InputHandler.scrollDown(params: Params): Boolean {
    rotateLines(params.count, from = buffer.scrollBottom, to = buffer.scrollTop, Attributes())
    markScrollRegion()
    return true
}

/** Changes every line of the scroll region if the cursor is inside of it. */
private inline fun InputHandler.editRegion(edit: BufferLine.() -> Unit): Boolean {
    if (isOutsideScrollRegion) return true
    for (y in buffer.scrollTop..buffer.scrollBottom) {
        val line = buffer.lines[buffer.ybase + y]!!
        line.edit()
        line.isWrapped = false
    }
    markScrollRegion()
    return true
}

fun InputHandler.scrollLeft(params: Params) = editRegion { deleteCells(0, params.count, eraseCell) }

fun InputHandler.scrollRight(params: Params) = editRegion { insertCells(0, params.count, eraseCell) }

fun InputHandler.insertColumns(params: Params) = editRegion { insertCells(buffer.x, params.count, eraseCell) }

fun InputHandler.deleteColumns(params: Params) = editRegion { deleteCells(buffer.x, params.count, eraseCell) }

/** DECSCA. */
fun InputHandler.selectProtected(params: Params): Boolean {
    when (params[0]) {
        1 -> attributes.bg = attributes.bg or BgFlags.PROTECTED
        0, 2 -> attributes.bg = attributes.bg and BgFlags.PROTECTED.inv()
    }
    return true
}

/** DECALN: fills the screen with E. */
fun InputHandler.screenAlignmentPattern() {
    val cell = Cell.of('E'.code, Attributes(attributes.fg, attributes.bg))
    setCursor(0, 0)
    for (offset in 0 until service.rows) {
        val line = buffer.lines[buffer.row + offset] ?: continue
        line.fill(cell)
        line.isWrapped = false
    }
    dirtyRows.markRange(0, service.rows - 1)
    setCursor(0, 0)
}
