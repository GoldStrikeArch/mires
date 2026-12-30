package input

import buffer.Cell
import parser.Params

/** Prints a run of characters into the grid. */
fun InputHandler.print(data: IntArray, start: Int, end: Int) {
    val buffer = buffer
    val attributes = attributes
    val charset = charsets.charset
    val cols = service.cols
    var line = buffer.cursorLine
    markCursorRow()

    // Printing over the second half of a wide character clears the first.
    if (buffer.x > 0 && end > start && line.width(buffer.x - 1) == 2) {
        line.setCodepoint(buffer.x - 1, 0, 1, attributes)
    }

    var preceding = parser.preceding
    for (i in start until end) {
        var code = data[i]
        if (code < 127 && charset != null) code = charset.translate(code)

        val properties = CharProperties.of(code, preceding)
        val width = properties.width
        val shouldJoin = properties.shouldJoin
        val oldWidth = if (shouldJoin) preceding.width else 0
        preceding = properties

        val linkId = attributes.extended.urlId
        if (linkId != 0) links.addLine(buffer.markers, linkId, buffer.row)

        if (buffer.x + width - oldWidth > cols) {
            if (modes.wraparound) {
                // The last cells move along when the character that is being extended no longer fits.
                val oldLine = line
                val oldCol = buffer.x - oldWidth
                wrapCursor(oldWidth)
                line = buffer.cursorLine
                if (oldWidth > 0) line.copyCellsFrom(oldLine, oldCol, 0, oldWidth)
                for (col in oldCol until cols) oldLine.setCodepoint(col, 0, 1, attributes)
            } else {
                buffer.x = cols - 1
                if (width == 2) continue
            }
        }

        if (shouldJoin && buffer.x > 0) {
            val offset = if (line.width(buffer.x - 1) > 0) 1 else 2
            line.addCodepoint(buffer.x - offset, code, width)
            repeat(width - oldWidth) { line.setCodepoint(buffer.x++, 0, 0, attributes) }
            continue
        }

        if (modes.insert) {
            line.insertCells(buffer.x, width - oldWidth, Cell.empty(attributes))
            if (line.width(cols - 1) == 2) line.setCodepoint(cols - 1, 0, 1, attributes)
        }

        line.setCodepoint(buffer.x++, code, width, attributes)
        repeat(width - 1) { line.setCodepoint(buffer.x++, 0, 0, attributes) }
    }
    parser.preceding = preceding

    // What is left of a wide character whose first half was overwritten.
    if (buffer.x < cols && end > start && line.width(buffer.x) == 0 && !line.hasContent(buffer.x)) {
        line.setCodepoint(buffer.x, 0, 1, attributes)
    }
    markCursorRow()
}

/** Continues in column [col] of the next row. */
private fun InputHandler.wrapCursor(col: Int) {
    val buffer = buffer
    buffer.x = col
    buffer.y++
    if (buffer.y == buffer.scrollBottom + 1) {
        buffer.y--
        scroll(isWrapped = true)
    } else {
        buffer.y = minOf(buffer.y, service.rows - 1)
        buffer.cursorLine.isWrapped = true
    }
}

/** REP. */
fun InputHandler.repeatPrecedingCharacter(params: Params): Boolean {
    val preceding = parser.preceding
    if (preceding == CharProperties.NONE) return true
    val codepoints = buffer.cursorLine.text(buffer.x - preceding.width).codepoints()
    val data = IntArray(codepoints.size * params.count) { codepoints[it % codepoints.size] }
    print(data, 0, data.size)
    return true
}

private fun String.codepoints(): List<Int> {
    val text = this
    return buildList {
        var i = 0
        while (i < text.length) {
            val char = text[i++]
            if (char.isHighSurrogate() && i < text.length && text[i].isLowSurrogate()) {
                add((char.code - 0xd800) * 0x400 + text[i++].code - 0xdc00 + 0x10000)
            } else {
                add(char.code)
            }
        }
    }
}
