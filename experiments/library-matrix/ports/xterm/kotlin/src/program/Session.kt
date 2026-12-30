package program

import Terminal
import buffer.Attributes
import buffer.Buffer
import buffer.BufferOptions
import buffer.Cell

/** The terminal under test and the running record of what it did. */
class Session(options: BufferOptions, cols: Int, rows: Int, val detail: Boolean) {
    val terminal = Terminal(options, cols, rows, ::onReply)
    var writes = 0
        private set
    var bytes = 0
        private set
    var resizes = 0
        private set
    var replyCount = 0
        private set
    val replies = mutableListOf<String>()
    private val cell = Cell.empty(Attributes())
    var hash = 17
        private set

    private fun onReply(reply: String) {
        replyCount++
        add(reply)
        if (detail) replies += reply
    }

    private fun add(value: Int) {
        hash = hash * 31 + value
    }

    private fun add(value: Boolean) = add(if (value) 1 else 0)

    private fun add(text: String) {
        for (char in text) add(char.code)
    }

    fun write(text: String) {
        terminal.write(text)
        recordWrite(text.length)
    }

    fun write(data: ByteArray, start: Int, end: Int) {
        terminal.write(data, start, end)
        recordWrite(end - start)
    }

    private fun recordWrite(length: Int) {
        writes++
        bytes += length
        val buffer = terminal.input.buffer
        add(buffer.x)
        add(buffer.y)
        add(buffer.ybase)
        add(buffer.ydisp)
        add(buffer.lines.length)
        add(terminal.input.dirtyRows.start)
        add(terminal.input.dirtyRows.end)
    }

    fun resize(cols: Int, rows: Int) {
        terminal.resize(cols, rows)
        resizes++
        val buffer = terminal.input.buffer
        add(buffer.x)
        add(buffer.y)
        addLines(buffer, buffer.ybase until buffer.ybase + terminal.input.service.rows)
    }

    private fun addLines(buffer: Buffer, range: IntRange) {
        for (y in range) {
            // Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
            if (y >= buffer.lines.length) {
                add(-1)
                continue
            }
            val line = buffer.lines[y]!!
            add(line.isWrapped)
            add(line.length)
            for (x in 0 until line.length) {
                line.loadCell(x, cell)
                add(cell.content)
                add(cell.fg)
                add(cell.bg)
                if (cell.isCombined) add(cell.combined)
                if (cell.hasExtended) {
                    add(cell.extended.packed)
                    add(cell.extended.urlId)
                }
            }
        }
    }

    private fun addBuffer(buffer: Buffer) {
        add(buffer.x)
        add(buffer.y)
        add(buffer.ybase)
        add(buffer.ydisp)
        add(buffer.scrollTop)
        add(buffer.scrollBottom)
        add(buffer.saved.x)
        add(buffer.saved.y)
        for (x in 0 until terminal.input.service.cols) add(x in buffer.tabs)
        add(buffer.markers.size)
        add(buffer.lines.length)
        addLines(buffer, 0 until buffer.lines.length)
    }

    /** Adds everything that is left to compare. */
    fun finish() {
        val input = terminal.input
        addBuffer(input.service.buffers.normal)
        addBuffer(input.service.buffers.alternate)
        add(input.attributes.fg)
        add(input.attributes.bg)
        for (link in input.links.links) {
            add(link.id)
            add(link.uri)
            for (marker in link.lines) add(marker.line)
        }
    }
}
