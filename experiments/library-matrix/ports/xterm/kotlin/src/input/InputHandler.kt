package input

import buffer.Attributes
import buffer.BufferOptions
import buffer.BufferService
import buffer.Cell
import buffer.ColorBits
import buffer.LinkService
import parser.EscapeSequenceParser

/** The rows a write has touched, for a renderer. */
class DirtyRows {
    var start = 0
        private set
    var end = 0
        private set

    fun clear(y: Int) {
        start = y
        end = y
    }

    fun mark(y: Int) {
        if (y < start) start = y else if (y > end) end = y
    }

    fun markRange(first: Int, last: Int) {
        start = minOf(start, first, last)
        end = maxOf(end, first, last)
    }
}

/**
 * The state that sequences act on. The handlers are extension functions in the files next to this
 * one, grouped by topic.
 */
class InputHandler(options: BufferOptions, cols: Int, rows: Int, val onReply: (String) -> Unit) {
    val links = LinkService()
    val service = BufferService(options, links, cols, rows)
    val charsets = CharsetService()
    val dirtyRows = DirtyRows()
    var attributes = Attributes()
    var modes = Modes()
    var mouseProtocol = MouseProtocol.NONE
    var mouseEncoding = MouseEncoding.DEFAULT

    // These survive a reset.
    var cursorHidden = false
    var convertEol = false
    var cursorBlink = false
    var windowTitle = ""
    var iconName = ""

    val parser: EscapeSequenceParser = EscapeSequenceParser(::print)

    init {
        registerHandlers()
    }

    val buffer get() = service.buffer

    /** Erased cells keep the background colour and nothing else. */
    val eraseAttributes get() = Attributes(bg = attributes.bg and (ColorBits.MODE_MASK or ColorBits.RGB_MASK))

    val eraseCell get() = Cell.empty(eraseAttributes)

    /** RIS. */
    fun fullReset() {
        parser.reset()
        attributes = Attributes()
        service.reset()
        markScrollRegion()
        charsets.reset()
        modes = Modes()
        mouseProtocol = MouseProtocol.NONE
        mouseEncoding = MouseEncoding.DEFAULT
    }

    fun markCursorRow() = dirtyRows.mark(buffer.y)

    fun markScrollRegion() = dirtyRows.markRange(buffer.scrollTop, buffer.scrollBottom)

    fun scroll(isWrapped: Boolean = false) {
        service.scroll(eraseAttributes, isWrapped)
        markScrollRegion()
    }

    /** Moves the cursor into the screen, or into the scroll region in origin mode. */
    fun restrictCursor(maxCol: Int = service.cols - 1) {
        val buffer = buffer
        buffer.x = minOf(maxCol, maxOf(0, buffer.x))
        buffer.y = if (modes.origin) {
            minOf(buffer.scrollBottom, maxOf(buffer.scrollTop, buffer.y))
        } else {
            minOf(service.rows - 1, maxOf(0, buffer.y))
        }
        markCursorRow()
    }

    fun setCursor(x: Int, y: Int) {
        markCursorRow()
        buffer.x = x
        buffer.y = if (modes.origin) offset(buffer.scrollTop, y) else y
        restrictCursor()
        markCursorRow()
    }

    fun moveCursor(x: Int, y: Int) {
        restrictCursor()
        setCursor(offset(buffer.x, x), offset(buffer.y, y))
    }

    /** A position on the screen, which is not negative, moved by a parameter of any size. */
    private fun offset(position: Int, by: Int) = if (by > Int.MAX_VALUE - position) Int.MAX_VALUE else position + by
}
