package buffer

/** The size of the terminal, its screens, and scrolling. */
class BufferService(private val options: BufferOptions, private val links: LinkService, cols: Int, rows: Int) {
    var cols = cols
        private set
    var rows = rows
        private set
    var buffers = BufferSet(options, links, cols, rows)
        private set

    /** Copied for every scrolled line while the erase colour stays the same. */
    private var cachedBlankLine: BufferLine? = null

    val buffer get() = buffers.active

    fun resize(newCols: Int, newRows: Int) {
        cols = newCols
        rows = newRows
        buffers.resize(newCols, newRows)
    }

    fun reset() {
        buffers = BufferSet(options, links, cols, rows)
    }

    /**
     * Scrolls the scroll region up by one line. The top line goes to the scrollback if the region
     * starts at the top of the screen.
     */
    fun scroll(erase: Attributes, isWrapped: Boolean) {
        val buffer = buffer
        val lines = buffer.lines
        val blank = cachedBlankLine?.takeIf { it.length == cols && it.fg(0) == erase.fg && it.bg(0) == erase.bg }
            ?: buffer.blankLine(erase, isWrapped).also { cachedBlankLine = it }
        blank.isWrapped = isWrapped

        val top = buffer.ybase + buffer.scrollTop
        val bottom = buffer.ybase + buffer.scrollBottom
        if (buffer.scrollTop == 0) {
            val willTrim = lines.isFull
            when {
                bottom != lines.length - 1 -> lines.insert(bottom + 1, blank.clone())
                willTrim -> lines.recycle().copyFrom(blank)
                else -> lines.push(blank.clone())
            }
            if (!willTrim) buffer.ybase++
        } else {
            lines.shiftDown(top + 1, bottom - top)
            lines[bottom] = blank.clone()
        }
        buffer.ydisp = buffer.ybase
    }
}
