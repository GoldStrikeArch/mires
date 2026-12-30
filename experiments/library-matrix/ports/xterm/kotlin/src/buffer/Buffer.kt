package buffer

import input.Charset

private const val TAB_STOP_WIDTH = 8

class BufferOptions(val scrollback: Int, val reflowCursorLine: Boolean)

/** What DECSC saves. */
class SavedCursor(var x: Int = 0, var y: Int = 0, val fg: Int = 0, val bg: Int = 0, val charset: Charset? = null)

/** One screen with its scrollback. */
class Buffer(
    private val hasScrollback: Boolean,
    private val options: BufferOptions,
    private val links: LinkService,
    private var cols: Int,
    private var rows: Int,
) {
    var markers = Markers(links)
        private set
    var lines = CircularList<BufferLine>(maxLines(rows), markers)
        private set

    /** First row of the viewport and first row of the screen, as indexes into [lines]. */
    var ydisp = 0
    var ybase = 0

    /** Cursor, relative to the screen. [x] is one past the last column before a wrap. */
    var x = 0
    var y = 0
    var scrollTop = 0
    var scrollBottom = rows - 1
    val tabs = HashSet<Int>()
    var saved = SavedCursor()

    init {
        addTabStops(0)
    }

    /** Index in [lines] of the cursor's row. */
    val row get() = ybase + y

    val cursorLine get() = lines[row]!!

    fun blankLine(attributes: Attributes, isWrapped: Boolean = false) =
        BufferLine(cols, Cell.empty(attributes), isWrapped)

    private fun maxLines(rows: Int) = if (hasScrollback) rows + options.scrollback else rows

    fun fillViewportRows(attributes: Attributes = Attributes()) {
        if (lines.length == 0) repeat(rows) { lines.push(blankLine(attributes)) }
    }

    fun clear() {
        ydisp = 0
        ybase = 0
        x = 0
        y = 0
        markers = Markers(links)
        lines = CircularList(maxLines(rows), markers)
        scrollTop = 0
        scrollBottom = rows - 1
        tabs.clear()
        addTabStops(0)
    }

    fun resize(newCols: Int, newRows: Int) {
        val empty = Cell.empty(Attributes())
        val newMaxLength = maxLines(newRows)
        if (newMaxLength > lines.maxLength) lines.maxLength = newMaxLength

        if (lines.length > 0) {
            if (cols < newCols) resizeLines(newCols, empty)
            val addToY = resizeRows(newCols, newRows, empty)
            if (newMaxLength < lines.maxLength) {
                val excess = lines.length - newMaxLength
                if (excess > 0) {
                    lines.trimStart(excess)
                    ybase = maxOf(ybase - excess, 0)
                    ydisp = maxOf(ydisp - excess, 0)
                    saved.y = maxOf(saved.y - excess, 0)
                }
                lines.maxLength = newMaxLength
            }
            x = minOf(x, newCols - 1)
            y = minOf(y, newRows - 1) + addToY
            saved.x = minOf(saved.x, newCols - 1)
            scrollTop = 0
        }
        scrollBottom = newRows - 1

        if (hasScrollback) {
            if (newCols > cols) {
                reflowLarger(newCols, newRows, empty)
            } else if (newCols < cols) {
                reflowSmaller(newCols, newRows, empty)
                resizeLines(newCols, empty)
            }
        }
        cols = newCols
        rows = newRows
    }

    private fun resizeLines(cols: Int, empty: Cell) {
        for (i in 0 until lines.length) lines[i]!!.resize(cols, empty)
    }

    /** Adds or removes rows and returns how far the cursor moves down for it. */
    private fun resizeRows(newCols: Int, newRows: Int, empty: Cell): Int {
        var addToY = 0
        repeat(newRows - rows) {
            if (lines.length < newRows + ybase) {
                if (ybase > 0 && lines.length <= ybase + y + addToY + 1) {
                    // There is scrollback and nothing below the cursor: scroll up.
                    ybase--
                    addToY++
                    if (ydisp > 0) ydisp--
                } else {
                    lines.push(BufferLine(newCols, empty))
                }
            }
        }
        repeat(rows - newRows) {
            if (lines.length > newRows + ybase) {
                if (lines.length > ybase + y + 1) {
                    // A line below the cursor.
                    lines.pop()
                } else {
                    ybase++
                    ydisp++
                }
            }
        }
        return addToY
    }

    private fun reflowLarger(newCols: Int, newRows: Int, empty: Cell) {
        val toRemove = unwrapLines(lines, cols, newCols, row, empty, options.reflowCursorLine)
        if (toRemove.isEmpty()) return
        val removed = removeLines(lines, toRemove)
        repeat(removed) {
            if (ybase == 0) {
                if (y > 0) y--
                if (lines.length < newRows) lines.push(BufferLine(newCols, empty))
            } else {
                if (ydisp == ybase) ydisp--
                ybase--
            }
        }
        saved.y = maxOf(saved.y - removed, 0)
    }

    private fun reflowSmaller(newCols: Int, newRows: Int, empty: Cell) {
        val insertions = mutableListOf<Insertion>()
        var inserted = 0
        // Backwards, because lines at the start may be trimmed.
        var end = lines.length
        while (end > 0) {
            var start = end - 1
            val last = lines[start]
            if (last == null || !last.isWrapped && last.trimmedLength <= newCols) {
                end = start
                continue
            }
            while (start > 0 && lines[start]!!.isWrapped) start--
            if (options.reflowCursorLine || row !in start until end) {
                val group = MutableList(end - start) { lines[start + it]!! }
                val linesToAdd = wrapGroup(group, cols, newCols, empty)
                val filled = if (ybase == 0 && y != lines.length - 1) y else lines.length
                val trimmed = maxOf(0, filled - lines.maxLength + linesToAdd)
                if (linesToAdd > 0) {
                    insertions += Insertion(end + inserted, group.subList(end - start, group.size))
                    inserted += linesToAdd
                }
                repeat(linesToAdd - trimmed) { moveViewportDown(newRows, inserted) }
                saved.y = minOf(saved.y + linesToAdd, ybase + newRows - 1)
            }
            end = start
        }
        if (insertions.isNotEmpty()) insertLines(lines, insertions, inserted)
    }

    /** Makes room on the screen for one of the [inserted] lines. */
    private fun moveViewportDown(newRows: Int, inserted: Int) {
        if (ybase == 0) {
            if (y < newRows - 1) {
                y++
                lines.pop()
            } else {
                ybase++
                ydisp++
            }
        } else if (ybase < minOf(lines.maxLength, lines.length + inserted) - newRows) {
            if (ybase == ydisp) ydisp++
            ybase++
        }
    }

    private fun addTabStops(from: Int) {
        for (stop in from until cols step TAB_STOP_WIDTH) tabs += stop
    }

    /** Continues the tab stops after a resize from the last one before [col]. */
    fun extendTabStops(col: Int) = addTabStops(if (col in tabs) col else previousStop(col))

    fun previousStop(from: Int): Int {
        var col = from - 1
        while (col !in tabs && col > 0) col--
        return clampCol(col)
    }

    fun nextStop(from: Int): Int {
        var col = from + 1
        while (col !in tabs && col < cols) col++
        return clampCol(col)
    }

    private fun clampCol(col: Int) = if (col >= cols) cols - 1 else maxOf(col, 0)
}

/** The normal screen with scrollback and the alternate screen without. */
class BufferSet(options: BufferOptions, links: LinkService, cols: Int, rows: Int) {
    val normal = Buffer(true, options, links, cols, rows).apply { fillViewportRows() }
    val alternate = Buffer(false, options, links, cols, rows)

    var active = normal
        private set

    val isAlternate get() = active === alternate

    /** Returns whether the screen changed. */
    fun activateNormal(): Boolean {
        if (!isAlternate) return false
        normal.x = alternate.x
        normal.y = alternate.y
        alternate.markers.clear()
        alternate.clear()
        active = normal
        return true
    }

    fun activateAlternate(fill: Attributes): Boolean {
        if (isAlternate) return false
        alternate.fillViewportRows(fill)
        alternate.x = normal.x
        alternate.y = normal.y
        active = alternate
        return true
    }

    fun resize(cols: Int, rows: Int) {
        normal.resize(cols, rows)
        alternate.resize(cols, rows)
        normal.extendTabStops(cols)
        alternate.extendTabStops(cols)
    }
}
