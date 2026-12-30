package buffer

/** 32-bit words per cell: content, foreground, background. */
private const val CELL_SIZE = 3
private const val FG = 1
private const val BG = 2

fun codepointToString(codepoint: Int): String =
    if (codepoint <= 0xffff) {
        codepoint.toChar().toString()
    } else {
        val offset = codepoint - 0x10000
        "${(0xd800 + (offset shr 10)).toChar()}${(0xdc00 + (offset and 0x3ff)).toChar()}"
    }

/**
 * One row of cells. Combined text and extended attributes live beside the packed words and are only
 * meaningful where a cell's flags say so.
 */
class BufferLine private constructor(
    private var data: IntArray,
    length: Int,
    private var combined: MutableMap<Int, String>,
    private var extended: MutableMap<Int, ExtendedAttrs>,
    var isWrapped: Boolean,
) {
    constructor(cols: Int, fill: Cell, isWrapped: Boolean = false) :
        this(IntArray(cols * CELL_SIZE), cols, HashMap(), HashMap(), isWrapped) {
        for (i in 0 until cols) setCell(i, fill)
    }

    var length = length
        private set

    fun clone() = BufferLine(data.copyOf(length * CELL_SIZE), length, HashMap(combined), HashMap(extended), isWrapped)

    /**
     * Whether a cell is on the line. Reads outside are 0 and writes outside are dropped: a wide
     * character cut off at the end of a line reports a trimmed length one past the line, and the
     * cursor may stand past the last column.
     */
    private fun has(index: Int) = index in 0 until length

    private fun content(index: Int) = if (has(index)) data[index * CELL_SIZE] else 0

    private fun write(index: Int, content: Int, fg: Int, bg: Int) {
        if (!has(index)) return
        val start = index * CELL_SIZE
        data[start] = content
        data[start + FG] = fg
        data[start + BG] = bg
    }

    fun fg(index: Int) = if (has(index)) data[index * CELL_SIZE + FG] else 0
    fun bg(index: Int) = if (has(index)) data[index * CELL_SIZE + BG] else 0
    fun width(index: Int) = content(index) shr Content.WIDTH_SHIFT
    fun hasWidth(index: Int) = content(index) and Content.WIDTH_MASK != 0
    fun hasContent(index: Int) = content(index) and Content.HAS_CONTENT != 0
    private fun isProtected(index: Int) = bg(index) and BgFlags.PROTECTED != 0

    /** The text of a cell, empty for an empty cell. */
    fun text(index: Int): String {
        val content = content(index)
        if (content and Content.IS_COMBINED != 0) return combined.getValue(index)
        val codepoint = content and Content.CODEPOINT_MASK
        return if (codepoint == 0) "" else codepointToString(codepoint)
    }

    fun loadCell(index: Int, cell: Cell): Cell {
        cell.content = content(index)
        cell.fg = fg(index)
        cell.bg = bg(index)
        if (cell.isCombined) cell.combined = combined.getValue(index)
        if (cell.hasExtended) cell.extended = extended.getValue(index)
        return cell
    }

    fun setCell(index: Int, cell: Cell) {
        if (cell.isCombined) combined[index] = cell.combined
        if (cell.hasExtended) extended[index] = cell.extended
        write(index, cell.content, cell.fg, cell.bg)
    }

    fun setCodepoint(index: Int, codepoint: Int, width: Int, attributes: Attributes) {
        if (attributes.hasExtended) extended[index] = attributes.extended
        write(index, codepoint or (width shl Content.WIDTH_SHIFT), attributes.fg, attributes.bg)
    }

    /** Stacks a combining character onto a cell. A width of 0 keeps the cell's width. */
    fun addCodepoint(index: Int, codepoint: Int, width: Int) {
        var content = content(index)
        if (content and Content.IS_COMBINED != 0) {
            combined[index] = combined.getValue(index) + codepointToString(codepoint)
        } else if (content and Content.CODEPOINT_MASK != 0) {
            combined[index] = codepointToString(content and Content.CODEPOINT_MASK) + codepointToString(codepoint)
            content = content and Content.CODEPOINT_MASK.inv() or Content.IS_COMBINED
        } else {
            content = codepoint or (1 shl Content.WIDTH_SHIFT)
        }
        if (width != 0) content = content and Content.WIDTH_MASK.inv() or (width shl Content.WIDTH_SHIFT)
        write(index, content, fg(index), bg(index))
    }

    /** Replaces one half of a wide character by an empty cell. */
    private fun clearHalf(index: Int, fill: Cell) = setCodepoint(index, 0, 1, fill)

    fun insertCells(at: Int, count: Int, fill: Cell) {
        val position = at % length
        if (position > 0 && width(position - 1) == 2) clearHalf(position - 1, fill)
        if (count < length - position) {
            val cell = Cell.empty(fill)
            for (i in length - position - count - 1 downTo 0) {
                setCell(position + count + i, loadCell(position + i, cell))
            }
            for (i in 0 until count) setCell(position + i, fill)
        } else {
            for (i in position until length) setCell(i, fill)
        }
        if (width(length - 1) == 2) clearHalf(length - 1, fill)
    }

    fun deleteCells(at: Int, count: Int, fill: Cell) {
        val position = at % length
        if (count < length - position) {
            val cell = Cell.empty(fill)
            for (i in 0 until length - position - count) {
                setCell(position + i, loadCell(position + count + i, cell))
            }
            for (i in length - count until length) setCell(i, fill)
        } else {
            for (i in position until length) setCell(i, fill)
        }
        if (position > 0 && width(position - 1) == 2) clearHalf(position - 1, fill)
        if (width(position) == 0 && !hasContent(position)) clearHalf(position, fill)
    }

    fun replaceCells(start: Int, end: Int, fill: Cell, respectProtect: Boolean = false) {
        fun isOpen(index: Int) = !respectProtect || !isProtected(index)
        if (start > 0 && width(start - 1) == 2 && isOpen(start - 1)) clearHalf(start - 1, fill)
        if (end < length && width(end - 1) == 2 && isOpen(end)) clearHalf(end, fill)
        for (i in start until minOf(end, length)) {
            if (isOpen(i)) setCell(i, fill)
        }
    }

    /** Shrinking keeps the array, so growing back is free of copies. */
    fun resize(cols: Int, fill: Cell) {
        val oldLength = length
        length = cols
        if (cols > oldLength) {
            if (data.size < cols * CELL_SIZE) data = data.copyOf(cols * CELL_SIZE)
            for (i in oldLength until cols) setCell(i, fill)
        } else if (cols < oldLength) {
            combined.keys.retainAll { it < cols }
            extended.keys.retainAll { it < cols }
        }
    }

    fun fill(fill: Cell, respectProtect: Boolean = false) {
        if (respectProtect) {
            for (i in 0 until length) {
                if (!isProtected(i)) setCell(i, fill)
            }
            return
        }
        combined = HashMap()
        extended = HashMap()
        for (i in 0 until length) setCell(i, fill)
    }

    fun copyFrom(line: BufferLine) {
        if (length == line.length) {
            line.data.copyInto(data, 0, 0, length * CELL_SIZE)
        } else {
            data = line.data.copyOf(line.length * CELL_SIZE)
        }
        length = line.length
        combined = HashMap(line.combined)
        extended = HashMap(line.extended)
        isWrapped = line.isWrapped
    }

    val trimmedLength: Int
        get() {
            for (i in length - 1 downTo 0) {
                if (hasContent(i)) return i + width(i)
            }
            return 0
        }

    /** Copies cells of a line, which may be this one, and all of its combined text from [sourceCol] on. */
    fun copyCellsFrom(source: BufferLine, sourceCol: Int, col: Int, count: Int, reverse: Boolean = false) {
        if (reverse) {
            for (i in count - 1 downTo 0) copyCell(source, sourceCol + i, col + i)
        } else {
            for (i in 0 until count) copyCell(source, sourceCol + i, col + i)
        }
        if (source.combined.isEmpty()) return
        // In ascending order: within one line, text may be overwritten before it is read.
        for (index in source.combined.keys.filter { it >= sourceCol }.sorted()) {
            combined[index - sourceCol + col] = source.combined.getValue(index)
        }
    }

    private fun copyCell(source: BufferLine, from: Int, to: Int) {
        val bg = source.bg(from)
        write(to, source.content(from), source.fg(from), bg)
        if (bg and BgFlags.HAS_EXTENDED != 0) extended[to] = source.extended.getValue(from)
    }

    /** The text of the line up to its last cell with content. */
    fun trimmedText() = buildString {
        val end = minOf(this@BufferLine.length, trimmedLength)
        var col = 0
        while (col < end) {
            append(text(col).ifEmpty { " " })
            col += maxOf(width(col), 1)
        }
    }
}
