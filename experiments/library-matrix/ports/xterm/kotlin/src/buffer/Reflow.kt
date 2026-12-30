package buffer

// Rewrapping of wrapped lines when the width changes. One group is a line and the wrapped lines
// below it.

class LineRange(val start: Int, val count: Int)

class Insertion(val start: Int, val lines: List<BufferLine>)

/**
 * The length of a line of a group, without the empty last cell that a wide character leaves when it
 * wraps.
 */
private fun List<BufferLine>.wrappedLength(index: Int, cols: Int): Int {
    val line = this[index]
    if (index == lastIndex) return line.trimmedLength
    val endsEmpty = !line.hasContent(cols - 1) && line.width(cols - 1) == 1
    return if (endsEmpty && this[index + 1].width(0) == 2) cols - 1 else cols
}

/** Moves cells up within every group and returns the lines that are left empty. */
fun unwrapLines(
    lines: CircularList<BufferLine>,
    oldCols: Int,
    newCols: Int,
    cursorRow: Int,
    empty: Cell,
    reflowCursorLine: Boolean,
): List<LineRange> {
    val toRemove = mutableListOf<LineRange>()
    var y = 0
    while (y < lines.length - 1) {
        var end = y + 1
        val group = mutableListOf(lines[y]!!)
        while (end < lines.length && lines[end]!!.isWrapped) group += lines[end++]!!
        if (group.size > 1 && (reflowCursorLine || cursorRow !in y until end)) {
            val removable = unwrapGroup(group, oldCols, newCols, empty)
            if (removable > 0) toRemove += LineRange(end - removable, removable)
        }
        y = end
    }
    return toRemove
}

/** Returns how many lines at the end of the group are left empty. */
private fun unwrapGroup(group: List<BufferLine>, oldCols: Int, newCols: Int, empty: Cell): Int {
    var to = 0
    var toCol = group.wrappedLength(to, oldCols)
    var from = 1
    var fromCol = 0
    while (from < group.size) {
        val fromLength = group.wrappedLength(from, oldCols)
        val count = minOf(fromLength - fromCol, newCols - toCol)
        group[to].copyCellsFrom(group[from], fromCol, toCol, count)
        toCol += count
        if (toCol == newCols) {
            to++
            toCol = 0
        }
        fromCol += count
        if (fromCol == fromLength) {
            from++
            fromCol = 0
        }
        // A wide character must not be cut at the end of the line above.
        if (toCol == 0 && to != 0 && group[to - 1].width(newCols - 1) == 2) {
            group[to].copyCellsFrom(group[to - 1], newCols - 1, toCol++, 1)
            group[to - 1].setCell(newCols - 1, empty)
        }
    }
    group[to].replaceCells(toCol, newCols, empty)

    var removable = 0
    for (i in group.lastIndex downTo 1) {
        if (i <= to && group[i].trimmedLength != 0) break
        removable++
    }
    return removable
}

/** Takes the emptied lines out in one pass and returns how many there were. */
fun removeLines(lines: CircularList<BufferLine>, ranges: List<LineRange>): Int {
    val layout = mutableListOf<Int>()
    var next = 0
    var removed = 0
    var index = 0
    while (index < lines.length) {
        val range = ranges.getOrNull(next)
        if (range?.start == index) {
            lines.observer.onDelete(index - removed, range.count)
            index += range.count
            removed += range.count
            next++
        } else {
            layout += index++
        }
    }
    val kept = layout.map { lines[it] }
    kept.forEachIndexed { i, line -> lines[i] = line }
    lines.length = kept.size
    return removed
}

/** The line lengths of a group at a smaller width. A line is one cell shorter if a wide character would be cut. */
private fun narrowerLengths(group: List<BufferLine>, oldCols: Int, newCols: Int): List<Int> {
    val lengths = mutableListOf<Int>()
    val needed = group.indices.sumOf { group.wrappedLength(it, oldCols) }
    var col = 0
    var line = 0
    var available = 0
    while (available < needed) {
        if (needed - available < newCols) {
            lengths += needed - available
            break
        }
        col += newCols
        val oldLength = group.wrappedLength(line, oldCols)
        if (col > oldLength) {
            col -= oldLength
            line++
        }
        val endsWithWide = group[line].width(col - 1) == 2
        if (endsWithWide) col--
        val length = if (endsWithWide) newCols - 1 else newCols
        lengths += length
        available += length
    }
    return lengths
}

/**
 * Rewraps a group to a smaller width. Appends the lines it needs in addition to [group] and returns
 * how many there are; -1 if a line of empty cells needs none at all.
 */
fun wrapGroup(group: MutableList<BufferLine>, oldCols: Int, newCols: Int, empty: Cell): Int {
    val oldCount = group.size
    val lastLength = group.last().trimmedLength
    val lengths = narrowerLengths(group, oldCols, newCols)
    val linesToAdd = lengths.size - oldCount
    repeat(linesToAdd) { group += BufferLine(newCols, empty, isWrapped = true) }

    // Backwards, because the cells move down within the same lines.
    var to = lengths.lastIndex
    var toCol = lengths.lastOrNull() ?: 0
    var from = oldCount - 1
    var fromCol = lastLength
    while (from >= 0 && to >= 0) {
        val count = minOf(fromCol, toCol)
        group[to].copyCellsFrom(group[from], fromCol - count, toCol - count, count, reverse = true)
        toCol -= count
        if (toCol == 0) toCol = lengths.getOrElse(--to) { 0 }
        fromCol -= count
        if (fromCol == 0) {
            from--
            fromCol = group.wrappedLength(maxOf(from, 0), oldCols)
        }
    }

    // A wide character that moved to the next line leaves an empty cell.
    lengths.forEachIndexed { i, length -> if (length < newCols) group[i].setCell(length, empty) }
    return linesToAdd
}

/**
 * Puts the added lines into the list in one pass, dropping lines at the start that do not fit.
 * [insertions] start with the last one.
 */
fun insertLines(lines: CircularList<BufferLine>, insertions: List<Insertion>, inserted: Int) {
    val originals = List(lines.length) { lines[it] }
    val events = mutableListOf<LineRange>()
    var original = originals.lastIndex
    var next = 0
    var insertedSoFar = 0
    lines.length = minOf(lines.maxLength, originals.size + inserted)
    var index = lines.length - 1
    while (index >= 0) {
        val insertion = insertions.getOrNull(next)
        if (insertion != null && insertion.start > original + insertedSoFar) {
            for (line in insertion.lines.asReversed()) lines.setUnchecked(index--, line)
            events += LineRange(original + 1, insertion.lines.size)
            insertedSoFar += insertion.lines.size
            next++
        } else {
            lines[index--] = originals[original--]
        }
    }
    var emitted = 0
    for (event in events.asReversed()) {
        lines.observer.onInsert(event.start + emitted, event.count)
        emitted += event.count
    }
    val overflow = originals.size + inserted - lines.maxLength
    if (overflow > 0) lines.observer.onTrim(overflow)
}
