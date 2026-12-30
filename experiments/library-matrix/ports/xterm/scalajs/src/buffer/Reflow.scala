package xterm.buffer

import scala.collection.mutable.ArrayBuffer

/** Rewrapping of wrapped lines when the width changes. One group is a line and the wrapped lines below it. */
object Reflow:
  final case class LineRange(start: Int, count: Int)

  final case class Insertion(start: Int, lines: Seq[BufferLine])

  type Group = collection.IndexedSeq[BufferLine]

  /** The length of a line of a group, without the empty last cell that a wide character leaves when
    * it wraps.
    */
  private def wrappedLength(group: Group, index: Int, cols: Int): Int =
    val line = group(index)
    if index == group.size - 1 then line.trimmedLength
    else
      val endsEmpty = !line.hasContent(cols - 1) && line.width(cols - 1) == 1
      if endsEmpty && group(index + 1).width(0) == 2 then cols - 1 else cols

  /** Moves cells up within every group and returns the lines that are left empty. */
  def unwrapLines(
      lines: CircularList[BufferLine],
      oldCols: Int,
      newCols: Int,
      cursorRow: Int,
      empty: Cell,
      reflowCursorLine: Boolean
  ): Seq[LineRange] =
    val toRemove = ArrayBuffer.empty[LineRange]
    var y = 0
    while y < lines.length - 1 do
      var end = y + 1
      val group = ArrayBuffer(lines(y))
      while end < lines.length && lines(end).isWrapped do
        group += lines(end)
        end += 1
      if group.size > 1 && (reflowCursorLine || cursorRow < y || cursorRow >= end) then
        val removable = unwrapGroup(group, oldCols, newCols, empty)
        if removable > 0 then toRemove += LineRange(end - removable, removable)
      y = end
    toRemove.toSeq

  /** Returns how many lines at the end of the group are left empty. */
  private def unwrapGroup(group: Group, oldCols: Int, newCols: Int, empty: Cell): Int =
    var to = 0
    var toCol = wrappedLength(group, to, oldCols)
    var from = 1
    var fromCol = 0
    while from < group.size do
      val fromLength = wrappedLength(group, from, oldCols)
      val count = (fromLength - fromCol).min(newCols - toCol)
      group(to).copyCellsFrom(group(from), fromCol, toCol, count)
      toCol += count
      if toCol == newCols then
        to += 1
        toCol = 0
      fromCol += count
      if fromCol == fromLength then
        from += 1
        fromCol = 0
      // A wide character must not be cut at the end of the line above.
      if toCol == 0 && to != 0 && group(to - 1).width(newCols - 1) == 2 then
        group(to).copyCellsFrom(group(to - 1), newCols - 1, toCol, 1)
        toCol += 1
        group(to - 1).setCell(newCols - 1, empty)
    group(to).replaceCells(toCol, newCols, empty)
    (group.size - 1 to 1 by -1).takeWhile(i => i > to || group(i).trimmedLength == 0).size

  /** Takes the emptied lines out in one pass and returns how many there were. */
  def removeLines(lines: CircularList[BufferLine], ranges: Seq[LineRange]): Int =
    val pending = ranges.iterator.buffered
    val kept = ArrayBuffer.empty[BufferLine]
    var removed = 0
    var index = 0
    while index < lines.length do
      if pending.headOption.exists(_.start == index) then
        val range = pending.next()
        lines.observer.onDelete(index - removed, range.count)
        index += range.count
        removed += range.count
      else
        kept += lines(index)
        index += 1
    for (line, i) <- kept.iterator.zipWithIndex do lines(i) = line
    lines.length = kept.size
    removed

  /** The line lengths of a group at a smaller width. A line is one cell shorter if a wide character
    * would be cut.
    */
  private def narrowerLengths(group: Group, oldCols: Int, newCols: Int): IndexedSeq[Int] =
    val lengths = IndexedSeq.newBuilder[Int]
    val needed = group.indices.iterator.map(wrappedLength(group, _, oldCols)).sum
    var col = 0
    var line = 0
    var available = 0
    while available < needed do
      if needed - available < newCols then
        lengths += needed - available
        available = needed
      else
        col += newCols
        val oldLength = wrappedLength(group, line, oldCols)
        if col > oldLength then
          col -= oldLength
          line += 1
        val endsWithWide = group(line).width(col - 1) == 2
        if endsWithWide then col -= 1
        val length = if endsWithWide then newCols - 1 else newCols
        lengths += length
        available += length
    lengths.result()

  /** Rewraps a group to a smaller width. Appends the lines it needs in addition to `group` and
    * returns how many there are; -1 if a line of empty cells needs none at all.
    */
  def wrapGroup(group: ArrayBuffer[BufferLine], oldCols: Int, newCols: Int, empty: Cell): Int =
    val oldCount = group.size
    val lastLength = group.last.trimmedLength
    val lengths = narrowerLengths(group, oldCols, newCols)
    val linesToAdd = lengths.size - oldCount
    group ++= Iterator.fill(linesToAdd)(BufferLine.filled(newCols, empty, isWrapped = true))

    // Backwards, because the cells move down within the same lines.
    var to = lengths.size - 1
    var toCol = lengths.lastOption.getOrElse(0)
    var from = oldCount - 1
    var fromCol = lastLength
    while from >= 0 && to >= 0 do
      val count = fromCol.min(toCol)
      group(to).copyCellsFrom(group(from), fromCol - count, toCol - count, count, reverse = true)
      toCol -= count
      if toCol == 0 then
        to -= 1
        if to >= 0 then toCol = lengths(to)
      fromCol -= count
      if fromCol == 0 then
        from -= 1
        fromCol = wrappedLength(group, from.max(0), oldCols)

    // A wide character that moved to the next line leaves an empty cell.
    for (length, i) <- lengths.iterator.zipWithIndex if length < newCols do group(i).setCell(length, empty)
    linesToAdd

  /** Puts the added lines into the list in one pass, dropping lines at the start that do not fit.
    * `insertions` start with the last one.
    */
  def insertLines(lines: CircularList[BufferLine], insertions: Seq[Insertion], inserted: Int): Unit =
    val originals = Array.tabulate(lines.length)(lines(_))
    val pending = insertions.iterator.buffered
    var events = List.empty[LineRange]
    var original = originals.length - 1
    var insertedSoFar = 0
    lines.length = lines.maxLength.min(originals.length + inserted)
    var index = lines.length - 1
    while index >= 0 do
      if pending.headOption.exists(_.start > original + insertedSoFar) then
        val insertion = pending.next()
        for line <- insertion.lines.reverseIterator do
          lines.setUnchecked(index, line)
          index -= 1
        events ::= LineRange(original + 1, insertion.lines.size)
        insertedSoFar += insertion.lines.size
      else
        lines(index) = originals(original)
        index -= 1
        original -= 1
    var emitted = 0
    for event <- events do
      lines.observer.onInsert(event.start + emitted, event.count)
      emitted += event.count
    val overflow = originals.length + inserted - lines.maxLength
    if overflow > 0 then lines.observer.onTrim(overflow)
