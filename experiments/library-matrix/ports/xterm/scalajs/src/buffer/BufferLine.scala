package xterm.buffer

import scala.collection.mutable

/** One row of cells. Combined text and extended attributes live beside the packed words and are only
  * meaningful where a cell's flags say so.
  */
final class BufferLine private (
    private var data: Array[Int],
    private var cols: Int,
    private var combined: mutable.HashMap[Int, String],
    private var extended: mutable.HashMap[Int, ExtendedAttrs],
    var isWrapped: Boolean
):
  import BufferLine.{Bg, CellSize, Fg}

  def length: Int = cols

  def copy(): BufferLine =
    BufferLine(data.slice(0, cols * CellSize), cols, combined.clone(), extended.clone(), isWrapped)

  /** Whether a cell is on the line. Reads outside are 0 and writes outside are dropped: a wide
    * character cut off at the end of a line reports a trimmed length one past the line, and the
    * cursor may stand past the last column.
    */
  private inline def has(index: Int): Boolean = index >= 0 && index < cols

  private def content(index: Int): Int = if has(index) then data(index * CellSize) else 0

  private def write(index: Int, content: Int, fg: Int, bg: Int): Unit =
    if has(index) then
      val start = index * CellSize
      data(start) = content
      data(start + Fg) = fg
      data(start + Bg) = bg

  def fg(index: Int): Int = if has(index) then data(index * CellSize + Fg) else 0
  def bg(index: Int): Int = if has(index) then data(index * CellSize + Bg) else 0
  def width(index: Int): Int = content(index) >> Content.WidthShift
  def hasWidth(index: Int): Boolean = (content(index) & Content.WidthMask) != 0
  def hasContent(index: Int): Boolean = (content(index) & Content.HasContent) != 0
  private def isProtected(index: Int): Boolean = (bg(index) & BgFlags.Protected) != 0

  /** The text of a cell, empty for an empty cell. */
  def text(index: Int): String =
    val word = content(index)
    val codepoint = word & Content.CodepointMask
    if (word & Content.IsCombined) != 0 then combined(index)
    else if codepoint == 0 then ""
    else Character.toString(codepoint)

  def loadCell(index: Int, cell: Cell): cell.type =
    cell.content = content(index)
    cell.fg = fg(index)
    cell.bg = bg(index)
    if cell.isCombined then cell.combined = combined(index)
    if cell.hasExtended then cell.extended = extended(index)
    cell

  def setCell(index: Int, cell: Cell): Unit =
    if cell.isCombined then combined(index) = cell.combined
    if cell.hasExtended then extended(index) = cell.extended
    write(index, cell.content, cell.fg, cell.bg)

  def setCodepoint(index: Int, codepoint: Int, width: Int, attributes: Attributes): Unit =
    if attributes.hasExtended then extended(index) = attributes.extended
    write(index, codepoint | width << Content.WidthShift, attributes.fg, attributes.bg)

  /** Stacks a combining character onto a cell. A width of 0 keeps the cell's width. */
  def addCodepoint(index: Int, codepoint: Int, width: Int): Unit =
    var word = content(index)
    val base = word & Content.CodepointMask
    if (word & Content.IsCombined) != 0 then combined(index) += Character.toString(codepoint)
    else if base != 0 then
      combined(index) = Character.toString(base) + Character.toString(codepoint)
      word = word & ~Content.CodepointMask | Content.IsCombined
    else word = codepoint | 1 << Content.WidthShift
    if width != 0 then word = word & ~Content.WidthMask | width << Content.WidthShift
    write(index, word, fg(index), bg(index))

  /** Replaces one half of a wide character by an empty cell. */
  private def clearHalf(index: Int, fill: Cell): Unit = setCodepoint(index, 0, 1, fill)

  def insertCells(at: Int, count: Int, fill: Cell): Unit =
    val position = at % cols
    if position > 0 && width(position - 1) == 2 then clearHalf(position - 1, fill)
    if count < cols - position then
      val cell = Cell.empty(fill)
      for i <- cols - position - count - 1 to 0 by -1 do
        setCell(position + count + i, loadCell(position + i, cell))
      for i <- 0 until count do setCell(position + i, fill)
    else for i <- position until cols do setCell(i, fill)
    if width(cols - 1) == 2 then clearHalf(cols - 1, fill)

  def deleteCells(at: Int, count: Int, fill: Cell): Unit =
    val position = at % cols
    if count < cols - position then
      val cell = Cell.empty(fill)
      for i <- 0 until cols - position - count do setCell(position + i, loadCell(position + count + i, cell))
      for i <- cols - count until cols do setCell(i, fill)
    else for i <- position until cols do setCell(i, fill)
    if position > 0 && width(position - 1) == 2 then clearHalf(position - 1, fill)
    if width(position) == 0 && !hasContent(position) then clearHalf(position, fill)

  def replaceCells(start: Int, end: Int, fill: Cell, respectProtect: Boolean = false): Unit =
    def isOpen(index: Int) = !respectProtect || !isProtected(index)
    if start > 0 && width(start - 1) == 2 && isOpen(start - 1) then clearHalf(start - 1, fill)
    if end < cols && width(end - 1) == 2 && isOpen(end) then clearHalf(end, fill)
    for i <- start until end.min(cols) if isOpen(i) do setCell(i, fill)

  /** Shrinking keeps the array, so growing back is free of copies. */
  def resize(newCols: Int, fill: Cell): Unit =
    val oldCols = cols
    cols = newCols
    if newCols > oldCols then
      if data.length < newCols * CellSize then data = data.padTo(newCols * CellSize, 0)
      for i <- oldCols until newCols do setCell(i, fill)
    else if newCols < oldCols then
      combined.filterInPlace((index, _) => index < newCols)
      extended.filterInPlace((index, _) => index < newCols)

  def fill(fill: Cell, respectProtect: Boolean = false): Unit =
    if respectProtect then for i <- 0 until cols if !isProtected(i) do setCell(i, fill)
    else
      combined = mutable.HashMap.empty
      extended = mutable.HashMap.empty
      for i <- 0 until cols do setCell(i, fill)

  def copyFrom(line: BufferLine): Unit =
    if cols == line.cols then Array.copy(line.data, 0, data, 0, cols * CellSize)
    else data = line.data.slice(0, line.cols * CellSize)
    cols = line.cols
    combined = line.combined.clone()
    extended = line.extended.clone()
    isWrapped = line.isWrapped

  def trimmedLength: Int =
    var i = cols - 1
    while i >= 0 && !hasContent(i) do i -= 1
    if i < 0 then 0 else i + width(i)

  /** Copies cells of a line, which may be this one, and all of its combined text from `sourceCol` on. */
  def copyCellsFrom(source: BufferLine, sourceCol: Int, col: Int, count: Int, reverse: Boolean = false): Unit =
    if reverse then for i <- count - 1 to 0 by -1 do copyCell(source, sourceCol + i, col + i)
    else for i <- 0 until count do copyCell(source, sourceCol + i, col + i)
    if source.combined.nonEmpty then
      // In ascending order: within one line, text may be overwritten before it is read.
      for index <- source.combined.keysIterator.filter(_ >= sourceCol).toArray.sorted do
        combined(index - sourceCol + col) = source.combined(index)

  private def copyCell(source: BufferLine, from: Int, to: Int): Unit =
    val bg = source.bg(from)
    write(to, source.content(from), source.fg(from), bg)
    if (bg & BgFlags.HasExtended) != 0 then extended(to) = source.extended(from)

  /** The text of the line up to its last cell with content. */
  def trimmedText: String =
    val end = trimmedLength.min(cols)
    val out = StringBuilder()
    var col = 0
    while col < end do
      val cell = text(col)
      out ++= (if cell.isEmpty then " " else cell)
      col += width(col).max(1)
    out.result()

object BufferLine:
  /** 32-bit words per cell: content, foreground, background. */
  private inline val CellSize = 3
  private inline val Fg = 1
  private inline val Bg = 2

  def filled(cols: Int, fill: Cell, isWrapped: Boolean = false): BufferLine =
    val line = BufferLine(new Array(cols * CellSize), cols, mutable.HashMap.empty, mutable.HashMap.empty, isWrapped)
    for i <- 0 until cols do line.setCell(i, fill)
    line
