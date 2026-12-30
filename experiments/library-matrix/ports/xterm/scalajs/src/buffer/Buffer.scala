package xterm.buffer

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

import xterm.input.Charset

final case class BufferOptions(scrollback: Int, reflowCursorLine: Boolean)

/** What DECSC saves. */
final class SavedCursor(
    var x: Int = 0,
    var y: Int = 0,
    val fg: Int = 0,
    val bg: Int = 0,
    val charset: Option[Charset] = None
)

/** One screen with its scrollback. */
final class Buffer(
    hasScrollback: Boolean,
    options: BufferOptions,
    links: LinkService,
    private var cols: Int,
    private var rows: Int
):
  private var currentMarkers = Markers(links)
  private var currentLines = CircularList[BufferLine](maxLines(rows), currentMarkers)

  /** First row of the viewport and first row of the screen, as indexes into `lines`. */
  var ydisp = 0
  var ybase = 0

  /** Cursor, relative to the screen. `x` is one past the last column before a wrap. */
  var x = 0
  var y = 0
  var scrollTop = 0
  var scrollBottom: Int = rows - 1
  val tabs: mutable.HashSet[Int] = mutable.HashSet.empty
  var saved: SavedCursor = SavedCursor()

  addTabStops(0)

  def markers: Markers = currentMarkers
  def lines: CircularList[BufferLine] = currentLines

  /** Index in `lines` of the cursor's row. */
  def row: Int = ybase + y

  def cursorLine: BufferLine = lines(row)

  def blankLine(attributes: Attributes, isWrapped: Boolean = false): BufferLine =
    BufferLine.filled(cols, Cell.empty(attributes), isWrapped)

  private def maxLines(rows: Int): Int = if hasScrollback then rows + options.scrollback else rows

  def fillViewportRows(attributes: Attributes = Attributes()): Unit =
    if lines.length == 0 then for _ <- 0 until rows do lines.push(blankLine(attributes))

  def clear(): Unit =
    ydisp = 0
    ybase = 0
    x = 0
    y = 0
    currentMarkers = Markers(links)
    currentLines = CircularList(maxLines(rows), currentMarkers)
    scrollTop = 0
    scrollBottom = rows - 1
    tabs.clear()
    addTabStops(0)

  def resize(newCols: Int, newRows: Int): Unit =
    val empty = Cell.empty(Attributes())
    val newMaxLength = maxLines(newRows)
    if newMaxLength > lines.maxLength then lines.maxLength = newMaxLength

    if lines.length > 0 then
      if cols < newCols then resizeLines(newCols, empty)
      val addToY = resizeRows(newCols, newRows, empty)
      if newMaxLength < lines.maxLength then
        val excess = lines.length - newMaxLength
        if excess > 0 then
          lines.trimStart(excess)
          ybase = (ybase - excess).max(0)
          ydisp = (ydisp - excess).max(0)
          saved.y = (saved.y - excess).max(0)
        lines.maxLength = newMaxLength
      x = x.min(newCols - 1)
      y = y.min(newRows - 1) + addToY
      saved.x = saved.x.min(newCols - 1)
      scrollTop = 0
    scrollBottom = newRows - 1

    if hasScrollback then
      if newCols > cols then reflowLarger(newCols, newRows, empty)
      else if newCols < cols then
        reflowSmaller(newCols, newRows, empty)
        resizeLines(newCols, empty)
    cols = newCols
    rows = newRows

  private def resizeLines(cols: Int, empty: Cell): Unit =
    for i <- 0 until lines.length do lines(i).resize(cols, empty)

  /** Adds or removes rows and returns how far the cursor moves down for it. */
  private def resizeRows(newCols: Int, newRows: Int, empty: Cell): Int =
    var addToY = 0
    for _ <- rows until newRows if lines.length < newRows + ybase do
      if ybase > 0 && lines.length <= ybase + y + addToY + 1 then
        // There is scrollback and nothing below the cursor: scroll up.
        ybase -= 1
        addToY += 1
        if ydisp > 0 then ydisp -= 1
      else lines.push(BufferLine.filled(newCols, empty))
    for _ <- newRows until rows if lines.length > newRows + ybase do
      // A line below the cursor goes first.
      if lines.length > ybase + y + 1 then lines.pop()
      else
        ybase += 1
        ydisp += 1
    addToY

  private def reflowLarger(newCols: Int, newRows: Int, empty: Cell): Unit =
    val toRemove = Reflow.unwrapLines(lines, cols, newCols, row, empty, options.reflowCursorLine)
    if toRemove.nonEmpty then
      val removed = Reflow.removeLines(lines, toRemove)
      for _ <- 0 until removed do
        if ybase == 0 then
          if y > 0 then y -= 1
          if lines.length < newRows then lines.push(BufferLine.filled(newCols, empty))
        else
          if ydisp == ybase then ydisp -= 1
          ybase -= 1
      saved.y = (saved.y - removed).max(0)

  private def reflowSmaller(newCols: Int, newRows: Int, empty: Cell): Unit =
    val insertions = ArrayBuffer.empty[Reflow.Insertion]
    var inserted = 0
    // Backwards, because lines at the start may be trimmed.
    var end = lines.length
    while end > 0 do
      var start = end - 1
      val needsWrap = lines.get(start).exists(line => line.isWrapped || line.trimmedLength > newCols)
      if needsWrap then
        while start > 0 && lines(start).isWrapped do start -= 1
        if options.reflowCursorLine || row < start || row >= end then
          val group = ArrayBuffer.tabulate(end - start)(i => lines(start + i))
          val linesToAdd = Reflow.wrapGroup(group, cols, newCols, empty)
          val filled = if ybase == 0 && y != lines.length - 1 then y else lines.length
          val trimmed = (filled - lines.maxLength + linesToAdd).max(0)
          if linesToAdd > 0 then
            insertions += Reflow.Insertion(end + inserted, group.drop(end - start).toSeq)
            inserted += linesToAdd
          for _ <- 0 until linesToAdd - trimmed do moveViewportDown(newRows, inserted)
          saved.y = (saved.y + linesToAdd).min(ybase + newRows - 1)
      end = start
    if insertions.nonEmpty then Reflow.insertLines(lines, insertions.toSeq, inserted)

  /** Makes room on the screen for one of the `inserted` lines. */
  private def moveViewportDown(newRows: Int, inserted: Int): Unit =
    if ybase == 0 then
      if y < newRows - 1 then
        y += 1
        lines.pop()
      else
        ybase += 1
        ydisp += 1
    else if ybase < lines.maxLength.min(lines.length + inserted) - newRows then
      if ybase == ydisp then ydisp += 1
      ybase += 1

  private def addTabStops(from: Int): Unit = tabs ++= from until cols by Buffer.TabStopWidth

  /** Continues the tab stops after a resize from the last one before `col`. */
  def extendTabStops(col: Int): Unit = addTabStops(if tabs(col) then col else previousStop(col))

  def previousStop(from: Int): Int =
    var col = from - 1
    while !tabs(col) && col > 0 do col -= 1
    clampCol(col)

  def nextStop(from: Int): Int =
    var col = from + 1
    while !tabs(col) && col < cols do col += 1
    clampCol(col)

  private def clampCol(col: Int): Int = if col >= cols then cols - 1 else col.max(0)

object Buffer:
  private val TabStopWidth = 8
