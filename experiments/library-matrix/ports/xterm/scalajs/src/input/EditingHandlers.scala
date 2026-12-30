package xterm.input

import xterm.buffer.{Attributes, BgFlags, BufferLine, Cell}
import xterm.parser.Params

/** Erasing, inserting, deleting and scrolling of cells and lines. */
trait EditingHandlers:
  this: TerminalState =>

  private def eraseCells(y: Int, start: Int, end: Int, clearWrap: Boolean, respectProtect: Boolean): Unit =
    for line <- buffer.lines.get(buffer.ybase + y) do
      line.replaceCells(start, end, eraseCell, respectProtect)
      if clearWrap then line.isWrapped = false

  private def resetLine(y: Int, respectProtect: Boolean): Unit =
    for line <- buffer.lines.get(buffer.ybase + y) do
      line.fill(eraseCell, respectProtect)
      buffer.markers.clearLine(buffer.ybase + y)
      line.isWrapped = false

  def eraseInDisplay(params: Params, respectProtect: Boolean): Unit =
    val cols = service.cols
    val rows = service.rows
    restrictCursor(cols)
    val x = buffer.x
    val y = buffer.y
    params(0) match
      case 0 =>
        dirtyRows.mark(y)
        eraseCells(y, x, cols, clearWrap = x == 0, respectProtect)
        for row <- y + 1 until rows do resetLine(row, respectProtect)
        dirtyRows.mark(rows)
      case 1 =>
        dirtyRows.mark(y)
        eraseCells(y, 0, x + 1, clearWrap = true, respectProtect)
        // The original leaves out the scrollback here and changes line y + 1 of it.
        if x + 1 >= cols then buffer.lines(y + 1).isWrapped = false
        for row <- y - 1 to 0 by -1 do resetLine(row, respectProtect)
        dirtyRows.mark(0)
      case 2 =>
        dirtyRows.mark(rows - 1)
        for row <- rows - 1 to 0 by -1 do resetLine(row, respectProtect)
        dirtyRows.mark(0)
      case 3 =>
        val scrollback = buffer.lines.length - rows
        if scrollback > 0 then
          buffer.lines.trimStart(scrollback)
          buffer.ybase = (buffer.ybase - scrollback).max(0)
          buffer.ydisp = (buffer.ydisp - scrollback).max(0)
      case _ =>

  def eraseInLine(params: Params, respectProtect: Boolean): Unit =
    val cols = service.cols
    restrictCursor(cols)
    val x = buffer.x
    val y = buffer.y
    params(0) match
      case 0 => eraseCells(y, x, cols, clearWrap = x == 0, respectProtect)
      case 1 => eraseCells(y, 0, x + 1, clearWrap = false, respectProtect)
      case 2 => eraseCells(y, 0, cols, clearWrap = true, respectProtect)
      case _ =>
    markCursorRow()

  /** Changes the cursor's line, starting at the cursor. */
  private inline def editLine(inline edit: (BufferLine, Int) => Unit): Unit =
    restrictCursor()
    for line <- buffer.lines.get(buffer.row) do
      edit(line, buffer.x)
      markCursorRow()

  def insertChars(params: Params): Unit = editLine((line, x) => line.insertCells(x, params.count, eraseCell))

  def deleteChars(params: Params): Unit = editLine((line, x) => line.deleteCells(x, params.count, eraseCell))

  def eraseChars(params: Params): Unit =
    editLine((line, x) => line.replaceCells(x, x + params.count.min(line.length), eraseCell))

  private def isInScrollRegion = buffer.y >= buffer.scrollTop && buffer.y <= buffer.scrollBottom

  /** Repeatedly takes one line out and puts a blank one in elsewhere. */
  private def rotateLines(count: Int, from: Int, to: Int, attributes: Attributes): Unit =
    val buffer = this.buffer
    for _ <- 0 until count do
      buffer.lines.remove(buffer.ybase + from)
      buffer.lines.insert(buffer.ybase + to, buffer.blankLine(attributes))

  def insertLines(params: Params): Unit =
    restrictCursor()
    if isInScrollRegion then
      rotateLines(params.count, from = buffer.scrollBottom, to = buffer.y, eraseAttributes)
      dirtyRows.markRange(buffer.y, buffer.scrollBottom)
      buffer.x = 0

  def deleteLines(params: Params): Unit =
    restrictCursor()
    if isInScrollRegion then
      rotateLines(params.count, from = buffer.y, to = buffer.scrollBottom, eraseAttributes)
      dirtyRows.markRange(buffer.y, buffer.scrollBottom)
      buffer.x = 0

  def scrollUp(params: Params): Unit =
    rotateLines(params.count, from = buffer.scrollTop, to = buffer.scrollBottom, eraseAttributes)
    markScrollRegion()

  def scrollDown(params: Params): Unit =
    rotateLines(params.count, from = buffer.scrollBottom, to = buffer.scrollTop, Attributes())
    markScrollRegion()

  /** Changes every line of the scroll region if the cursor is inside of it. */
  private inline def editRegion(inline edit: BufferLine => Unit): Unit =
    if isInScrollRegion then
      for y <- buffer.scrollTop to buffer.scrollBottom do
        val line = buffer.lines(buffer.ybase + y)
        edit(line)
        line.isWrapped = false
      markScrollRegion()

  def scrollLeft(params: Params): Unit = editRegion(_.deleteCells(0, params.count, eraseCell))

  def scrollRight(params: Params): Unit = editRegion(_.insertCells(0, params.count, eraseCell))

  def insertColumns(params: Params): Unit = editRegion(_.insertCells(buffer.x, params.count, eraseCell))

  def deleteColumns(params: Params): Unit = editRegion(_.deleteCells(buffer.x, params.count, eraseCell))

  /** DECSCA. */
  def selectProtected(params: Params): Unit = params(0) match
    case 1     => attributes.bg |= BgFlags.Protected
    case 0 | 2 => attributes.bg &= ~BgFlags.Protected
    case _     =>

  /** DECALN: fills the screen with E. */
  def screenAlignmentPattern(): Unit =
    val cell = Cell.of('E', Attributes(attributes.fg, attributes.bg))
    setCursor(0, 0)
    for
      offset <- 0 until service.rows
      line <- buffer.lines.get(buffer.row + offset)
    do
      line.fill(cell)
      line.isWrapped = false
    dirtyRows.markRange(0, service.rows - 1)
    setCursor(0, 0)
