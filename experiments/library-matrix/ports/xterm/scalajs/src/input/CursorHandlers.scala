package xterm.input

import xterm.buffer.SavedCursor
import xterm.parser.Params

/** Cursor movement, tab stops, line feeds and what DECSC keeps. */
trait CursorHandlers:
  this: TerminalState =>

  def lineFeed(): Unit =
    val buffer = this.buffer
    markCursorRow()
    if convertEol then buffer.x = 0
    buffer.y += 1
    if buffer.y == buffer.scrollBottom + 1 then
      buffer.y -= 1
      scroll()
    else if buffer.y >= service.rows then buffer.y = service.rows - 1
    else buffer.cursorLine.isWrapped = false
    if buffer.x >= service.cols then buffer.x -= 1
    markCursorRow()

  def carriageReturn(): Unit = buffer.x = 0

  def backspace(): Unit =
    val buffer = this.buffer
    if !modes.reverseWraparound then
      restrictCursor()
      if buffer.x > 0 then buffer.x -= 1
    else
      restrictCursor(service.cols)
      if buffer.x > 0 then buffer.x -= 1
      else if buffer.y > buffer.scrollTop && buffer.y <= buffer.scrollBottom && buffer.cursorLine.isWrapped then
        buffer.cursorLine.isWrapped = false
        buffer.y -= 1
        buffer.x = service.cols - 1
        // A wide character that did not fit leaves an empty last cell.
        val line = buffer.cursorLine
        if line.hasWidth(buffer.x) && !line.hasContent(buffer.x) then buffer.x -= 1
      restrictCursor()

  def tab(): Unit = if buffer.x < service.cols then buffer.x = buffer.nextStop(buffer.x)

  def index(): Unit =
    val buffer = this.buffer
    restrictCursor()
    buffer.y += 1
    if buffer.y == buffer.scrollBottom + 1 then
      buffer.y -= 1
      scroll()
    else if buffer.y >= service.rows then buffer.y = service.rows - 1
    restrictCursor()

  def nextLine(): Unit =
    buffer.x = 0
    index()

  def reverseIndex(): Unit =
    val buffer = this.buffer
    restrictCursor()
    if buffer.y == buffer.scrollTop then
      buffer.lines.shiftUp(buffer.row, buffer.scrollBottom - buffer.scrollTop)
      buffer.lines(buffer.row) = buffer.blankLine(eraseAttributes)
      markScrollRegion()
    else
      buffer.y -= 1
      restrictCursor()

  def tabSet(): Unit = buffer.tabs += buffer.x

  def tabClear(params: Params): Unit = params(0) match
    case 0 => buffer.tabs -= buffer.x
    case 3 => buffer.tabs.clear()
    case _ =>

  def cursorForwardTab(params: Params): Unit =
    if buffer.x < service.cols then for _ <- 0 until params.count do buffer.x = buffer.nextStop(buffer.x)

  def cursorBackwardTab(params: Params): Unit =
    if buffer.x < service.cols then for _ <- 0 until params.count do buffer.x = buffer.previousStop(buffer.x)

  def cursorUp(params: Params): Unit =
    val toTop = buffer.y - buffer.scrollTop
    moveCursor(0, -(if toTop >= 0 then toTop.min(params.count) else params.count))

  def cursorDown(params: Params): Unit =
    val toBottom = buffer.scrollBottom - buffer.y
    moveCursor(0, if toBottom >= 0 then toBottom.min(params.count) else params.count)

  def cursorForward(params: Params): Unit = moveCursor(params.count, 0)

  def cursorBackward(params: Params): Unit = moveCursor(-params.count, 0)

  def cursorNextLine(params: Params): Unit =
    cursorDown(params)
    buffer.x = 0

  def cursorPrecedingLine(params: Params): Unit =
    cursorUp(params)
    buffer.x = 0

  def cursorCharAbsolute(params: Params): Unit = setCursor(params.count - 1, buffer.y)

  def cursorPosition(params: Params): Unit =
    setCursor(if params.length >= 2 then params(1).max(1) - 1 else 0, params.count - 1)

  def linePositionAbsolute(params: Params): Unit = setCursor(buffer.x, params.count - 1)

  def verticalPositionRelative(params: Params): Unit = moveCursor(0, params.count)

  def setScrollRegion(params: Params): Unit =
    val top = params.count
    val requested = if params.length < 2 then 0 else params(1)
    val bottom = if requested == 0 || requested > service.rows then service.rows else requested
    if bottom > top then
      buffer.scrollTop = top - 1
      buffer.scrollBottom = bottom - 1
      setCursor(0, 0)

  def saveCursor(): Unit =
    buffer.saved = SavedCursor(buffer.x, buffer.row, attributes.fg, attributes.bg, charsets.charset)

  /** Extended attributes are not saved. */
  def restoreCursor(): Unit =
    val saved = buffer.saved
    buffer.x = saved.x
    buffer.y = (saved.y - buffer.ybase).max(0)
    attributes.fg = saved.fg
    attributes.bg = saved.bg
    charsets.charset = saved.charset
    restrictCursor()
