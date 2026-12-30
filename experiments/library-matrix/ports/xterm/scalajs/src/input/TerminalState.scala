package xterm.input

import xterm.buffer.*
import xterm.parser.EscapeSequenceParser

/** The rows a write has touched, for a renderer. */
final class DirtyRows:
  private var first = 0
  private var last = 0

  def start: Int = first
  def end: Int = last

  def clear(y: Int): Unit =
    first = y
    last = y

  def mark(y: Int): Unit = if y < first then first = y else if y > last then last = y

  def markRange(from: Int, to: Int): Unit =
    first = first.min(from).min(to)
    last = last.max(from).max(to)

/** The state that sequences act on, and what the groups of handlers share. */
abstract class TerminalState(options: BufferOptions, cols: Int, rows: Int, val onReply: String => Unit):
  val links: LinkService = LinkService()
  val service: BufferService = BufferService(options, links, cols, rows)
  val charsets: CharsetService = CharsetService()
  val dirtyRows: DirtyRows = DirtyRows()
  var attributes: Attributes = Attributes()
  var modes: Modes = Modes()
  var mouseProtocol: MouseProtocol = MouseProtocol.None
  var mouseEncoding: MouseEncoding = MouseEncoding.Default

  // These survive a reset.
  var cursorHidden = false
  var convertEol = false
  var cursorBlink = false
  var windowTitle = ""
  var iconName = ""

  val parser: EscapeSequenceParser = EscapeSequenceParser(print)

  /** Prints a run of characters into the grid. */
  def print(data: Array[Int], start: Int, end: Int): Unit

  def buffer: Buffer = service.buffer

  /** Erased cells keep the background colour and nothing else. */
  def eraseAttributes: Attributes = Attributes(bg = attributes.bg & (ColorBits.ModeMask | ColorBits.RgbMask))

  def eraseCell: Cell = Cell.empty(eraseAttributes)

  /** RIS. */
  def fullReset(): Unit =
    parser.reset()
    attributes = Attributes()
    service.reset()
    markScrollRegion()
    charsets.reset()
    modes = Modes()
    mouseProtocol = MouseProtocol.None
    mouseEncoding = MouseEncoding.Default

  def markCursorRow(): Unit = dirtyRows.mark(buffer.y)

  def markScrollRegion(): Unit = dirtyRows.markRange(buffer.scrollTop, buffer.scrollBottom)

  def scroll(isWrapped: Boolean = false): Unit =
    service.scroll(eraseAttributes, isWrapped)
    markScrollRegion()

  /** Moves the cursor into the screen, or into the scroll region in origin mode. */
  def restrictCursor(maxCol: Int = service.cols - 1): Unit =
    val buffer = this.buffer
    buffer.x = buffer.x.max(0).min(maxCol)
    buffer.y =
      if modes.origin then buffer.y.max(buffer.scrollTop).min(buffer.scrollBottom)
      else buffer.y.max(0).min(service.rows - 1)
    markCursorRow()

  def setCursor(x: Int, y: Int): Unit =
    markCursorRow()
    buffer.x = x
    buffer.y = if modes.origin then offset(buffer.scrollTop, y) else y
    restrictCursor()
    markCursorRow()

  def moveCursor(x: Int, y: Int): Unit =
    restrictCursor()
    setCursor(offset(buffer.x, x), offset(buffer.y, y))

  /** A position on the screen, which is not negative, moved by a parameter of any size. */
  private def offset(position: Int, by: Int) = if by > Int.MaxValue - position then Int.MaxValue else position + by
