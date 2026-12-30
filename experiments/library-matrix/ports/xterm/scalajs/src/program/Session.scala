package xterm.program

import scala.collection.mutable.ArrayBuffer

import xterm.Terminal
import xterm.buffer.{Attributes, Buffer, BufferOptions, Cell}

/** The terminal under test and the running record of what it did. */
final class Session(options: BufferOptions, cols: Int, rows: Int, val detail: Boolean):
  val terminal: Terminal = Terminal(options, cols, rows, onReply)
  val replies: ArrayBuffer[String] = ArrayBuffer.empty
  var writes = 0
  var bytes = 0
  var resizes = 0
  var replyCount = 0
  var hash = 17
  private val cell = Cell.empty(Attributes())

  private def onReply(reply: String): Unit =
    replyCount += 1
    add(reply)
    if detail then replies += reply

  private def add(value: Int): Unit = hash = hash * 31 + value

  private def add(value: Boolean): Unit = add(if value then 1 else 0)

  private def add(text: String): Unit = for char <- text do add(char.toInt)

  def write(text: String): Unit =
    terminal.write(text)
    recordWrite(text.length)

  def write(data: Array[Byte], start: Int, end: Int): Unit =
    terminal.write(data, start, end)
    recordWrite(end - start)

  private def recordWrite(length: Int): Unit =
    writes += 1
    bytes += length
    val buffer = terminal.input.buffer
    add(buffer.x)
    add(buffer.y)
    add(buffer.ybase)
    add(buffer.ydisp)
    add(buffer.lines.length)
    add(terminal.input.dirtyRows.start)
    add(terminal.input.dirtyRows.end)

  def resize(cols: Int, rows: Int): Unit =
    terminal.resize(cols, rows)
    resizes += 1
    val buffer = terminal.input.buffer
    add(buffer.x)
    add(buffer.y)
    addLines(buffer, buffer.ybase until buffer.ybase + terminal.input.service.rows)

  private def addLines(buffer: Buffer, range: Range): Unit =
    for y <- range do
      // Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
      if y >= buffer.lines.length then add(-1)
      else
        val line = buffer.lines(y)
        add(line.isWrapped)
        add(line.length)
        for x <- 0 until line.length do
          line.loadCell(x, cell)
          add(cell.content)
          add(cell.fg)
          add(cell.bg)
          if cell.isCombined then add(cell.combined)
          if cell.hasExtended then
            add(cell.extended.packed)
            add(cell.extended.urlId)

  private def addBuffer(buffer: Buffer): Unit =
    add(buffer.x)
    add(buffer.y)
    add(buffer.ybase)
    add(buffer.ydisp)
    add(buffer.scrollTop)
    add(buffer.scrollBottom)
    add(buffer.saved.x)
    add(buffer.saved.y)
    for x <- 0 until terminal.input.service.cols do add(buffer.tabs(x))
    add(buffer.markers.size)
    add(buffer.lines.length)
    addLines(buffer, 0 until buffer.lines.length)

  /** Adds everything that is left to compare. */
  def finish(): Unit =
    val input = terminal.input
    addBuffer(input.service.buffers.normal)
    addBuffer(input.service.buffers.alternate)
    add(input.attributes.fg)
    add(input.attributes.bg)
    for link <- input.links.links do
      add(link.id)
      add(link.uri)
      for marker <- link.lines do add(marker.line)
