package xterm

import xterm.buffer.BufferOptions
import xterm.input.{InputHandler, Utf16Decoder, Utf8Decoder}

/** The terminal core: bytes in, a grid of cells out. */
final class Terminal(options: BufferOptions, cols: Int, rows: Int, onReply: String => Unit):
  import Terminal.*

  val input: InputHandler = InputHandler(options, cols.max(MinimumCols), rows.max(MinimumRows), onReply)
  private val utf16 = Utf16Decoder()
  private val utf8 = Utf8Decoder()
  private var parseBuffer = new Array[Int](4096)

  def write(data: String): Unit = parse(0, data.length)(utf16.decode(data, _, _, parseBuffer))

  /** Writes the bytes from `start` to `end`. */
  def write(data: Array[Byte], start: Int, end: Int): Unit = parse(start, end)(utf8.decode(data, _, _, parseBuffer))

  private inline def parse(start: Int, end: Int)(inline decode: (Int, Int) => Int): Unit =
    val needed = (end - start).min(MaxParseBufferLength)
    if parseBuffer.length < needed then parseBuffer = new Array(needed)
    input.dirtyRows.clear(input.buffer.y)
    for from <- start until end by MaxParseBufferLength do
      val size = decode(from, (from + MaxParseBufferLength).min(end))
      input.parser.parse(parseBuffer, size)

  def resize(cols: Int, rows: Int): Unit =
    val service = input.service
    if cols != service.cols || rows != service.rows then
      service.resize(cols.max(MinimumCols), rows.max(MinimumRows))

object Terminal:
  /** Code points decoded and parsed at a time. */
  private val MaxParseBufferLength = 131072

  private val MinimumCols = 2
  private val MinimumRows = 1
