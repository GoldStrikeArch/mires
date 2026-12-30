// The xterm.js 6.0.0 terminal core in Scala, driven as libraries/xterm/program.mjs drives the npm
// package. This file is the boundary: the input is read through a facade trait and the result is
// built as plain JS objects.

package xterm

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*
import scala.scalajs.js.annotation.JSExportTopLevel

import xterm.buffer.BufferOptions
import xterm.program.Fuzz.fuzz
import xterm.program.{Generator, Session}

@js.native
trait Input extends js.Object:
  val cols: Int = js.native
  val rows: Int = js.native
  val scrollback: Int = js.native
  val reflowCursorLine: Boolean = js.native
  val encoding: String = js.native
  val writes: js.Array[String] = js.native
  val split: Int = js.native
  val repeat: Int = js.native
  val sizes: js.Array[js.Tuple2[Int, Int]] = js.native
  val salt: Int = js.native
  val schedule: js.Array[String] = js.native
  val bytes: Int = js.native
  val chunk: Int = js.native
  val resizeEvery: Int = js.native
  val detail: Boolean = js.native

object Main:
  @JSExportTopLevel("run")
  def run(input: Input): js.Dictionary[js.Any] =
    val options = BufferOptions(input.scrollback, input.reflowCursorLine)
    val session = Session(options, input.cols, input.rows, input.detail)
    script(session, input)
    if input.schedule.nonEmpty then generate(session, input)
    session.finish()
    result(session)

  /** Scripted writes: strings as they are (UTF-16), or one byte per character (UTF-8 input). */
  private def script(session: Session, input: Input): Unit =
    for _ <- 0 until input.repeat do
      for
        text <- input.writes
        part <- text.grouped(if input.split > 0 then input.split else text.length.max(1))
      do
        if input.encoding == "utf16" then session.write(part)
        else session.write(part.map(_.toByte).toArray, 0, part.length)
      for size <- input.sizes do session.resize(size._1, size._2)

  /** Generated writes: operations in the order of `schedule` until `bytes` are produced, cut into
    * chunks of random size that ignore sequence and character boundaries. Resizes fall between
    * chunks, wherever the output happens to be cut.
    */
  private def generate(session: Session, input: Input): Unit =
    val service = session.terminal.input.service
    val generator = Generator(input.salt)
    import generator.{out, random}
    var produced = 0
    var size = 1 + random.below(input.chunk)
    var step = 0
    while produced < input.bytes do
      val before = out.length
      input.schedule(step % input.schedule.length) match
        case "log"     => generator.log()
        case "frame"   => generator.frame(service.cols, service.rows)
        case "unicode" => generator.unicode()
        case "long"    => generator.long()
        case "fuzz"    => generator.fuzz(service.cols, service.rows)
      produced += out.length - before
      var start = 0
      while out.length - start >= size do
        session.write(out.bytes, start, start + size)
        start += size
        size = 1 + random.below(input.chunk)
      out.drop(start)
      if input.resizeEvery > 0 && step % input.resizeEvery == input.resizeEvery - 1 then
        // Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md).
        val cols = 4 + 4 * ((input.cols >> 3) + random.below(input.cols >> 2))
        val rows = (input.rows >> 1).max(1) + random.below(input.rows + 1)
        session.resize(cols, rows)
      step += 1
    if out.length > 0 then session.write(out.bytes, 0, out.length)

  private def result(session: Session): js.Dictionary[js.Any] =
    val terminal = session.terminal.input
    val buffers = terminal.service.buffers
    val active = buffers.active
    val result = js.Dictionary[js.Any](
      "writes" -> session.writes,
      "bytes" -> session.bytes,
      "resizes" -> session.resizes,
      "cols" -> terminal.service.cols,
      "rows" -> terminal.service.rows,
      "screen" -> (if buffers.isAlternate then "alt" else "normal"),
      "cursor" -> js.Array(active.x, active.y),
      "base" -> active.ybase,
      "lines" -> js.Array(buffers.normal.lines.length, buffers.alternate.lines.length),
      "title" -> terminal.windowTitle,
      "links" -> terminal.links.links.size,
      "replies" -> session.replyCount,
      "hash" -> session.hash
    )
    if session.detail then
      val modes = terminal.modes
      result("icon") = terminal.iconName
      result("answers") = session.replies.toJSArray
      result("modes") = js.Dictionary[js.Any](
        "insert" -> modes.insert,
        "convertEol" -> terminal.convertEol,
        "applicationCursor" -> modes.applicationCursorKeys,
        "applicationKeypad" -> modes.applicationKeypad,
        "bracketedPaste" -> modes.bracketedPaste,
        "origin" -> modes.origin,
        "reverseWraparound" -> modes.reverseWraparound,
        "sendFocus" -> modes.sendFocus,
        "synchronizedOutput" -> modes.synchronizedOutput,
        "wraparound" -> modes.wraparound,
        "cursorHidden" -> terminal.cursorHidden,
        "cursorBlink" -> terminal.cursorBlink,
        "cursorShape" -> modes.cursorShape.fold("default")(_.label),
        "cursorShapeBlink" -> modes.cursorShapeBlink,
        "mouse" -> terminal.mouseProtocol.label,
        "mouseEncoding" -> terminal.mouseEncoding.label
      )
      result("text") = (0 until active.lines.length).map(active.lines(_).trimmedText).toJSArray
    result
