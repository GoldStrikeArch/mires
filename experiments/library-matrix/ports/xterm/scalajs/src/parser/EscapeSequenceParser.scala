package xterm.parser

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

import TransitionTable.NonAsciiPrintable
import xterm.input.CharProperties

type CsiHandler = Params => Boolean

final class EscapeSequenceParser(print: (Array[Int], Int, Int) => Unit):
  import EscapeSequenceParser.*

  private val executeHandlers = mutable.HashMap.empty[Int, () => Unit]
  private val csiHandlers = mutable.HashMap.empty[Int, ArrayBuffer[CsiHandler]]
  private val escHandlers = mutable.HashMap.empty[Int, () => Unit]
  private val osc = OscParser()
  private val dcs = DcsParser()

  private var state = ParserState.Ground
  private val params = Params()
  private var collect = 0

  /** The character that a combining character would join, if one was just printed. */
  var preceding: CharProperties = CharProperties.None

  params.reset()
  // The second half of a string terminator, ESC \.
  onEsc("\\")(())

  def onCsi(id: String)(handler: CsiHandler): Unit =
    csiHandlers.getOrElseUpdate(identifier(id), ArrayBuffer.empty) += handler

  def onEsc(id: String)(handler: => Unit): Unit = escHandlers(identifier(id)) = () => handler

  def onExecute(code: Int)(handler: => Unit): Unit = executeHandlers(code) = () => handler

  def onOsc(id: Int)(handler: OscHandler): Unit = osc.register(id, handler)

  def onDcs(id: String)(handler: DcsHandler): Unit = dcs.register(identifier(id), handler)

  def reset(): Unit =
    state = ParserState.Ground
    osc.reset()
    dcs.reset()
    clear()
    preceding = CharProperties.None

  private def clear(): Unit =
    params.reset()
    collect = 0

  /** Runs the handlers of a control sequence, the newest first. Unknown sequences are ignored. */
  private def dispatchCsi(code: Int): Unit =
    for handlers <- csiHandlers.get(collect << 8 | code) do handlers.reverseIterator.exists(_(params))

  /** Reads parameter characters from `start` on and returns where they end. */
  private def readParams(data: Array[Int], start: Int, length: Int): Int =
    var position = start
    while position < length && data(position) >= '0' && data(position) <= ';' do
      data(position) match
        case ';'  => params.addParam(0)
        case ':'  => params.addSubParam(-1)
        case code => params.addDigit(code - '0')
      position += 1
    position

  def parse(data: Array[Int], length: Int): Unit =
    val table = TransitionTable.vt500
    var i = 0
    while i < length do
      val code = data(i)
      val transition = table.lookup(state, code)
      var next = table.state(transition)
      var end = i + 1
      table.action(transition) match
        case ParserAction.Print =>
          // Printable characters are handed over in runs.
          while end < length && isPrintable(data(end)) do end += 1
          print(data, i, end)
        case ParserAction.Execute =>
          for handler <- executeHandlers.get(code) do handler()
          preceding = CharProperties.None
        case ParserAction.Ignore | ParserAction.Error =>
        case ParserAction.CsiDispatch =>
          dispatchCsi(code)
          preceding = CharProperties.None
        case ParserAction.Param   => end = readParams(data, i, length)
        case ParserAction.Collect => collect = collect << 8 | code
        case ParserAction.EscDispatch =>
          for handler <- escHandlers.get(collect << 8 | code) do handler()
          preceding = CharProperties.None
        case ParserAction.Clear   => clear()
        case ParserAction.DcsHook => dcs.hook(collect << 8 | code, params)
        case ParserAction.DcsPut =>
          while end < length && !endsDcsRun(data(end)) do end += 1
          dcs.put(data, i, end)
        case ParserAction.DcsUnhook =>
          dcs.unhook(code != Can && code != Sub)
          if code == Esc then next = ParserState.Escape
          clear()
          preceding = CharProperties.None
        case ParserAction.OscStart => osc.start()
        case ParserAction.OscPut =>
          while end < length && !endsOscRun(data(end)) do end += 1
          osc.put(data, i, end)
        case ParserAction.OscEnd =>
          osc.end(code != Can && code != Sub)
          if code == Esc then next = ParserState.Escape
          clear()
          preceding = CharProperties.None
      state = next
      i = end

object EscapeSequenceParser:
  private inline val Can = 0x18
  private inline val Sub = 0x1a
  private inline val Esc = 0x1b

  /** Prefix, intermediates and final byte of a sequence, one byte each. */
  private def identifier(id: String): Int = id.foldLeft(0)((identifier, byte) => identifier << 8 | byte)

  private def isPrintable(code: Int) = code >= 0x20 && (code <= 0x7e || code >= NonAsciiPrintable)

  private def isC1(code: Int) = code >= 0x80 && code < NonAsciiPrintable

  private def endsDcsRun(code: Int) = code == Can || code == Sub || code == Esc || isC1(code)

  private def endsOscRun(code: Int) = code < 0x20 || isC1(code)
