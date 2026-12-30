package xterm.parser

import ParserAction.*
import ParserState.*

enum ParserState:
  case Ground, Escape, EscapeIntermediate, CsiEntry, CsiParam, CsiIntermediate, CsiIgnore, SosPmApcString,
    OscString, DcsEntry, DcsParam, DcsIgnore, DcsIntermediate, DcsPassthrough

enum ParserAction:
  case Ignore, Error, Print, Execute, OscStart, OscPut, OscEnd, CsiDispatch, Param, Collect, EscDispatch, Clear,
    DcsHook, DcsPut, DcsUnhook

/** One entry per state and character: the action in the upper four bits, the next state below. */
final class TransitionTable private (length: Int, action: ParserAction, next: ParserState):
  private val table = Array.fill(length)(entry(action, next))
  private val states = ParserState.values
  private val actions = ParserAction.values

  private def entry(action: ParserAction, next: ParserState) = action.ordinal << 4 | next.ordinal

  private def add(code: Int, state: ParserState, action: ParserAction, next: ParserState): Unit =
    table(state.ordinal << 8 | code) = entry(action, next)

  private def addAll(codes: Iterable[Int], state: ParserState, action: ParserAction, next: ParserState): Unit =
    for code <- codes do add(code, state, action, next)

  def lookup(state: ParserState, code: Int): Int =
    table(state.ordinal << 8 | code.min(TransitionTable.NonAsciiPrintable))

  def action(transition: Int): ParserAction = actions(transition >> 4)

  def state(transition: Int): ParserState = states(transition & 15)

object TransitionTable:
  /** Stands for every printable character outside of ASCII. */
  inline val NonAsciiPrintable = 0xa0

  /** The transition table, after https://vt100.net/emu/dec_ansi_parser */
  val vt500: TransitionTable =
    val printables = 0x20 until 0x7f
    val digits = 0x30 until 0x3c
    val prefixes = 0x3c to 0x3f
    val intermediates = 0x20 until 0x30
    val finals = 0x40 until 0x7f
    val executables = (0x00 until 0x18) ++ Seq(0x19) ++ (0x1c until 0x20)

    val table = TransitionTable(4095, Error, Ground)
    table.addAll(printables, Ground, Print, Ground)
    for state <- ParserState.values do
      table.addAll(Seq(0x18, 0x1a, 0x99, 0x9a), state, Execute, Ground)
      table.addAll(0x80 until 0x90, state, Execute, Ground)
      table.addAll(0x90 until 0x98, state, Execute, Ground)
      table.add(0x9c, state, Ignore, Ground)
      table.add(0x1b, state, Clear, Escape)
      table.add(0x9d, state, OscStart, OscString)
      table.addAll(Seq(0x98, 0x9e, 0x9f), state, Ignore, SosPmApcString)
      table.add(0x9b, state, Clear, CsiEntry)
      table.add(0x90, state, Clear, DcsEntry)
    // Executables and DEL.
    table.addAll(executables, Ground, Execute, Ground)
    table.addAll(executables, Escape, Execute, Escape)
    table.add(0x7f, Escape, Ignore, Escape)
    table.addAll(executables, OscString, Ignore, OscString)
    table.addAll(executables, CsiEntry, Execute, CsiEntry)
    table.add(0x7f, CsiEntry, Ignore, CsiEntry)
    table.addAll(executables, CsiParam, Execute, CsiParam)
    table.add(0x7f, CsiParam, Ignore, CsiParam)
    table.addAll(executables, CsiIgnore, Execute, CsiIgnore)
    table.addAll(executables, CsiIntermediate, Execute, CsiIntermediate)
    table.add(0x7f, CsiIntermediate, Ignore, CsiIntermediate)
    table.addAll(executables, EscapeIntermediate, Execute, EscapeIntermediate)
    table.add(0x7f, EscapeIntermediate, Ignore, EscapeIntermediate)
    // OSC.
    table.add(0x5d, Escape, OscStart, OscString)
    table.addAll(printables, OscString, OscPut, OscString)
    table.add(0x7f, OscString, OscPut, OscString)
    table.addAll(Seq(0x9c, 0x1b, 0x18, 0x1a, 0x07), OscString, OscEnd, Ground)
    table.addAll(0x1c until 0x20, OscString, Ignore, OscString)
    // SOS, PM and APC do nothing.
    table.addAll(Seq(0x58, 0x5e, 0x5f), Escape, Ignore, SosPmApcString)
    table.addAll(printables, SosPmApcString, Ignore, SosPmApcString)
    table.addAll(executables, SosPmApcString, Ignore, SosPmApcString)
    table.add(0x9c, SosPmApcString, Ignore, Ground)
    table.add(0x7f, SosPmApcString, Ignore, SosPmApcString)
    // CSI.
    table.add(0x5b, Escape, Clear, CsiEntry)
    table.addAll(finals, CsiEntry, CsiDispatch, Ground)
    table.addAll(digits, CsiEntry, Param, CsiParam)
    table.addAll(prefixes, CsiEntry, Collect, CsiParam)
    table.addAll(digits, CsiParam, Param, CsiParam)
    table.addAll(finals, CsiParam, CsiDispatch, Ground)
    table.addAll(prefixes, CsiParam, Ignore, CsiIgnore)
    table.addAll(0x20 until 0x40, CsiIgnore, Ignore, CsiIgnore)
    table.add(0x7f, CsiIgnore, Ignore, CsiIgnore)
    table.addAll(finals, CsiIgnore, Ignore, Ground)
    table.addAll(intermediates, CsiEntry, Collect, CsiIntermediate)
    table.addAll(intermediates, CsiIntermediate, Collect, CsiIntermediate)
    table.addAll(0x30 until 0x40, CsiIntermediate, Ignore, CsiIgnore)
    table.addAll(finals, CsiIntermediate, CsiDispatch, Ground)
    table.addAll(intermediates, CsiParam, Collect, CsiIntermediate)
    // ESC.
    table.addAll(intermediates, Escape, Collect, EscapeIntermediate)
    table.addAll(intermediates, EscapeIntermediate, Collect, EscapeIntermediate)
    table.addAll(0x30 until 0x7f, EscapeIntermediate, EscDispatch, Ground)
    table.addAll(0x30 until 0x50, Escape, EscDispatch, Ground)
    table.addAll(0x51 until 0x58, Escape, EscDispatch, Ground)
    table.addAll(Seq(0x59, 0x5a, 0x5c), Escape, EscDispatch, Ground)
    table.addAll(0x60 until 0x7f, Escape, EscDispatch, Ground)
    // DCS.
    table.add(0x50, Escape, Clear, DcsEntry)
    table.addAll(executables, DcsEntry, Ignore, DcsEntry)
    table.add(0x7f, DcsEntry, Ignore, DcsEntry)
    table.addAll(0x1c until 0x20, DcsEntry, Ignore, DcsEntry)
    table.addAll(intermediates, DcsEntry, Collect, DcsIntermediate)
    table.addAll(digits, DcsEntry, Param, DcsParam)
    table.addAll(prefixes, DcsEntry, Collect, DcsParam)
    table.addAll(executables, DcsIgnore, Ignore, DcsIgnore)
    table.addAll(0x20 until 0x80, DcsIgnore, Ignore, DcsIgnore)
    table.addAll(0x1c until 0x20, DcsIgnore, Ignore, DcsIgnore)
    table.addAll(executables, DcsParam, Ignore, DcsParam)
    table.add(0x7f, DcsParam, Ignore, DcsParam)
    table.addAll(0x1c until 0x20, DcsParam, Ignore, DcsParam)
    table.addAll(digits, DcsParam, Param, DcsParam)
    table.addAll(prefixes, DcsParam, Ignore, DcsIgnore)
    table.addAll(intermediates, DcsParam, Collect, DcsIntermediate)
    table.addAll(executables, DcsIntermediate, Ignore, DcsIntermediate)
    table.add(0x7f, DcsIntermediate, Ignore, DcsIntermediate)
    table.addAll(0x1c until 0x20, DcsIntermediate, Ignore, DcsIntermediate)
    table.addAll(intermediates, DcsIntermediate, Collect, DcsIntermediate)
    table.addAll(0x30 until 0x40, DcsIntermediate, Ignore, DcsIgnore)
    table.addAll(finals, DcsIntermediate, DcsHook, DcsPassthrough)
    table.addAll(finals, DcsParam, DcsHook, DcsPassthrough)
    table.addAll(finals, DcsEntry, DcsHook, DcsPassthrough)
    table.addAll(executables, DcsPassthrough, DcsPut, DcsPassthrough)
    table.addAll(printables, DcsPassthrough, DcsPut, DcsPassthrough)
    table.add(0x7f, DcsPassthrough, Ignore, DcsPassthrough)
    table.addAll(Seq(0x1b, 0x9c, 0x18, 0x1a), DcsPassthrough, DcsUnhook, Ground)
    // Printable characters outside of ASCII.
    table.add(NonAsciiPrintable, Ground, Print, Ground)
    table.add(NonAsciiPrintable, OscString, OscPut, OscString)
    table.add(NonAsciiPrintable, CsiIgnore, Ignore, CsiIgnore)
    table.add(NonAsciiPrintable, DcsIgnore, Ignore, DcsIgnore)
    table.add(NonAsciiPrintable, DcsPassthrough, DcsPut, DcsPassthrough)
    table
