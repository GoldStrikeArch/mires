package xterm.input

import xterm.buffer.{Attributes, SavedCursor}
import xterm.parser.Params

/** Setting and resetting modes. */
trait ModeHandlers:
  this: TerminalState & CursorHandlers =>

  /** SM and RM. */
  def changeMode(params: Params, enabled: Boolean): Unit =
    for mode <- params.values do
      mode match
        case 4  => modes.insert = enabled
        case 20 => convertEol = enabled
        case _  =>

  /** DECSET. */
  def setModePrivate(params: Params): Unit =
    for mode <- params.values do
      mode match
        case 1 => modes.applicationCursorKeys = true
        case 2 => for level <- 0 to 3 do charsets.designate(level, None)
        case 6 =>
          modes.origin = true
          setCursor(0, 0)
        case 7    => modes.wraparound = true
        case 9    => mouseProtocol = MouseProtocol.X10
        case 12   => cursorBlink = true
        case 25   => cursorHidden = false
        case 45   => modes.reverseWraparound = true
        case 66   => modes.applicationKeypad = true
        case 1000 => mouseProtocol = MouseProtocol.Vt200
        case 1002 => mouseProtocol = MouseProtocol.Drag
        case 1003 => mouseProtocol = MouseProtocol.Any
        case 1004 => modes.sendFocus = true
        case 1006 => mouseEncoding = MouseEncoding.Sgr
        case 1016 => mouseEncoding = MouseEncoding.SgrPixels
        case 1048 => saveCursor()
        case 47 | 1047 | 1049 =>
          if mode == 1049 then saveCursor()
          if service.buffers.activateAlternate(eraseAttributes) then markScrollRegion()
        case 2004 => modes.bracketedPaste = true
        case 2026 => modes.synchronizedOutput = true
        case _    =>

  /** DECRST. */
  def resetModePrivate(params: Params): Unit =
    for mode <- params.values do
      mode match
        case 1 => modes.applicationCursorKeys = false
        case 6 =>
          modes.origin = false
          setCursor(0, 0)
        case 7                      => modes.wraparound = false
        case 12                     => cursorBlink = false
        case 25                     => cursorHidden = true
        case 45                     => modes.reverseWraparound = false
        case 66                     => modes.applicationKeypad = false
        case 9 | 1000 | 1002 | 1003 => mouseProtocol = MouseProtocol.None
        case 1004                   => modes.sendFocus = false
        case 1006 | 1016            => mouseEncoding = MouseEncoding.Default
        case 1048                   => restoreCursor()
        case 47 | 1047 | 1049 =>
          if service.buffers.activateNormal() then markScrollRegion()
          if mode == 1049 then restoreCursor()
        case 2004 => modes.bracketedPaste = false
        case 2026 => modes.synchronizedOutput = false
        case _    =>

  /** DECSCUSR. */
  def setCursorStyle(params: Params): Unit =
    val style = params(0)
    style match
      case 0     => modes.cursorShape = None
      case 1 | 2 => modes.cursorShape = Some(CursorShape.Block)
      case 3 | 4 => modes.cursorShape = Some(CursorShape.Underline)
      case 5 | 6 => modes.cursorShape = Some(CursorShape.Bar)
      case _     =>
    modes.cursorShapeBlink = style % 2 == 1

  /** DECSTR. */
  def softReset(): Unit =
    cursorHidden = false
    buffer.scrollTop = 0
    buffer.scrollBottom = service.rows - 1
    attributes = Attributes()
    modes = Modes()
    charsets.reset()
    buffer.saved = SavedCursor(y = buffer.ybase)
