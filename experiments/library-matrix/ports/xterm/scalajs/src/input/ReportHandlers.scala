package xterm.input

import xterm.parser.Params

/** Links and answers to queries. */
trait ReportHandlers:
  this: TerminalState =>

  import ReportHandlers.*

  def deviceAttributesPrimary(params: Params): Unit = if params(0) == 0 then onReply(s"$Csi?1;2c")

  def deviceAttributesSecondary(params: Params): Unit = if params(0) == 0 then onReply(s"$Csi>0;276;0c")

  def deviceStatus(params: Params): Unit = params(0) match
    case 5 => onReply(s"${Csi}0n")
    case 6 => onReply(s"$Csi${buffer.y + 1};${buffer.x + 1}R")
    case _ =>

  def deviceStatusPrivate(params: Params): Unit =
    if params(0) == 6 then onReply(s"$Csi?${buffer.y + 1};${buffer.x + 1}R")

  def requestMode(params: Params): Unit =
    val mode = params(0)
    val state = mode match
      case 2  => ModeState.PermanentlyReset
      case 4  => ModeState.of(modes.insert)
      case 12 => ModeState.PermanentlySet
      case 20 => ModeState.of(convertEol)
      case _  => ModeState.NotRecognized
    onReply(s"$Csi$mode;${state.ordinal}$$y")

  def requestModePrivate(params: Params): Unit =
    val mode = params(0)
    val state = mode match
      case 1                => ModeState.of(modes.applicationCursorKeys)
      case 6                => ModeState.of(modes.origin)
      case 7                => ModeState.of(modes.wraparound)
      case 8                => ModeState.PermanentlySet
      case 9                => ModeState.of(mouseProtocol == MouseProtocol.X10)
      case 12               => ModeState.of(cursorBlink)
      case 25               => ModeState.of(!cursorHidden)
      case 45               => ModeState.of(modes.reverseWraparound)
      case 66               => ModeState.of(modes.applicationKeypad)
      case 67 | 1005 | 1015 => ModeState.PermanentlyReset
      case 1000             => ModeState.of(mouseProtocol == MouseProtocol.Vt200)
      case 1002             => ModeState.of(mouseProtocol == MouseProtocol.Drag)
      case 1003             => ModeState.of(mouseProtocol == MouseProtocol.Any)
      case 1004             => ModeState.of(modes.sendFocus)
      case 1006             => ModeState.of(mouseEncoding == MouseEncoding.Sgr)
      case 1016             => ModeState.of(mouseEncoding == MouseEncoding.SgrPixels)
      case 1048             => ModeState.Set
      case 47 | 1047 | 1049 => ModeState.of(service.buffers.isAlternate)
      case 2004             => ModeState.of(modes.bracketedPaste)
      case 2026             => ModeState.of(modes.synchronizedOutput)
      case _                => ModeState.NotRecognized
    onReply(s"$Csi?$mode;${state.ordinal}$$y")

  /** DECRQSS. */
  def requestStatusString(request: String): Unit =
    val status = request match
      case "\"q" => s"P1$$r${if attributes.isProtected then 1 else 0}\"q"
      case "\"p" => "P1$r61;1\"p"
      case "r"   => s"P1$$r${buffer.scrollTop + 1};${buffer.scrollBottom + 1}r"
      case "m"   => "P1$r0m"
      // The style option is a block, 2, or 1 if it blinks.
      case " q" => s"P1$$r${if cursorBlink then 1 else 2} q"
      case _    => "P0$r"
    onReply(s"$Esc$status$Esc\\")

  /** OSC 8: `params;uri` opens a link and `;` closes it. */
  def setHyperlink(data: String): Boolean =
    data.indexOf(';') match
      case -1 => true
      case separator =>
        val params = data.take(separator).trim
        val uri = data.drop(separator + 1)
        if uri.nonEmpty then openHyperlink(params, uri)
        else if params.isEmpty then closeHyperlink()
        uri.nonEmpty || params.isEmpty

  private def openHyperlink(params: String, uri: String): Unit =
    if attributes.extended.urlId != 0 then closeHyperlink()
    val id = params.split(':').find(_.startsWith("id=")).map(_.stripPrefix("id=")).filter(_.nonEmpty)
    val urlId = links.register(buffer.markers, id, uri, buffer.row)
    attributes.updateExtended(attributes.extended.withUrlId(urlId))

  private def closeHyperlink(): Unit = attributes.updateExtended(attributes.extended.withUrlId(0))

object ReportHandlers:
  private val Esc = "\u001b"
  private val Csi = "\u001b["

  /** What DECRQM answers for a mode. */
  private enum ModeState:
    case NotRecognized, Set, Reset, PermanentlySet, PermanentlyReset

  private object ModeState:
    def of(value: Boolean): ModeState = if value then Set else Reset
