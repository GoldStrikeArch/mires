package xterm.input

/** Mouse tracking protocols, by the events they report. */
enum MouseProtocol(val label: String):
  case None extends MouseProtocol("NONE")
  case X10 extends MouseProtocol("X10")
  case Vt200 extends MouseProtocol("VT200")
  case Drag extends MouseProtocol("DRAG")
  case Any extends MouseProtocol("ANY")

enum MouseEncoding(val label: String):
  case Default extends MouseEncoding("DEFAULT")
  case Sgr extends MouseEncoding("SGR")
  case SgrPixels extends MouseEncoding("SGR_PIXELS")

enum CursorShape(val label: String):
  case Block extends CursorShape("block")
  case Underline extends CursorShape("underline")
  case Bar extends CursorShape("bar")

/** The modes that DECSTR and RIS reset. */
final class Modes:
  var insert = false
  var applicationCursorKeys = false
  var applicationKeypad = false
  var bracketedPaste = false
  var origin = false
  var reverseWraparound = false
  var sendFocus = false
  var synchronizedOutput = false
  var wraparound = true
  var cursorShape: Option[CursorShape] = None
  var cursorShapeBlink = false
