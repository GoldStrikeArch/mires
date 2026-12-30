package input

/** Mouse tracking protocols, by the events they report. */
enum class MouseProtocol { NONE, X10, VT200, DRAG, ANY }

enum class MouseEncoding { DEFAULT, SGR, SGR_PIXELS }

enum class CursorShape { BLOCK, UNDERLINE, BAR }

/** The modes that DECSTR and RIS reset. */
class Modes {
    var insert = false
    var applicationCursorKeys = false
    var applicationKeypad = false
    var bracketedPaste = false
    var origin = false
    var reverseWraparound = false
    var sendFocus = false
    var synchronizedOutput = false
    var wraparound = true
    var cursorShape: CursorShape? = null
    var cursorShapeBlink = false
}
