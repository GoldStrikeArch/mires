package xterm.input

import xterm.buffer.BufferOptions

/** Runs the sequences that the parser recognizes. */
final class InputHandler(options: BufferOptions, cols: Int, rows: Int, onReply: String => Unit)
    extends TerminalState(options, cols, rows, onReply),
      Printing,
      CursorHandlers,
      EditingHandlers,
      RenditionHandlers,
      ModeHandlers,
      ReportHandlers:

  registerCsi()
  registerExecute()
  registerEsc()
  registerStrings()

  /** Registers a handler that always handles its sequence. */
  private def onCsi(id: String)(handler: xterm.parser.Params => Unit): Unit = parser.onCsi(id) { params =>
    handler(params)
    true
  }

  private def registerCsi(): Unit =
    onCsi("@")(insertChars)
    onCsi(" @")(scrollLeft)
    onCsi("A")(cursorUp)
    onCsi(" A")(scrollRight)
    onCsi("B")(cursorDown)
    onCsi("C")(cursorForward)
    onCsi("D")(cursorBackward)
    onCsi("E")(cursorNextLine)
    onCsi("F")(cursorPrecedingLine)
    onCsi("G")(cursorCharAbsolute)
    onCsi("H")(cursorPosition)
    onCsi("I")(cursorForwardTab)
    onCsi("J")(eraseInDisplay(_, respectProtect = false))
    onCsi("?J")(eraseInDisplay(_, respectProtect = true))
    onCsi("K")(eraseInLine(_, respectProtect = false))
    onCsi("?K")(eraseInLine(_, respectProtect = true))
    onCsi("L")(insertLines)
    onCsi("M")(deleteLines)
    onCsi("P")(deleteChars)
    onCsi("S")(scrollUp)
    onCsi("T")(scrollDown)
    onCsi("X")(eraseChars)
    onCsi("Z")(cursorBackwardTab)
    onCsi("`")(cursorCharAbsolute)
    onCsi("a")(cursorForward)
    onCsi("b")(repeatPrecedingCharacter)
    onCsi("c")(deviceAttributesPrimary)
    onCsi(">c")(deviceAttributesSecondary)
    onCsi("d")(linePositionAbsolute)
    onCsi("e")(verticalPositionRelative)
    onCsi("f")(cursorPosition)
    onCsi("g")(tabClear)
    onCsi("h")(changeMode(_, enabled = true))
    onCsi("?h")(setModePrivate)
    onCsi("l")(changeMode(_, enabled = false))
    onCsi("?l")(resetModePrivate)
    onCsi("m")(charAttributes)
    onCsi("n")(deviceStatus)
    onCsi("?n")(deviceStatusPrivate)
    onCsi("!p")(_ => softReset())
    onCsi(" q")(setCursorStyle)
    onCsi("r")(setScrollRegion)
    onCsi("s")(_ => saveCursor())
    onCsi("u")(_ => restoreCursor())
    onCsi("'}")(insertColumns)
    onCsi("'~")(deleteColumns)
    onCsi("\"q")(selectProtected)
    onCsi("$p")(requestMode)
    onCsi("?$p")(requestModePrivate)

  private def registerExecute(): Unit =
    parser.onExecute(0x08)(backspace())
    parser.onExecute(0x09)(tab())
    for code <- 0x0a to 0x0c do parser.onExecute(code)(lineFeed())
    parser.onExecute(0x0d)(carriageReturn())
    parser.onExecute(0x0e)(charsets.setLevel(1))
    parser.onExecute(0x0f)(charsets.setLevel(0))
    parser.onExecute(0x84)(index())
    parser.onExecute(0x85)(nextLine())
    parser.onExecute(0x88)(tabSet())

  private def registerEsc(): Unit =
    parser.onEsc("7")(saveCursor())
    parser.onEsc("8")(restoreCursor())
    parser.onEsc("D")(index())
    parser.onEsc("E")(nextLine())
    parser.onEsc("H")(tabSet())
    parser.onEsc("M")(reverseIndex())
    parser.onEsc("=")(modes.applicationKeypad = true)
    parser.onEsc(">")(modes.applicationKeypad = false)
    parser.onEsc("c")(fullReset())
    for (id, level) <- Seq("n" -> 2, "o" -> 3, "|" -> 3, "}" -> 2, "~" -> 1) do
      parser.onEsc(id)(charsets.setLevel(level))
    for id <- Seq("%@", "%G") do
      parser.onEsc(id) {
        charsets.setLevel(0)
        charsets.designate(0, None)
      }
    for
      (finalByte, charset) <- Charset.byFinalByte
      (intermediate, slot) <- InputHandler.CharsetSlots
    do parser.onEsc(s"$intermediate$finalByte")(charsets.designate(slot, charset))
    parser.onEsc("#8")(screenAlignmentPattern())

  private def registerStrings(): Unit =
    parser.onOsc(0) { data =>
      windowTitle = data
      iconName = data
      true
    }
    parser.onOsc(1) { data =>
      iconName = data
      true
    }
    parser.onOsc(2) { data =>
      windowTitle = data
      true
    }
    parser.onOsc(8)(setHyperlink)
    parser.onDcs("$q") { (data, _) =>
      requestStatusString(data)
      true
    }

object InputHandler:
  /** Intermediates that designate a character set, with the slot they designate it to. */
  private val CharsetSlots = Map('(' -> 0, ')' -> 1, '*' -> 2, '+' -> 3, '-' -> 1, '.' -> 2)
