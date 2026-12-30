package xterm.input

import xterm.buffer.{Attributes, BgFlags, ColorBits, FgFlags, UnderlineStyle}
import xterm.parser.Params

/** SGR. */
trait RenditionHandlers:
  this: TerminalState =>

  import RenditionHandlers.applyAt

  def charAttributes(params: Params): Unit =
    val attributes = this.attributes
    var i = 0
    while i < params.length do i += attributes.applyAt(params, i)

object RenditionHandlers:
  private inline val DefaultKeep = ~(ColorBits.ModeMask | ColorBits.RgbMask)
  private inline val PaletteKeep = ~(ColorBits.ModeMask | ColorBits.PaletteMask)

  private def palette16(word: Int, index: Int) = word & PaletteKeep | ColorBits.ModeP16 | index

  /** `mode` is 2 for truecolor and 5 for the palette; anything else leaves the colour alone. */
  private def updateColor(word: Int, mode: Int, c1: Int, c2: Int, c3: Int) = mode match
    case 2 =>
      (word | ColorBits.ModeRgb) & ~ColorBits.RgbMask | (c1 & 0xff) << 16 | (c2 & 0xff) << 8 | c3 & 0xff
    case 5 => word & PaletteKeep | ColorBits.ModeP256 | c1 & 0xff
    case _ => word

  extension (attributes: Attributes)
    private def reset(): Unit =
      attributes.fg = 0
      attributes.bg = 0
      attributes.updateExtended(
        attributes.extended.withUnderlineStyle(UnderlineStyle.None).withUnderlineColor(0))

    private def underline(style: UnderlineStyle): Unit =
      if style == UnderlineStyle.None then attributes.fg &= ~FgFlags.Underline
      else attributes.fg |= FgFlags.Underline
      attributes.updateExtended(attributes.extended.withUnderlineStyle(style))

    /** Reads a colour from `38`, `48` or `58` on, in semicolon or colon form, and returns how many
      * further parameters it took. The colours sit at 3 to 5; position 2 is the colour space, which
      * only the colon form can have.
      */
    private def extractColor(params: Params, position: Int): Int =
      val length = 6
      // One longer, since a sub-parameter can land just past the end.
      val accu = Array(0, 0, -1, 0, 0, 0, 0)
      var colorSpace = 0
      var advance = 0
      var isDone = false
      while !isDone do
        accu(advance + colorSpace) = params(position + advance)
        if params.hasSubParams(position + advance) then
          val subParams = params.subParams(position + advance)
          var i = 0
          while i == 0 || i < subParams.length && i + advance + 1 + colorSpace < length do
            if accu(1) == 5 then colorSpace = 1
            accu(advance + i + 1 + colorSpace) = subParams(i)
            i += 1
          isDone = true
        else if accu(1) == 5 && advance + colorSpace >= 2 || accu(1) == 2 && advance + colorSpace >= 5 then
          isDone = true
        else
          if accu(1) != 0 then colorSpace = 1
          advance += 1
          isDone = advance + position >= params.length || advance + colorSpace >= length

      def updated(word: Int) = updateColor(word, accu(1), accu(3).max(0), accu(4).max(0), accu(5).max(0))
      accu(0) match
        case 38 => attributes.fg = updated(attributes.fg)
        case 48 => attributes.bg = updated(attributes.bg)
        case 58 =>
          attributes.extended = attributes.extended.withUnderlineColor(updated(attributes.extended.underlineColor))
        case _ =>
      advance

    /** Applies the attribute at a position and returns how many parameters it took. */
    private[input] def applyAt(params: Params, position: Int): Int =
      import attributes.{bg, extended, fg}
      var taken = 1
      params(position) match
        case p if p >= 30 && p <= 37   => fg = palette16(fg, p - 30)
        case p if p >= 40 && p <= 47   => bg = palette16(bg, p - 40)
        case p if p >= 90 && p <= 97   => fg = palette16(fg, p - 90 | 8)
        case p if p >= 100 && p <= 107 => bg = palette16(bg, p - 100 | 8)
        case 0                         => attributes.reset()
        case 1                         => fg |= FgFlags.Bold
        case 2                         => bg |= BgFlags.Dim
        case 3                         => bg |= BgFlags.Italic
        case 4 =>
          val style = params.subParams(position).headOption.getOrElse(1)
          attributes.underline(underlineStyles.applyOrElse(style, _ => UnderlineStyle.Single))
        case 5  => fg |= FgFlags.Blink
        case 7  => fg |= FgFlags.Inverse
        case 8  => fg |= FgFlags.Invisible
        case 9  => fg |= FgFlags.Strikethrough
        case 21 => attributes.underline(UnderlineStyle.Double)
        case 22 =>
          fg &= ~FgFlags.Bold
          bg &= ~BgFlags.Dim
        case 23           => bg &= ~BgFlags.Italic
        case 24           => attributes.underline(UnderlineStyle.None)
        case 25           => fg &= ~FgFlags.Blink
        case 27           => fg &= ~FgFlags.Inverse
        case 28           => fg &= ~FgFlags.Invisible
        case 29           => fg &= ~FgFlags.Strikethrough
        case 39           => fg &= DefaultKeep
        case 49           => bg &= DefaultKeep
        case 38 | 48 | 58 => taken += attributes.extractColor(params, position)
        case 53           => bg |= BgFlags.Overline
        case 55           => bg &= ~BgFlags.Overline
        case 59           => attributes.updateExtended(extended.withUnderlineColor(-1))
        case _            =>
      taken

  private val underlineStyles = UnderlineStyle.values.toIndexedSeq
