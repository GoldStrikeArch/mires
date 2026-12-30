package xterm.buffer

// Bit layout of a cell: a content word and two attribute words, plus underline and link data that
// only some cells carry.

object Content:
  inline val CodepointMask = 0x1fffff
  inline val IsCombined = 0x200000
  inline val HasContent = 0x3fffff
  inline val WidthMask = 0xc00000
  inline val WidthShift = 22

object ColorBits:
  inline val PaletteMask = 0xff
  inline val RgbMask = 0xffffff
  inline val ModeMask = 0x3000000
  inline val ModeP16 = 0x1000000
  inline val ModeP256 = 0x2000000
  inline val ModeRgb = 0x3000000

object FgFlags:
  inline val Inverse = 0x4000000
  inline val Bold = 0x8000000
  inline val Underline = 0x10000000
  inline val Blink = 0x20000000
  inline val Invisible = 0x40000000
  inline val Strikethrough = 0x80000000

object BgFlags:
  inline val Italic = 0x4000000
  inline val Dim = 0x8000000
  inline val HasExtended = 0x10000000
  inline val Protected = 0x20000000
  inline val Overline = 0x40000000

enum UnderlineStyle:
  case None, Single, Double, Curly, Dotted, Dashed

  def bits: Int = ordinal << UnderlineStyle.Shift

object UnderlineStyle:
  inline val Mask = 0x1c000000
  inline val Shift = 26

/** Underline style, underline colour and link of a cell. Lines share these objects, so they do not change. */
final class ExtendedAttrs private (bits: Int, val urlId: Int):
  import ExtendedAttrs.ColorMask

  /** The packed word; a linked cell reports a dashed underline. */
  def packed: Int = if urlId == 0 then bits else bits & ~UnderlineStyle.Mask | UnderlineStyle.Dashed.bits

  def underlineColor: Int = bits & ColorMask

  def isEmpty: Boolean = (bits & UnderlineStyle.Mask) == 0 && urlId == 0

  def withUnderlineStyle(style: UnderlineStyle): ExtendedAttrs =
    ExtendedAttrs(bits & ~UnderlineStyle.Mask | style.bits, urlId)

  def withUnderlineColor(color: Int): ExtendedAttrs = ExtendedAttrs(bits & ~ColorMask | color & ColorMask, urlId)

  def withUrlId(urlId: Int): ExtendedAttrs = ExtendedAttrs(bits, urlId)

object ExtendedAttrs:
  private inline val ColorMask = 0x3ffffff

  val Empty: ExtendedAttrs = ExtendedAttrs(0, 0)

class Attributes(var fg: Int = 0, var bg: Int = 0, var extended: ExtendedAttrs = ExtendedAttrs.Empty):
  final def isProtected: Boolean = (bg & BgFlags.Protected) != 0
  final def hasExtended: Boolean = (bg & BgFlags.HasExtended) != 0

  /** Replaces the extended attributes and keeps the flag that announces them in step. */
  final def updateExtended(value: ExtendedAttrs): Unit =
    extended = value
    bg = if value.isEmpty then bg & ~BgFlags.HasExtended else bg | BgFlags.HasExtended

/** A cell outside of a line. */
final class Cell(var content: Int, attributes: Attributes)
    extends Attributes(attributes.fg, attributes.bg, attributes.extended):
  /** Text of a cell whose content word has `Content.IsCombined`. */
  var combined = ""

  def isCombined: Boolean = (content & Content.IsCombined) != 0

object Cell:
  def of(codepoint: Int, attributes: Attributes): Cell = Cell(codepoint | 1 << Content.WidthShift, attributes)

  /** An empty cell of width 1. */
  def empty(attributes: Attributes): Cell = of(0, attributes)
