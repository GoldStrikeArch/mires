package buffer

/** Bit layout of a cell: a content word and two attribute words, plus underline and link data that only some cells carry. */
object Content {
    const val CODEPOINT_MASK = 0x1fffff
    const val IS_COMBINED = 0x200000
    const val HAS_CONTENT = 0x3fffff
    const val WIDTH_MASK = 0xc00000
    const val WIDTH_SHIFT = 22
}

object ColorBits {
    const val PALETTE_MASK = 0xff
    const val RGB_MASK = 0xffffff
    const val MODE_MASK = 0x3000000
    const val MODE_P16 = 0x1000000
    const val MODE_P256 = 0x2000000
    const val MODE_RGB = 0x3000000
}

object FgFlags {
    const val INVERSE = 0x4000000
    const val BOLD = 0x8000000
    const val UNDERLINE = 0x10000000
    const val BLINK = 0x20000000
    const val INVISIBLE = 0x40000000
    const val STRIKETHROUGH = 1 shl 31
}

object BgFlags {
    const val ITALIC = 0x4000000
    const val DIM = 0x8000000
    const val HAS_EXTENDED = 0x10000000
    const val PROTECTED = 0x20000000
    const val OVERLINE = 0x40000000
}

enum class UnderlineStyle {
    NONE, SINGLE, DOUBLE, CURLY, DOTTED, DASHED;

    val bits get() = ordinal shl SHIFT

    companion object {
        const val MASK = 0x1c000000
        const val SHIFT = 26
    }
}

private const val COLOR_MASK = ColorBits.MODE_MASK or ColorBits.RGB_MASK

/** Underline style, underline colour and link of a cell. Lines share these objects, so they do not change. */
class ExtendedAttrs(private val bits: Int = 0, val urlId: Int = 0) {
    /** The packed word; a linked cell reports a dashed underline. */
    val packed: Int
        get() = if (urlId == 0) bits else bits and UnderlineStyle.MASK.inv() or UnderlineStyle.DASHED.bits

    val underlineColor get() = bits and COLOR_MASK

    val isEmpty get() = bits and UnderlineStyle.MASK == 0 && urlId == 0

    fun withUnderlineStyle(style: UnderlineStyle) =
        ExtendedAttrs(bits and UnderlineStyle.MASK.inv() or style.bits, urlId)

    fun withUnderlineColor(color: Int) = ExtendedAttrs(bits and COLOR_MASK.inv() or (color and COLOR_MASK), urlId)

    fun withUrlId(urlId: Int) = ExtendedAttrs(bits, urlId)

    companion object {
        val NONE = ExtendedAttrs()
    }
}

open class Attributes(var fg: Int = 0, var bg: Int = 0, var extended: ExtendedAttrs = ExtendedAttrs.NONE) {
    val isProtected get() = bg and BgFlags.PROTECTED != 0
    val hasExtended get() = bg and BgFlags.HAS_EXTENDED != 0

    /** Replaces the extended attributes and keeps the flag that announces them in step. */
    fun updateExtended(value: ExtendedAttrs) {
        extended = value
        bg = if (value.isEmpty) bg and BgFlags.HAS_EXTENDED.inv() else bg or BgFlags.HAS_EXTENDED
    }
}

/** A cell outside of a line. */
class Cell(var content: Int, attributes: Attributes) : Attributes(attributes.fg, attributes.bg, attributes.extended) {
    /** Text of a cell whose content word has [Content.IS_COMBINED]. */
    var combined = ""

    val isCombined get() = content and Content.IS_COMBINED != 0

    companion object {
        fun of(codepoint: Int, attributes: Attributes) = Cell(codepoint or (1 shl Content.WIDTH_SHIFT), attributes)

        /** An empty cell of width 1. */
        fun empty(attributes: Attributes) = of(0, attributes)
    }
}
