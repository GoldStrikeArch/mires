package input

import buffer.Attributes
import buffer.BgFlags
import buffer.ColorBits
import buffer.FgFlags
import buffer.UnderlineStyle
import parser.Params

// SGR.

private const val DEFAULT_MASK = (ColorBits.MODE_MASK or ColorBits.RGB_MASK).inv()
private const val PALETTE_KEEP = (ColorBits.MODE_MASK or ColorBits.PALETTE_MASK).inv()

private fun palette16(word: Int, index: Int) = word and PALETTE_KEEP or ColorBits.MODE_P16 or index

/** [mode] is 2 for truecolor and 5 for the palette; anything else leaves the colour alone. */
private fun updateColor(word: Int, mode: Int, c1: Int, c2: Int, c3: Int) = when (mode) {
    2 -> (word or ColorBits.MODE_RGB and ColorBits.RGB_MASK.inv()) or
        ((c1 and 0xff) shl 16) or ((c2 and 0xff) shl 8) or (c3 and 0xff)
    5 -> word and PALETTE_KEEP or ColorBits.MODE_P256 or (c1 and 0xff)
    else -> word
}

private fun Attributes.reset() {
    fg = 0
    bg = 0
    updateExtended(extended.withUnderlineStyle(UnderlineStyle.NONE).withUnderlineColor(0))
}

private fun Attributes.underline(style: UnderlineStyle) {
    fg = if (style == UnderlineStyle.NONE) fg and FgFlags.UNDERLINE.inv() else fg or FgFlags.UNDERLINE
    updateExtended(extended.withUnderlineStyle(style))
}

/**
 * Reads a colour from `38`, `48` or `58` on, in semicolon or colon form, and returns how many further
 * parameters it took. The colours sit at 3 to 5; position 2 is the colour space, which only the colon
 * form can have.
 */
private fun Attributes.extractColor(params: Params, position: Int): Int {
    val length = 6
    // One longer, since a sub-parameter can land just past the end.
    val accu = intArrayOf(0, 0, -1, 0, 0, 0, 0)
    var colorSpace = 0
    var advance = 0
    do {
        accu[advance + colorSpace] = params[position + advance]
        if (params.hasSubParams(position + advance)) {
            val subParams = params.subParams(position + advance)
            var i = 0
            do {
                if (accu[1] == 5) colorSpace = 1
                accu[advance + i + 1 + colorSpace] = subParams[i]
                i++
            } while (i < subParams.size && i + advance + 1 + colorSpace < length)
            break
        }
        if (accu[1] == 5 && advance + colorSpace >= 2 || accu[1] == 2 && advance + colorSpace >= 5) break
        if (accu[1] != 0) colorSpace = 1
        advance++
    } while (advance + position < params.length && advance + colorSpace < length)

    val c1 = maxOf(accu[3], 0)
    val c2 = maxOf(accu[4], 0)
    val c3 = maxOf(accu[5], 0)
    when (accu[0]) {
        38 -> fg = updateColor(fg, accu[1], c1, c2, c3)
        48 -> bg = updateColor(bg, accu[1], c1, c2, c3)
        58 -> extended = extended.withUnderlineColor(updateColor(extended.underlineColor, accu[1], c1, c2, c3))
    }
    return advance
}

fun InputHandler.charAttributes(params: Params): Boolean {
    val attributes = attributes
    if (params.length == 1 && params[0] == 0) {
        attributes.reset()
        return true
    }
    var i = 0
    while (i < params.length) {
        i += attributes.apply(params, i)
    }
    return true
}

/** Applies the attribute at a position and returns how many parameters it took. */
private fun Attributes.apply(params: Params, position: Int): Int {
    when (val p = params[position]) {
        in 30..37 -> fg = palette16(fg, p - 30)
        in 40..47 -> bg = palette16(bg, p - 40)
        in 90..97 -> fg = palette16(fg, p - 90 or 8)
        in 100..107 -> bg = palette16(bg, p - 100 or 8)
        0 -> reset()
        1 -> fg = fg or FgFlags.BOLD
        2 -> bg = bg or BgFlags.DIM
        3 -> bg = bg or BgFlags.ITALIC
        4 -> {
            val style = if (params.hasSubParams(position)) params.subParams(position)[0] else 1
            underline(UnderlineStyle.entries.getOrElse(style) { UnderlineStyle.SINGLE })
        }
        5 -> fg = fg or FgFlags.BLINK
        7 -> fg = fg or FgFlags.INVERSE
        8 -> fg = fg or FgFlags.INVISIBLE
        9 -> fg = fg or FgFlags.STRIKETHROUGH
        21 -> underline(UnderlineStyle.DOUBLE)
        22 -> {
            fg = fg and FgFlags.BOLD.inv()
            bg = bg and BgFlags.DIM.inv()
        }
        23 -> bg = bg and BgFlags.ITALIC.inv()
        24 -> underline(UnderlineStyle.NONE)
        25 -> fg = fg and FgFlags.BLINK.inv()
        27 -> fg = fg and FgFlags.INVERSE.inv()
        28 -> fg = fg and FgFlags.INVISIBLE.inv()
        29 -> fg = fg and FgFlags.STRIKETHROUGH.inv()
        39 -> fg = fg and DEFAULT_MASK
        49 -> bg = bg and DEFAULT_MASK
        38, 48, 58 -> return 1 + extractColor(params, position)
        53 -> bg = bg or BgFlags.OVERLINE
        55 -> bg = bg and BgFlags.OVERLINE.inv()
        59 -> updateExtended(extended.withUnderlineColor(-1))
    }
    return 1
}
