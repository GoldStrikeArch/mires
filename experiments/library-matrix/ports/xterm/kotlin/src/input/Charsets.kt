package input

// National and line-drawing character sets, and the four slots a terminal designates them to.

/** A character set by the characters it replaces. */
class Charset(pairs: String) {
    private val replacements = pairs.chunked(2).associate { it[0].code to it[1].code }

    fun translate(code: Int) = replacements[code] ?: code
}

private val lineDrawing = Charset("`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·")
private val british = Charset("#£")
private val dutch = Charset("#£@¾[i\\½]|{¨|f}¼~´")
private val finnish = Charset("[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
private val french = Charset("#£@à[°\\ç]§{é|ù}è~¨")
private val frenchCanadian = Charset("@à[â\\ç]ê^î`ô{é|ù}è~û")
private val german = Charset("@§[Ä\\Ö]Ü{ä|ö}ü~ß")
private val italian = Charset("#£@§[°\\ç]é`ù{à|ò}è~ì")
private val norwegianDanish = Charset("@Ä[Æ\\Ø]Å^Ü`ä{æ|ø}å~ü")
private val spanish = Charset("#£@§[¡\\Ñ]¿{°|ñ}ç")
private val swedish = Charset("@É[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
private val swiss = Charset("#ù@à[é\\ç]ê^î_è`ô{ä|ö}ü~û")

/** By the final byte of a designation. US ASCII has no table. */
val CHARSETS: Map<Char, Charset?> = mapOf(
    '0' to lineDrawing,
    'A' to british,
    '4' to dutch,
    '5' to finnish,
    'C' to finnish,
    'R' to french,
    'Q' to frenchCanadian,
    'K' to german,
    'Y' to italian,
    '6' to norwegianDanish,
    'E' to norwegianDanish,
    'Z' to spanish,
    '7' to swedish,
    'H' to swedish,
    '=' to swiss,
    'B' to null,
)

/** The designated sets G0 to G3 and the one in use. */
class CharsetService {
    var charset: Charset? = null
    private var level = 0
    private val charsets = arrayOfNulls<Charset>(4)

    fun reset() {
        charset = null
        level = 0
        charsets.fill(null)
    }

    fun setLevel(level: Int) {
        this.level = level
        charset = charsets[level]
    }

    fun designate(level: Int, value: Charset?) {
        charsets[level] = value
        if (this.level == level) charset = value
    }
}
