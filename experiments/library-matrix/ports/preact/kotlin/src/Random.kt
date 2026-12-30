import kotlin.math.floor

/** mulberry32 */
internal class Random(private var state: Int) {
    /** A number from 0 until `max`. */
    fun below(max: Int): Int {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        return floor((t xor (t ushr 14)).toUInt().toDouble() / 4294967296.0 * max).toInt()
    }
}

/** The hash of the UTF-16 code units of `text`, continued from `hash`. */
internal fun hashText(hash: Int, text: String) = text.fold(hash) { value, unit -> value * 31 + unit.code }
