package program

/** The mulberry32 generator. */
class Random(private var state: Int) {
    private fun next(): Double {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = t + (t xor (t ushr 7)) * (61 or t) xor t
        return (t xor (t ushr 14)).toUInt().toDouble() / 4294967296.0
    }

    fun below(limit: Int) = (next() * limit).toInt()

    fun <T> pick(list: List<T>) = list[below(list.size)]
}
