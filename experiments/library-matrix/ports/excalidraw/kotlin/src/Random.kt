package program

/** mulberry32: a seeded generator of [0, 1). */
class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        val s = state
        var t = (s xor (s ushr 15)) * (1 or s)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val r = t xor (t ushr 14)
        return (if (r < 0) r + 4294967296.0 else r.toDouble()) / 4294967296.0
    }

    fun below(count: Int): Int = (next() * count).toInt()
    fun <T> pick(choices: List<T>): T = choices[below(choices.size)]
    fun isOneIn(count: Int): Boolean = below(count) == 0
}
