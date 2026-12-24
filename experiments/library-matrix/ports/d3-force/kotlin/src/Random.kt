// The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32.
package force

typealias Random = () -> Double

fun lcg(): Random {
    var s = 1.0
    return {
        s = (1664525.0 * s + 1013904223.0) % 4294967296.0
        s / 4294967296.0
    }
}

fun jiggle(random: Random): Double = (random() - 0.5) * 1e-6

fun mulberry32(seed: Int): Random {
    var state = seed
    return {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val bits = (t xor (t ushr 14)).toDouble()
        (if (bits < 0.0) bits + 4294967296.0 else bits) / 4294967296.0
    }
}
