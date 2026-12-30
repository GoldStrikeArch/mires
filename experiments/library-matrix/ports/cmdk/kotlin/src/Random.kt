/** The generator and the hash of program.mjs. */
fun mulberry32(seed: Int): () -> Double {
    var state = seed
    return {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        (t xor (t ushr 14)).toUInt().toDouble() / 4294967296.0
    }
}

fun mix(hash: Int, value: Int): Int = hash * 31 + value

fun hashString(hash: Int, text: String): Int = text.fold(hash) { mixed, unit -> mix(mixed, unit.code) }
