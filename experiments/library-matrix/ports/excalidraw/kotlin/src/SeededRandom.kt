package excalidraw

private const val RANGE = 2147483648.0

/**
 * The random generator of roughjs, which the package also takes its nonces from. A seed is never 0,
 * where roughjs would fall back to Math.random.
 */
class SeededRandom(var seed: Int) {
    fun next(): Double {
        seed *= 48271
        return (seed and Int.MAX_VALUE) / RANGE
    }
}

object Nonces {
    private val random = SeededRandom(1)

    fun reseed(seed: Int) {
        random.seed = seed
    }

    /** `randomInteger` of @excalidraw/common: a new seed or version nonce. */
    fun next(): Int = (random.next() * RANGE).toInt()
}
