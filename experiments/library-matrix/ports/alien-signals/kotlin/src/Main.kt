// The seeded program of `libraries/alien-signals/reference.mjs`.

external interface Input {
    val seed: Int
    val salt: Int
    val width: Int
    val layers: Int
    val scopes: Int
    val effects: Int
    val steps: Int
    val writes: Int
    val churn: Int
    val detail: Boolean
}

private fun mulberry32(seed: Int): () -> Double {
    var state = seed
    return {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val bits = (t xor (t ushr 14)).toDouble()
        (if (bits < 0) bits + 4294967296.0 else bits) / 4294967296.0
    }
}

private fun mix(hash: Int, value: Int): Int = hash * 31 + value

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Array<Array<Int>> {
    reset()
    val next = mulberry32(input.seed)
    fun int(n: Int): Int = (next() * n).toInt()
    val offset = 16 * input.salt
    fun value(): Int = int(1000) + offset
    val width = input.width
    var computes = 0
    var runs = 0
    var cleanups = 0
    var sink = 0

    val sources = Array(width) { signal(value()) }
    fun write() {
        val source = sources[int(width)]
        source.write(value())
    }
    var layer = Array(width) { sources[it].read }
    for (depth in 0 until input.layers) {
        val below = layer
        layer = Array(width) { i ->
            val a = below[i]
            val b = below[int(width)]
            val c = below[int(width)]
            val kind = int(4)
            computed {
                computes++
                val x = a()
                when (kind) {
                    0 -> if (x and 1 == 1) x + b() else x - c()
                    1 -> x + b() + c()
                    2 -> x and 15
                    else -> x + 1
                }
            }
        }
    }
    val top = layer

    fun watch(nested: Boolean) {
        val a = top[int(width)]
        val b = top[int(width)]
        val c = sources[int(width)].read
        effect {
            runs++
            sink = mix(sink, a() + b())
            if (nested) {
                effect {
                    runs++
                    sink = mix(sink, c())
                    null
                }
            }
            val cleanup = { cleanups++; Unit }
            cleanup
        }
    }
    val effects = input.effects
    fun group(): () -> Unit = effectScope {
        for (i in 0 until effects) watch(i % 4 == 3)
    }

    val scopes = Array(input.scopes) { group() }
    val out = ArrayList<Array<Int>>()
    val writes = input.writes
    val churn = input.churn
    val detail = input.detail
    for (step in 0 until input.steps) {
        startBatch()
        for (i in 0 until writes) write()
        endBatch()
        write()
        if (churn > 0 && scopes.isNotEmpty() && step % churn == churn - 1) {
            val index = int(scopes.size)
            scopes[index]()
            scopes[index] = group()
        }
        if (detail) out.add(arrayOf(sink, computes, runs, cleanups))
    }
    var values = 0
    for (read in top) values = mix(values, read())
    for (dispose in scopes) dispose()
    sources[0].write(value())
    out.add(arrayOf(sink, computes, runs, cleanups, values))
    return out.toTypedArray()
}
