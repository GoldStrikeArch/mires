// The seeded program of libraries/immutable/reference.mjs. The input is read in place through an
// external interface, and `run` is a native ES module export through @JsExport.

import immutable.ImmutableList
import immutable.ImmutableMap
import immutable.KeyType
import immutable.NumberKey
import immutable.TextKey

external interface Input {
    val seed: Int
    val salt: Int
    val keyStyle: String
    val stride: Int
    val keys: Int
    val mapOps: Int
    val listOps: Int
    val keep: Int
    val detail: Boolean
}

private class Random(private var state: Int) {
    /** mulberry32 */
    fun next(): Double {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        t = t xor (t ushr 14)
        return (if (t < 0) t + 4294967296.0 else t.toDouble()) / 4294967296.0
    }

    fun int(n: Int): Int = (next() * n).toInt()
}

private fun mix(hash: Int, value: Int): Int = hash * 31 + value

private fun textHash(text: String): Int {
    var hash = 0
    for (i in 0 until text.length) hash = mix(hash, text[i].code)
    return hash
}

private fun <K> runMap(input: Input, keys: KeyType<K>, key: (Int) -> K, keyHash: (K) -> Int, random: Random, out: ArrayList<Array<Int>>) {
    fun randomKey(): K = key(random.int(input.keys))
    var map = ImmutableMap(keys)
    val versions = ArrayList<ImmutableMap<K>>()
    var found = 0
    for (i in 0 until input.mapOps) {
        val r = random.next()
        if (r < 0.6) map = map.set(randomKey(), i)
        else if (r < 0.8) map = map.remove(randomKey())
        else if (r < 0.95) found = mix(found, map.get(randomKey(), -1))
        else if (r < 0.99) map = map.update(randomKey(), 0) { value -> value + 1 }
        else map = map.withMutations { draft ->
            for (j in 0 until 32) {
                if (j % 4 == 3) draft.remove(randomKey()) else draft.set(randomKey(), i + j)
            }
        }
        if (input.keep > 0 && i % input.keep == 0) versions.add(map)
        if (input.detail) out.add(arrayOf(map.size, found))
    }
    versions.add(map)
    for (version in versions) {
        var hits = 0
        for (j in 0 until 16) if (version.has(randomKey())) hits++
        out.add(arrayOf(version.size, hits))
    }
    var order = 0
    map.forEach { value, k -> order = mix(mix(order, keyHash(k)), value) }
    out.add(arrayOf(map.size, found, order))
}

private fun runList(input: Input, random: Random, out: ArrayList<Array<Int>>) {
    val salt = input.salt
    var list = ImmutableList()
    val versions = ArrayList<ImmutableList>()
    var found = 0
    for (i in 0 until input.listOps) {
        val r = random.next()
        if (r < 0.5) list = list.push(i + salt)
        else if (r < 0.75) {
            if (list.size > 0) list = list.set(random.int(list.size), i - salt)
        } else if (r < 0.9) found = mix(found, if (list.size > 0) list.get(random.int(list.size), -1) else -1)
        else if (r < 0.94) list = list.pop()
        else if (r < 0.97) list = list.unshift(-i - salt)
        else if (r < 0.99) list = list.shift()
        else if (r < 0.995) list = list.slice(random.int(3), list.size - random.int(3))
        else list = list.withMutations { draft -> for (j in 0 until 32) draft.push(i + j) }
        if (input.keep > 0 && i % input.keep == 0) versions.add(list)
        if (input.detail) out.add(arrayOf(list.size, found))
    }
    versions.add(list)
    for (version in versions) {
        var sample = 0
        for (j in 0 until 16) sample = mix(sample, if (version.size > 0) version.get(random.int(version.size), -1) else -1)
        out.add(arrayOf(version.size, sample))
    }
    var order = 0
    list.forEach { value -> order = mix(order, value) }
    out.add(arrayOf(list.size, found, order))
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Array<Array<Int>> {
    val random = Random(input.seed)
    val out = ArrayList<Array<Int>>()
    val salt = input.salt
    when (input.keyStyle) {
        "int" -> {
            val stride = input.stride
            runMap(input, NumberKey, { n -> n * stride + salt }, { k -> k }, random, out)
        }
        "collide" -> {
            // Every key has the same length and the same hash: "Aa" and "BB" hash alike.
            val key = { n: Int ->
                var text = "s$salt-"
                for (bit in 0 until 8) text += if ((n shr bit) and 1 != 0) "BB" else "Aa"
                text
            }
            runMap(input, TextKey, key, ::textHash, random, out)
        }
        else -> runMap(input, TextKey, { n -> "k" + (n.toLong() + salt.toLong()) }, ::textHash, random, out)
    }
    runList(input, random, out)
    return out.toTypedArray()
}
