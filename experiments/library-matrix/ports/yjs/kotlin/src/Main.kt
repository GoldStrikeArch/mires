// Entry of the Kotlin/JS port: the seeded program of libraries/yjs/reference.mjs. The input is read
// in place through an external interface. `run` is a native ES module export through @JsExport.

import kotlin.math.floor
import yjs.ArrayValue
import yjs.BoolValue
import yjs.Doc
import yjs.NullValue
import yjs.NumberValue
import yjs.ObjectValue
import yjs.Scratch
import yjs.StringValue
import yjs.Value
import yjs.YArray
import yjs.YMap
import yjs.YText
import yjs.applyUpdate
import yjs.encodeStateAsUpdate
import yjs.encodeStateVector
import yjs.transact

external interface Input {
    val seed: Int
    val salt: Int
    val peers: Int
    val edits: Int
    val syncEvery: Int
    val keys: Int
    val detail: Boolean
}

/** mulberry32: a seeded generator of [0, 1). */
private class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        val s = state
        var t = (s xor (s ushr 15)) * (1 or s)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val r = t xor (t ushr 14)
        // the unsigned reading of r
        return (if (r < 0) r + 4294967296.0 else r.toDouble()) / 4294967296.0
    }

    fun below(n: Int): Int = floor(next() * n).toInt()
}

private fun hashBytes(initial: Int, bytes: ByteArray): Int {
    var h = initial
    for (i in 0 until bytes.size) h = h * 31 + (bytes[i].toInt() and 0xff)
    return h
}

private fun hashString(initial: Int, s: String): Int {
    var h = initial
    for (i in 0 until s.length) h = h * 31 + s[i].code
    return h
}

private const val LETTERS = "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"
private const val REMOTE = "remote"

private class LogEntry(val from: Int, val update: ByteArray)

private class Peer(val doc: Doc, val text: YText, val map: YMap, val list: YArray) {
    var cursor = 0
    var seen = 0
}

/** What the program reads from a document. */
private class Contents(
    val text: String,
    val map: List<Pair<String, Value?>>,
    val list: List<Array<Value?>>,
    val structs: Int,
)

private class Program(private val input: Input) {
    private val random = Mulberry32(input.seed)
    private val content = Mulberry32(input.seed + input.salt)
    private val keys = input.keys
    private val scratch = Scratch()
    private val log = ArrayList<LogEntry>()

    private fun word(length: Int): String {
        var s = ""
        for (i in 0 until length) s += LETTERS[content.below(LETTERS.length)]
        return s
    }

    private fun value(): Value = when (random.below(6)) {
        0 -> NumberValue((content.below(200) - 100).toDouble())
        1 -> NumberValue((content.below(1000000) * 1000).toDouble())
        2 -> NumberValue(content.below(64) / 8.0 + 0.125)
        3 -> NumberValue(content.below(1000) / 7.0 + 0.1)
        4 -> BoolValue(content.below(2) == 1)
        else -> StringValue(word(3 + random.below(6)))
    }

    private fun open(clientID: Int): Peer {
        val doc = Doc(clientID, scratch)
        doc.on("update") { update, origin -> if (origin != REMOTE) log.add(LogEntry(clientID, update!!)) }
        return Peer(doc, doc.getText("text"), doc.getMap("map"), doc.getArray("list"))
    }

    private fun sync(peer: Peer) {
        while (peer.seen < log.size) {
            val entry = log[peer.seen]
            if (entry.from != peer.doc.clientID) applyUpdate(peer.doc, entry.update, REMOTE)
            peer.seen++
        }
    }

    private fun edit(peer: Peer) {
        val text = peer.text
        val map = peer.map
        val list = peer.list
        val op = random.below(100)
        if (op < 50) {
            // Typing at a cursor that sometimes jumps.
            if (random.below(12) == 0 || peer.cursor > text.length) peer.cursor = random.below(text.length + 1)
            val typed = word(1 + (if (random.below(10) == 0) random.below(40) else random.below(3)))
            text.insert(peer.cursor, typed)
            peer.cursor += typed.length
        } else if (op < 62) {
            val wanted = 1 + (if (random.below(8) == 0) random.below(30) else random.below(3))
            val length = if (text.length < wanted) text.length else wanted
            if (length > 0) {
                val at = random.below(text.length - length + 1)
                text.delete(at, length)
                peer.cursor = at
            }
        } else if (op < 72) {
            val key = "key" + random.below(keys)
            map[key] = value()
        } else if (op < 75) {
            map.delete("key" + random.below(keys))
        } else if (op < 85) {
            transact(peer.doc) {
                val item = YMap()
                list.insert(random.below(list.length + 1), arrayListOf(item))
                item["title"] = StringValue(word(4 + random.below(12)))
                item["done"] = BoolValue(false)
                val first = NumberValue(content.below(10).toDouble())
                val second = StringValue(word(3))
                val rank = NumberValue(content.below(5).toDouble())
                val pinned = BoolValue(content.below(2) == 1)
                item["tags"] = ArrayValue(
                    arrayListOf(first, second, ObjectValue(arrayListOf("rank", "pinned"), arrayListOf(rank, pinned))),
                )
            }
        } else if (op < 95) {
            if (list.length > 0) {
                val item = list[random.below(list.length)] as YMap
                if (random.below(2) == 0) {
                    val done = item["done"]
                    item["done"] = BoolValue(!(done is BoolValue && done.value))
                } else {
                    item["title"] = StringValue(word(4 + random.below(12)))
                }
            }
        } else if (list.length > 0) {
            list.delete(random.below(list.length), 1)
        }
    }

    private fun read(peer: Peer): Contents {
        var structs = 0
        for (items in peer.doc.store.clients.values) structs += items.size
        val keys = peer.map.keys()
        keys.sort()
        return Contents(
            peer.text.toString(),
            keys.map { key -> Pair(key, peer.map[key]) },
            peer.list.map { value ->
                val item = value as YMap
                arrayOf(item["title"], item["done"], item["tags"])
            },
            structs,
        )
    }

    fun run(): Array<Array<Any?>> {
        val peers = ArrayList<Peer>()
        for (i in 0 until input.peers) peers.add(open(1000 + i * 77))
        val syncEvery = input.syncEvery
        for (i in 0 until input.edits) {
            edit(peers[random.below(peers.size)])
            if (random.below(syncEvery) == 0) sync(peers[random.below(peers.size)])
        }
        for (i in 0 until peers.size) sync(peers[i])

        val out = ArrayList<Array<Any?>>()
        var hash = 0
        var bytes = 0
        for (i in 0 until log.size) {
            val update = log[i].update
            bytes += update.size
            hash = hashBytes(hash, update)
        }
        out.add(arrayOf(log.size, bytes, hash))
        val reader = open(1)
        applyUpdate(reader.doc, encodeStateAsUpdate(peers[0].doc), REMOTE)
        for (peer in peers + reader) {
            val contents = read(peer)
            val state = encodeStateAsUpdate(peer.doc)
            out.add(
                arrayOf(
                    contents.text.length,
                    hashString(0, contents.text),
                    contents.map.size,
                    contents.list.size,
                    contents.structs,
                    state.size,
                    hashBytes(0, state),
                    hashBytes(0, encodeStateVector(peer.doc)),
                ),
            )
            if (input.detail) out.add(detail(contents))
        }
        // What a reconnecting peer with an old copy is sent.
        val late = open(2)
        for (i in 0 until (log.size shr 1)) applyUpdate(late.doc, log[i].update, REMOTE)
        val missing = encodeStateAsUpdate(peers[0].doc, encodeStateVector(late.doc))
        applyUpdate(late.doc, missing, REMOTE)
        out.add(arrayOf(missing.size, hashBytes(0, missing), hashBytes(0, encodeStateAsUpdate(late.doc))))
        return out.toTypedArray()
    }
}

private fun detail(contents: Contents): Array<Any?> = arrayOf(
    contents.text,
    Array<Any?>(contents.map.size) { i -> arrayOf(contents.map[i].first, toJs(contents.map[i].second)) },
    Array<Any?>(contents.list.size) { i -> Array(3) { j -> toJs(contents.list[i][j]) } },
)

private fun toJs(value: Value?): Any? = when (value) {
    is NullValue -> null
    is BoolValue -> value.value
    is NumberValue -> value.value
    is StringValue -> value.value
    is ArrayValue -> Array(value.items.size) { i -> toJs(value.items[i]) }
    is ObjectValue -> {
        val result: dynamic = js("({})")
        for (i in 0 until value.keys.size) result[value.keys[i]] = toJs(value.values[i])
        result
    }
    else -> undefined
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Array<Array<Any?>> = Program(input).run()
