// Entry of the Kotlin/JS port: the seeded program of libraries/rbush/reference.mjs. The input is
// read in place through an external interface; the rows are JS arrays of numbers and booleans.
// `run` is a native ES module export through @JsExport.

import kotlin.math.floor
import rbush.Box
import rbush.Item
import rbush.Node
import rbush.RBush

external interface Input {
    val seed: Int
    val salt: Double
    val maxEntries: Int
    val world: Double
    val size: Double
    val loads: Array<Int>
    val rounds: Int
    val inserts: Int
    val removes: Int
    val searches: Int
    val collides: Int
    val query: Double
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
}

private fun mix(hash: Int, value: Int) = hash * 31 + value

private fun mixIds(initial: Int, items: ArrayList<Item>): Int {
    var hash = initial
    for (i in 0 until items.size) hash = mix(hash, items[i].id)
    return hash
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Array<Array<Any>> {
    val random = Mulberry32(input.seed)
    val world = input.world
    val salt = input.salt
    var id = 0
    fun box(size: Double): Item {
        val minX = random.next() * world + salt
        val minY = random.next() * world + salt
        val maxX = minX + random.next() * size
        val maxY = minY + random.next() * size
        return Item(minX, minY, maxX, maxY, id++)
    }

    val tree = RBush(input.maxEntries)
    val live = ArrayList<Item>()
    val out = ArrayList<Array<Any>>()

    for (size in input.loads) {
        val items = ArrayList<Item>()
        for (i in 0 until size) items.add(box(input.size))
        for (i in 0 until items.size) live.add(items[i])
        tree.load(items)
    }

    var hits = 0
    var hash = 0
    var collisions = 0
    for (round in 0 until input.rounds) {
        for (i in 0 until input.inserts) {
            val item = box(input.size)
            live.add(item)
            tree.insert(item)
        }
        var removed = 0
        while (removed < input.removes && live.size > 0) {
            val index = floor(random.next() * live.size).toInt()
            val item = live[index]
            live[index] = live[live.size - 1]
            live.removeAt(live.size - 1)
            tree.remove(item)
            removed++
        }
        for (i in 0 until input.searches) {
            val found = tree.search(box(input.query))
            hits += found.size
            hash = mixIds(hash, found)
        }
        for (i in 0 until input.collides) if (tree.collides(box(input.query))) collisions++
        if (input.detail) out.add(arrayOf(hits, hash, collisions))
    }

    val all = tree.all()
    val order = mixIds(0, all)
    val root = tree.data
    out.add(
        arrayOf(
            hits, hash, collisions, all.size, order, root.height, root.minX, root.minY, root.maxX, root.maxY,
        ),
    )
    if (input.detail) {
        fun visit(node: Node) {
            out.add(
                arrayOf(node.height, node.leaf, node.children.size, node.minX, node.minY, node.maxX, node.maxY),
            )
            if (!node.leaf) for (child: Box in node.children) visit(child as Node)
        }
        visit(root)
    }
    return out.toTypedArray()
}
