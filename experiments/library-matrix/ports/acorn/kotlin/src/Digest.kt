// The digest: node counts by type and a hash over everything the walk reports.

package acorn

import kotlin.math.floor

private const val PRIME = 0x01000193
private const val TWO_32 = 4294967296.0
private const val TWO_53 = 9007199254740992.0

class Digest : Sink {
    var hash = 0x811c9dc5.toInt()
        private set
    var nodes = 0
        private set
    private val counts = IntArray(NodeType.entries.size)

    private fun mix(value: Int) {
        hash = (hash xor value) * PRIME
    }

    /** Mixes a whole number below 2^32. */
    private fun mix(value: Double) = mix(value.toLong().toInt())

    private fun units(text: String) {
        for (index in 0 until text.length) mix(text[index].code)
        mix(text.length + 1)
    }

    private fun span(start: Int, end: Int, loc: SourceLocation?, range: Range?) {
        mix(start)
        mix(end)
        if (loc != null) {
            mix(loc.start.line)
            mix(loc.start.column)
            mix(loc.end.line)
            mix(loc.end.column)
        }
        if (range != null) {
            mix(range.start)
            mix(range.end)
        }
    }

    fun node(node: Node) {
        val ordinal = node.type.ordinal
        nodes++
        counts[ordinal]++
        mix(ordinal + 1)
        span(node.start, node.end, node.loc, node.range)
        node.fields(this)
    }

    fun comment(comment: Comment) {
        flag("block", comment.isBlock)
        span(comment.start, comment.end, comment.loc, comment.range)
        units(comment.text)
    }

    /** The counts of the node types that occur. */
    fun types(): List<Pair<NodeType, Int>> = NodeType.entries.map { it to counts[it.ordinal] }.filter { it.second > 0 }

    override fun text(name: String, text: String) = units(text)

    override fun optionalText(name: String, text: String?) = if (text == null) mix(0) else units(text)

    override fun flag(name: String, value: Boolean) = mix(if (value) 1 else 0)

    override fun child(name: String, node: Node?) = if (node == null) mix(0) else node(node)

    override fun list(name: String, nodes: List<Node?>) {
        mix(nodes.size)
        for (index in nodes.indices) child(name, nodes[index])
    }

    override fun value(value: LiteralValue) {
        when (value) {
            is NullValue -> mix(0)
            is BooleanValue -> {
                mix(1)
                flag("value", value.value)
            }
            is NumberValue -> {
                mix(2)
                number(value.value)
            }
            is StringValue -> {
                mix(3)
                units(value.value)
            }
            is BigIntValue -> {
                mix(4)
                units(value.digits)
            }
            is RegExpValue -> {
                mix(5)
                units(value.pattern)
                units(value.flags)
                flag("value", value.isValid)
            }
        }
    }

    /** Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be. */
    private fun number(value: Double) {
        if (value == Double.POSITIVE_INFINITY) {
            mix(-1)
            return
        }
        var scaled = value
        var scale = 0
        while (scaled >= TWO_53) {
            scaled /= TWO_32
            scale++
        }
        while (scaled != 0.0 && scaled < 1) {
            scaled *= TWO_32
            scale--
        }
        val whole = floor(scaled)
        mix(scale)
        mix(floor(whole / TWO_32))
        mix(whole % TWO_32)
        if (scaled != whole) {
            val high = (scaled - whole) * TWO_32
            mix(floor(high))
            mix((high - floor(high)) * TWO_32)
        }
    }
}
