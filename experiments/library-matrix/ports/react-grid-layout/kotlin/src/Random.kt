// The generator and the hash of program.mjs.
import kotlin.math.floor

internal class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        return (t xor (t ushr 14)).toUInt().toDouble() / 4294967296.0
    }

    /** A whole number below `n`. */
    fun below(n: Int): Int = floor(next() * n).toInt()
}

/** A running hash of numbers and strings. */
internal class Hash {
    var value = 0
        private set

    fun add(next: Int) {
        value = value * 31 + next
    }

    fun add(text: String) {
        for (unit in text) add(unit.code)
    }

    /** Grid units are whole numbers or quarters. */
    private fun addUnits(value: Double) = add(if (value.isFinite()) (value * 4).toInt() else 0)

    private fun addCell(x: Double, y: Double, w: Double, h: Double) {
        addUnits(x)
        addUnits(y)
        addUnits(w)
        addUnits(h)
    }

    fun add(item: LayoutItem?) = if (item == null) add(-1) else addCell(item.x, item.y, item.w, item.h)
    fun add(placeholder: Placeholder?) =
        if (placeholder == null) add(-1) else addCell(placeholder.x, placeholder.y, placeholder.w, placeholder.h)

    fun add(layout: Layout) {
        for (item in layout) {
            add(item.i)
            add(item)
            add((if (item.isStatic) 2 else 0) + (if (item.moved) 1 else 0))
        }
    }
}
