package table

/** The value of a cell is a [String], a [Double], or null for an undefined value. */
typealias Cell = Any?

/** Marks a cache slot that has not been filled yet. It never leaves the caches. */
internal object Unset

/** A cache with one empty slot per column. */
internal fun slots(count: Int): Array<Cell> = Array(count) { Unset }

/** `String(value)` */
internal fun cellToString(value: Cell): String = when (value) {
    is String -> value
    is Double -> value.toString()
    else -> "undefined"
}

/** `Number(value)`, NaN for a value that is not a number. */
internal fun cellToNumber(value: Cell): Double = when (value) {
    is Double -> value
    is String -> value.toDoubleOrNull() ?: Double.NaN
    else -> Double.NaN
}
