// The built-in sorting functions, in ascending order.

package table

import kotlin.math.floor

private fun compareNumbers(a: Double, b: Double): Int = if (a == b) 0 else if (a > b) 1 else -1

private fun compareBasic(a: Cell, b: Cell): Int = when {
    a is Double && b is Double -> compareNumbers(a, b)
    a is String && b is String -> a.compareTo(b)
    a == null && b == null -> 0
    else -> -1
}

private fun toText(value: Cell): String = when {
    value is String -> value
    value is Double && value.isFinite() -> value.toString()
    else -> ""
}

private fun isDigit(code: Int): Boolean = code in 48..57

private fun countChunks(text: String, start: Int, wasDigit: Boolean, chunks: Int): Int {
    var count = chunks
    var previous = wasDigit
    for (index in start until text.length) {
        val digit = isDigit(text[index].code)
        if (digit != previous) count++ else if (count == 0) return 1
        previous = digit
    }
    return count
}

private fun countRemainingChunks(text: String, index: Int): Int = when {
    index > 0 -> countChunks(text, index, isDigit(text[index - 1].code), 0)
    // The first character always starts a chunk.
    text.isNotEmpty() -> countChunks(text, 1, isDigit(text[0].code), 1)
    else -> 0
}

private fun foldCase(code: Int): Int = if (code in 65..90) code + 32 else code

/** Compares runs of digits as numbers and the other characters one by one. */
private fun compareChunks(a: String, b: String, ignoreCase: Boolean): Int {
    val aLength = a.length
    val bLength = b.length
    var ai = 0
    var bi = 0
    while (ai < aLength && bi < bLength) {
        val ac = a[ai].code
        val bc = b[bi].code
        if (!isDigit(ac)) {
            if (ac != bc || ac == 931) {
                if (isDigit(bc)) return if (ai > 0) 1 else -1
                if (ignoreCase && (ac > 127 || bc > 127)) {
                    return compareChunks(a.lowercase(), b.lowercase(), ignoreCase = false)
                }
                val aFolded = if (ignoreCase) foldCase(ac) else ac
                val bFolded = if (ignoreCase) foldCase(bc) else bc
                if (aFolded != bFolded) return if (aFolded > bFolded) 1 else -1
            }
            ai++
            bi++
            continue
        }
        if (!isDigit(bc)) return if (ai > 0) -1 else 1
        val aStart = ai
        val bStart = bi
        var aNumber = (ac - 48).toDouble()
        var bNumber = (bc - 48).toDouble()
        ai++
        while (ai < aLength) {
            val code = a[ai].code
            if (!isDigit(code)) break
            aNumber = aNumber * 10 + (code - 48)
            ai++
        }
        bi++
        while (bi < bLength) {
            val code = b[bi].code
            if (!isDigit(code)) break
            bNumber = bNumber * 10 + (code - 48)
            bi++
        }
        if (aNumber >= 1e15) aNumber = a.substring(aStart, ai).toDouble()
        if (bNumber >= 1e15) bNumber = b.substring(bStart, bi).toDouble()
        if (aNumber != bNumber) return if (aNumber > bNumber) 1 else -1
    }
    return countRemainingChunks(a, ai) - countRemainingChunks(b, bi)
}

private fun isSafeIndex(number: Double): Boolean =
    number >= 0 && number <= 9007199254740991.0 && number == floor(number)

private fun compareAlphanumeric(a: Cell, b: Cell): Int =
    if (a is Double && b is Double && isSafeIndex(a) && isSafeIndex(b)) compareNumbers(a, b)
    else compareChunks(toText(a), toText(b), ignoreCase = true)

/** Compares two rows by a column with the column's sorting function. */
internal fun compareByColumn(rowA: Row, rowB: Row, column: Column): Int {
    val a = rowA.getValue(column)
    val b = rowB.getValue(column)
    return when (column.sortFn) {
        SortFn.Text -> toText(a).lowercase().compareTo(toText(b).lowercase())
        SortFn.Alphanumeric -> compareAlphanumeric(a, b)
        SortFn.Basic -> compareBasic(a, b)
    }
}
