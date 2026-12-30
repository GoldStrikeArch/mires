// fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose first
// character gives its length, and a fraction.

package excalidraw

private const val DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
private val SMALLEST_INTEGER = "A" + "0".repeat(26)

class InvalidKeyException(message: String) : Exception(message)

/** `generateNKeysBetween`: [count] keys in order. Without a bound, they are open on that side. */
fun keysBetween(a: String?, b: String?, count: Int): List<String> {
    if (count == 0) return emptyList()
    if (count == 1) return listOf(keyBetween(a, b))
    if (b == null) return generateSequence(keyBetween(a, null)) { keyBetween(it, null) }.take(count).toList()
    if (a == null) return generateSequence(keyBetween(null, b)) { keyBetween(null, it) }.take(count).toList().reversed()
    val middle = count / 2
    val key = keyBetween(a, b)
    return keysBetween(a, key, middle) + key + keysBetween(key, b, count - middle - 1)
}

/** `generateKeyBetween` */
private fun keyBetween(a: String?, b: String?): String {
    a?.let(::validate)
    b?.let(::validate)
    if (a != null && b != null && a >= b) throw InvalidKeyException("$a >= $b")
    if (a == null) {
        if (b == null) return "a0"
        val (integer, fraction) = split(b)
        return when {
            integer == SMALLEST_INTEGER -> integer + midpoint("", fraction)
            integer < b -> integer
            else -> decrement(integer) ?: throw InvalidKeyException("cannot decrement any more")
        }
    }
    val (integerA, fractionA) = split(a)
    if (b == null) return increment(integerA) ?: (integerA + midpoint(fractionA, null))
    val (integerB, fractionB) = split(b)
    if (integerA == integerB) return integerA + midpoint(fractionA, fractionB)
    val next = increment(integerA) ?: throw InvalidKeyException("cannot increment any more")
    return if (next < b) next else integerA + midpoint(fractionA, null)
}

/** A fraction between two fractions; without [b], between [a] and 1. */
private fun midpoint(a: String, b: String?): String {
    if (b != null && a >= b) throw InvalidKeyException("$a >= $b")
    if (a.endsWith('0') || b?.endsWith('0') == true) throw InvalidKeyException("trailing zero")
    if (b != null) {
        // `a` counts as followed by zeros.
        val common = b.indices.takeWhile { i -> (a.getOrNull(i) ?: '0') == b[i] }.size
        if (common > 0) return b.take(common) + midpoint(a.drop(common), b.drop(common))
    }
    val digitA = if (a.isEmpty()) 0 else DIGITS.indexOf(a[0])
    val digitB = if (b == null) DIGITS.length else DIGITS.indexOf(b[0])
    return when {
        digitB - digitA > 1 -> DIGITS[(digitA + digitB + 1) / 2].toString() // half is rounded up
        b != null && b.length > 1 -> b.take(1)
        else -> DIGITS[digitA] + midpoint(a.drop(1), null)
    }
}

private fun integerLength(key: String): Int = when (val head = key[0]) {
    in 'a'..'z' -> head - 'a' + 2
    in 'A'..'Z' -> 'Z' - head + 2
    else -> throw InvalidKeyException("invalid order key head: $head")
}

/** The integer part and the fraction. */
private fun split(key: String): Pair<String, String> {
    val length = integerLength(key)
    if (length > key.length) throw InvalidKeyException("invalid order key: $key")
    return Pair(key.take(length), key.drop(length))
}

private fun validate(key: String) {
    val (_, fraction) = split(key)
    if (key == SMALLEST_INTEGER || fraction.endsWith('0')) throw InvalidKeyException("invalid order key: $key")
}

/** Adds [by] to the number in [text]; `null` when all digits are [last] and wrap around. */
private fun step(text: String, last: Char, by: Int): String? {
    val i = text.indexOfLast { it != last }
    if (i == -1) return null
    val wrapped = if (by > 0) DIGITS.first() else DIGITS.last()
    return text.take(i) + DIGITS[DIGITS.indexOf(text[i]) + by] + wrapped.toString().repeat(text.length - i - 1)
}

private fun increment(integer: String): String? {
    val head = integer[0]
    val rest = integer.drop(1)
    step(rest, DIGITS.last(), 1)?.let { return head + it }
    return when (head) {
        'Z' -> "a0"
        'z' -> null
        // A longer number after "a", a shorter one before.
        else -> (head + 1) + "0".repeat(if (head >= 'a') rest.length + 1 else rest.length - 1)
    }
}

private fun decrement(integer: String): String? {
    val head = integer[0]
    val rest = integer.drop(1)
    step(rest, DIGITS.first(), -1)?.let { return head + it }
    return when (head) {
        'a' -> "Zz"
        'A' -> null
        else -> (head - 1) + "z".repeat(if (head < 'a') rest.length + 1 else rest.length - 1)
    }
}
