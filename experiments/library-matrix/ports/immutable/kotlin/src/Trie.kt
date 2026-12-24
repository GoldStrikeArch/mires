// TrieUtils.js: the constants and small tools that the map and the list share.
package immutable

internal const val SHIFT = 5
internal const val SIZE = 32
internal const val MASK = 31

/** `OwnerID`: an identity. A `withMutations` session changes the nodes with its owner in place. */
internal class Owner

/** `MakeRef`: a flag that an update sets for its caller. */
internal class Ref {
    var value = false
}

/**
 * A copy of the array with `value` at `idx`, which may be past the end: the slots in between become
 * `hole`. A JS array of the original grows in place there; a Kotlin array has a fixed length.
 */
internal inline fun <reified T> Array<T>.with(idx: Int, value: T, hole: T): Array<T> {
    val old = this
    if (idx < old.size) {
        val copy = old.copyOf()
        copy[idx] = value
        return copy
    }
    val longer = Array(idx + 1) { hole }
    for (i in 0 until old.size) longer[i] = old[i]
    longer[idx] = value
    return longer
}

/** The first `length` elements. */
internal inline fun <reified T> Array<T>.first(length: Int): Array<T> =
    if (length < size) copyOfRange(0, length) else this
