package zod

/**
 * Zod's `defineLazyInternal`: a fact about a schema, computed on first read and then kept. A recursive read gives the
 * default, and what was computed from it is not kept.
 */
class LazyProp<T>(private val default: T, private val compute: () -> T) {
    private enum class State { UNREAD, READING, KNOWN }

    private var state = State.UNREAD
    private var known = default

    fun get(): T = when (state) {
        State.KNOWN -> known
        State.READING -> {
            broke = true
            default
        }
        State.UNREAD -> {
            state = State.READING
            val outer = broke
            broke = false
            val value = compute()
            known = value
            state = if (broke) State.UNREAD else State.KNOWN
            broke = broke || outer
            value
        }
    }

    private companion object {
        /** Whether the computation in progress read a fact that is itself being computed. */
        var broke = false
    }
}
