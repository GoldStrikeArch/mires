package excalidraw

private external class WeakMap<K : Any, V : Any> {
    fun get(key: K): V?
    fun set(key: K, value: V)
}

/** Keeps what was computed for the last version of each element. */
class VersionCache<T : Any> {
    private class Entry<T>(val version: Int, val value: T)

    private val entries = WeakMap<Element, Entry<T>>()

    fun getOrCompute(element: Element, compute: () -> T): T {
        val entry = entries.get(element)
        if (entry != null && entry.version == element.version) return entry.value
        return compute().also { entries.set(element, Entry(element.version, it)) }
    }
}
