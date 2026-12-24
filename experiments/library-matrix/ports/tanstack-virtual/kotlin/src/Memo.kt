/** `memo` of virtual-core: the result stays until one of the dependencies changes identity. */
internal class Memo<D : Any, R>(private val same: (D, D) -> Boolean, var result: R, var deps: D? = null) {
    /** Stores the dependencies; true when the result has to be computed again. */
    fun changed(next: D): Boolean {
        val previous = deps
        if (previous != null && same(previous, next)) return false
        deps = next
        return true
    }
}
