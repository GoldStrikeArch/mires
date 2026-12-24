// yjs/src/utils/Doc.js

package yjs

/** Receives an event; only `update` has arguments. */
typealias Listener = (update: ByteArray?, origin: String?) -> Unit

class Doc(val clientID: Int, val scratch: Scratch) {
    private val share = LinkedHashMap<String, AbstractType>()
    val store = StructStore()
    val observers = HashMap<String, ArrayList<Listener>>()
    var transaction: Transaction? = null
    var transactionCleanups = ArrayList<Transaction>()

    /**
     * Orders the uses of the search markers. It is global in Yjs; only markers of the same type are
     * compared, so one counter per document gives the same order.
     */
    var searchMarkerTimestamp = 0

    fun on(name: String, f: Listener) {
        observers.getOrPut(name) { ArrayList() }.add(f)
    }

    fun emit(name: String, update: ByteArray? = null, origin: String? = null) {
        val listeners = observers[name] ?: return
        for (i in 0 until listeners.size) listeners[i](update, origin)
    }

    private fun <T : AbstractType> define(name: String, type: T): T {
        check(!share.containsKey(name)) { "Type with the name $name has already been defined" }
        type.integrate(this, null)
        share[name] = type
        return type
    }

    fun getText(name: String): YText = share[name] as? YText ?: define(name, YText())

    fun getArray(name: String): YArray = share[name] as? YArray ?: define(name, YArray())

    fun getMap(name: String): YMap = share[name] as? YMap ?: define(name, YMap())

    /** The root type an update names. The program opens every root type before it applies an update. */
    operator fun get(name: String): AbstractType = share[name] ?: error("unknown root type $name")

    fun findRootTypeKey(type: AbstractType): String {
        for ((key, value) in share) if (value === type) return key
        error("not a root type")
    }
}
