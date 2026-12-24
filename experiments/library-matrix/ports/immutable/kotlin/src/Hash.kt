// Hash.js of Immutable.js 5.2.1 for the two key kinds of the contract.
package immutable

/** What the map needs of a key: `hash`, `hashCollisionKey` and `is`. */
interface KeyType<K> {
    fun hash(key: K): Int

    /** The secondary hash that indexes a large collision node. */
    fun hashCollision(key: K): Int
    fun same(a: K, b: K): Boolean
}

/** `smi`: copies the sign bit into bit 30, so every hash is a 31-bit small integer. */
private fun smi(i32: Int): Int = ((i32 ushr 1) and 0x40000000) or (i32 and 0x40000000.inv())

private fun polynomial(base: Int, text: String): Int {
    var hashed = 0
    for (i in 0 until text.length) hashed = base * hashed + text[i].code
    return hashed
}

object TextKey : KeyType<String> {
    /** `hashString`, the JVM's string hash. */
    override fun hash(key: String) = smi(polynomial(31, key))

    /** Immutable draws an odd base at random per process. This is the fallback of its formula. */
    override fun hashCollision(key: String) = polynomial(0x9e37, key)
    override fun same(a: String, b: String) = a == b
}

object NumberKey : KeyType<Int> {
    /** `hashNumber` of an int32. */
    override fun hash(key: Int) = smi(key)
    override fun hashCollision(key: Int) = smi(key)
    override fun same(a: Int, b: Int) = a == b
}
