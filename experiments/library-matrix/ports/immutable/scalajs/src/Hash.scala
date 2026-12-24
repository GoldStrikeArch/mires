// Hash.js of Immutable.js 5.2.1 for the two key kinds of the contract.
package immutable

/** What the map needs of a key: `hash`, `hashCollisionKey` and `is`. */
trait KeyType[K]:
  def hash(key: K): Int

  /** The secondary hash that indexes a large collision node. */
  def hashCollision(key: K): Int
  def same(a: K, b: K): Boolean

object KeyType:
  /** `smi`: copies the sign bit into bit 30, so every hash is a 31-bit small integer. */
  private def smi(i32: Int): Int = ((i32 >>> 1) & 0x40000000) | (i32 & 0xbfffffff)

  private def polynomial(base: Int, text: String): Int =
    var hashed = 0
    var i = 0
    val length = text.length
    while i < length do
      hashed = base * hashed + text.charAt(i)
      i += 1
    hashed

  given text: KeyType[String]:
    /** `hashString`, the JVM's string hash. */
    def hash(key: String): Int = smi(polynomial(31, key))

    /** Immutable draws an odd base at random per process. This is the fallback of its formula. */
    def hashCollision(key: String): Int = polynomial(0x9e37, key)
    def same(a: String, b: String): Boolean = a == b

  given number: KeyType[Int]:
    /** `hashNumber` of an int32. */
    def hash(key: Int): Int = smi(key)
    def hashCollision(key: Int): Int = smi(key)
    def same(a: Int, b: Int): Boolean = a == b
