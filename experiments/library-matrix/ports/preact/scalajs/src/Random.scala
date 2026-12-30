package preact

/** mulberry32 */
final class Random(private var state: Int):
  /** A number from 0 until `max`. */
  def below(max: Int): Int =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = t ^ (t >>> 14)
    val unsigned = if bits < 0 then bits + 4294967296.0 else bits.toDouble
    (unsigned / 4294967296.0 * max).toInt

/** The hash of the UTF-16 code units of `text`, continued from `hash`. */
def hashText(hash: Int, text: String): Int = text.foldLeft(hash)(_ * 31 + _)
