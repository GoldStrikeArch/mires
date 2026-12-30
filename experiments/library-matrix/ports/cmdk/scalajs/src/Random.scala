package cmdk

/** The generator and the hash of program.mjs. */
object Random:
  def mulberry32(seed: Int): () => Double =
    var state = seed
    () =>
      state += 0x6d2b79f5
      var t = (state ^ (state >>> 15)) * (1 | state)
      t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
      val bits = (t ^ (t >>> 14)).toDouble
      (if bits < 0 then bits + 4294967296.0 else bits) / 4294967296.0

  def mix(hash: Int, value: Int): Int = hash * 31 + value

  def hashString(hash: Int, text: String): Int = text.foldLeft(hash)((mixed, unit) => mix(mixed, unit.toInt))
