package xterm.program

/** The mulberry32 generator. */
final class Random(private var state: Int):
  private def next(): Double =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = t + (t ^ (t >>> 7)) * (61 | t) ^ t
    Integer.toUnsignedLong(t ^ (t >>> 14)).toDouble / 4294967296.0

  def below(limit: Int): Int = (next() * limit).toInt

  def pick[T](items: IndexedSeq[T]): T = items(below(items.length))
