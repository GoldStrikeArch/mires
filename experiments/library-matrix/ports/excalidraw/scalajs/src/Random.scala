package program

/** mulberry32: a seeded generator of [0, 1). */
final class Mulberry32(private var state: Int):
  def next(): Double =
    state += 0x6d2b79f5
    val s = state
    val mixed = (s ^ (s >>> 15)) * (1 | s)
    val t = (mixed + (mixed ^ (mixed >>> 7)) * (61 | mixed)) ^ mixed
    Integer.toUnsignedLong(t ^ (t >>> 14)).toDouble / 4294967296.0

  def below(count: Int): Int = (next() * count).toInt
  def pick[A](choices: collection.IndexedSeq[A]): A = choices(below(choices.length))
  def isOneIn(count: Int): Boolean = below(count) == 0
