package program

/** mulberry32: a seeded generator of [0, 1). */
final class Mulberry32(private var state: Int):
  def next(): Double =
    state += 0x6d2b79f5
    val s = state
    var t = (s ^ (s >>> 15)) * (1 | s)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val r = t ^ (t >>> 14)
    // The unsigned reading of r.
    (if r < 0 then r + 4294967296.0 else r.toDouble) / 4294967296.0

  def below(n: Int): Int = (next() * n).toInt
