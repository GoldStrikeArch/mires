// The generator and the hash of program.mjs.
package gridlayout

final class Mulberry32(seed: Int):
  private var state = seed

  def next(): Double =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = (t ^ (t >>> 14)).toDouble
    (if bits < 0 then bits + 4294967296.0 else bits) / 4294967296.0

  /** A whole number below `n`. */
  def below(n: Int): Int = (next() * n).toInt

/** A running hash of numbers, strings and layouts. */
final class Hash:
  private var hash = 0
  def value: Int = hash

  def add(next: Int): Unit = hash = hash * 31 + next

  def add(text: String): Unit =
    var i = 0
    while i < text.length do
      add(text.charAt(i).toInt)
      i += 1

  /** Grid units are whole numbers or quarters. */
  private def addUnits(value: Double): Unit = add(if value.isFinite then (value * 4).toInt else 0)

  def addCell(x: Double, y: Double, w: Double, h: Double): Unit =
    addUnits(x)
    addUnits(y)
    addUnits(w)
    addUnits(h)

  def addNothing(): Unit = add(-1)

  def add(layout: Layout): Unit =
    for item <- layout do
      add(item.i)
      addCell(item.x, item.y, item.w, item.h)
      add((if item.isStatic then 2 else 0) + (if item.moved then 1 else 0))
