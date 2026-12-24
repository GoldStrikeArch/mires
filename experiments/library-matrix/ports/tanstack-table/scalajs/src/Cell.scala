package table

import scala.scalajs.js

/** The value of a cell is a String, a Double, or [[Cell.Undefined]]. */
type Cell = Any

object Cell:
  /** Marks a cache slot that has not been filled yet. It never leaves the caches. */
  @inline private def Unset: Cell = null
  @inline def Undefined: Cell = ()

  @inline def isUnset(value: Cell): Boolean = value == null

  @inline def isUndefined(value: Cell): Boolean = js.isUndefined(value)

  /** A cache with one empty slot per column. */
  def slots(count: Int): js.Array[Cell] =
    val slots = js.Array[Cell]()
    for _ <- 0 until count do slots.push(Unset)
    slots

  /** `String(value)` */
  def toText(value: Cell): String = value match
    case text: String => text
    case number: Double => number.toString
    case _ => "undefined"

  /** `Number(value)`, NaN for a value that is not a number. */
  def toNumber(value: Cell): Double = value match
    case number: Double => number
    case text: String => js.Dynamic.global.Number(text).asInstanceOf[Double]
    case _ => Double.NaN
