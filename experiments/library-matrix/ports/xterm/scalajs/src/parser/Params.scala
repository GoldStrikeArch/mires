package xterm.parser

/** The numeric parameters of a sequence; -1 stands for an empty sub-parameter. */
final class Params:
  import Params.MaxLength

  private val params = new Array[Int](MaxLength)
  private val subValues = new Array[Int](MaxLength)
  private var subLength = 0

  /** Start and end of the sub-parameters of each parameter. */
  private val subStart = new Array[Int](MaxLength)
  private val subEnd = new Array[Int](MaxLength)
  private var rejectDigits = false
  private var rejectSubDigits = false
  private var digitIsSub = false
  private var size = 0

  def length: Int = size

  def apply(index: Int): Int = params(index)

  /** The first parameter, with 0 read as 1. */
  def count: Int = params(0).max(1)

  def values: Seq[Int] = params.take(size).toSeq

  /** Empty if the parameter has none. */
  def subParams(index: Int): Array[Int] = subValues.slice(subStart(index), subEnd(index))

  def hasSubParams(index: Int): Boolean = subEnd(index) > subStart(index)

  def copy(): Params =
    val other = Params()
    for (from, to) <- Seq(params -> other.params, subValues -> other.subValues, subStart -> other.subStart,
        subEnd -> other.subEnd)
    do from.copyToArray(to)
    other.size = size
    other.subLength = subLength
    other

  /** Zero default mode: the first parameter is 0 until digits arrive. */
  def reset(): Unit =
    size = 0
    subLength = 0
    rejectDigits = false
    rejectSubDigits = false
    digitIsSub = false
    addParam(0)

  def addParam(value: Int): Unit =
    digitIsSub = false
    if size >= MaxLength then rejectDigits = true
    else
      subStart(size) = subLength
      subEnd(size) = subLength
      params(size) = value
      size += 1

  def addSubParam(value: Int): Unit =
    digitIsSub = true
    if size > 0 then
      if rejectDigits || subLength >= MaxLength then rejectSubDigits = true
      else
        subValues(subLength) = value
        subLength += 1
        subEnd(size - 1) += 1

  def addDigit(digit: Int): Unit =
    val last = (if digitIsSub then subLength else size) - 1
    if !rejectDigits && last >= 0 && !(digitIsSub && rejectSubDigits) then
      val store = if digitIsSub then subValues else params
      store(last) = if store(last) == -1 then digit else Params.appendDigit(store(last), digit)

object Params:
  /** Parameters and sub-parameters kept per sequence; more are ignored. */
  private inline val MaxLength = 32

  /** Appends a decimal digit, up to the largest `Int`. */
  def appendDigit(value: Int, digit: Int): Int =
    if value > (Int.MaxValue - digit) / 10 then Int.MaxValue else value * 10 + digit
