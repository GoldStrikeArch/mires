package table

import scala.annotation.switch
import scala.scalajs.js

/** The built-in sorting functions, in ascending order. */
object SortFns:
  /** Compares two rows by a column with the column's sorting function. */
  def compare(rowA: Row, rowB: Row, column: Column): Int =
    val a = rowA.getValue(column)
    val b = rowB.getValue(column)
    (column.sortFn: @switch) match
      case SortFn.Text => compareTexts(toText(a).toLowerCase, toText(b).toLowerCase)
      case SortFn.Alphanumeric => compareAlphanumeric(a, b)
      case SortFn.Basic => compareBasic(a, b)

  @inline private def compareTexts(a: String, b: String): Int = a.compareTo(b)

  @inline private def compareNumbers(a: Double, b: Double): Int =
    if a == b then 0 else if a > b then 1 else -1

  private def compareBasic(a: Cell, b: Cell): Int = a match
    case a: Double =>
      b match
        case b: Double => compareNumbers(a, b)
        case _ => -1
    case a: String =>
      b match
        case b: String => compareTexts(a, b)
        case _ => -1
    case _ => if Cell.isUndefined(b) then 0 else -1

  private def toText(value: Cell): String = value match
    case text: String => text
    case number: Double if !number.isNaN && !number.isInfinite => number.toString
    case _ => ""

  private def compareAlphanumeric(a: Cell, b: Cell): Int = a match
    case a: Double if isSafeIndex(a) =>
      b match
        case b: Double if isSafeIndex(b) => compareNumbers(a, b)
        case _ => compareChunks(toText(a), toText(b), ignoreCase = true)
    case _ => compareChunks(toText(a), toText(b), ignoreCase = true)

  private def isSafeIndex(number: Double): Boolean =
    number >= 0 && number <= 9007199254740991.0 && number == math.floor(number)

  @inline private def isDigit(code: Int): Boolean = (code ^ 48) <= 9

  @inline private def foldCase(code: Int): Int = if code > 64 && code < 91 then code + 32 else code

  private def parseDigits(text: String, start: Int, end: Int): Double =
    js.Dynamic.global.parseInt(text.substring(start, end), 10).asInstanceOf[Double]

  /** Compares runs of digits as numbers and the other characters one by one. */
  private def compareChunks(a: String, b: String, ignoreCase: Boolean): Int =
    val aLength = a.length
    val bLength = b.length
    var ai = 0
    var bi = 0
    var order = 0
    var decided = false
    while !decided && ai < aLength && bi < bLength do
      val ac = a.charAt(ai).toInt
      val bc = b.charAt(bi).toInt
      if !isDigit(ac) then
        if ac != bc || ac == 931 then
          if isDigit(bc) then
            decided = true
            order = if ai > 0 then 1 else -1
          else if ignoreCase && (ac > 127 || bc > 127) then
            decided = true
            order = compareChunks(a.toLowerCase, b.toLowerCase, ignoreCase = false)
          else
            val aFolded = if ignoreCase then foldCase(ac) else ac
            val bFolded = if ignoreCase then foldCase(bc) else bc
            if aFolded != bFolded then
              decided = true
              order = if aFolded > bFolded then 1 else -1
        ai += 1
        bi += 1
      else if !isDigit(bc) then
        decided = true
        order = if ai > 0 then -1 else 1
      else
        val aStart = ai
        val bStart = bi
        var aNumber = (ac - 48).toDouble
        var bNumber = (bc - 48).toDouble
        var digits = true
        ai += 1
        while digits && ai < aLength do
          val code = a.charAt(ai).toInt
          digits = isDigit(code)
          if digits then
            aNumber = aNumber * 10 + (code - 48)
            ai += 1
        digits = true
        bi += 1
        while digits && bi < bLength do
          val code = b.charAt(bi).toInt
          digits = isDigit(code)
          if digits then
            bNumber = bNumber * 10 + (code - 48)
            bi += 1
        if aNumber >= 1e15 then aNumber = parseDigits(a, aStart, ai)
        if bNumber >= 1e15 then bNumber = parseDigits(b, bStart, bi)
        if aNumber != bNumber then
          decided = true
          order = if aNumber > bNumber then 1 else -1
    if decided then order else countRemainingChunks(a, ai) - countRemainingChunks(b, bi)

  private def countRemainingChunks(text: String, index: Int): Int =
    if index > 0 then countChunks(text, index, isDigit(text.charAt(index - 1).toInt), 0)
    // The first character always starts a chunk.
    else if text.length > 0 then countChunks(text, 1, isDigit(text.charAt(0).toInt), 1)
    else 0

  @annotation.tailrec
  private def countChunks(text: String, index: Int, wasDigit: Boolean, chunks: Int): Int =
    if index >= text.length then chunks
    else
      val digit = isDigit(text.charAt(index).toInt)
      if digit != wasDigit then countChunks(text, index + 1, digit, chunks + 1)
      else if chunks == 0 then 1
      else countChunks(text, index + 1, digit, chunks)
