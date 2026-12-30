// fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose first
// character gives its length, and a fraction.

package excalidraw

import scala.collection.immutable.ArraySeq

final class InvalidKey(message: String) extends Exception(message)

object OrderKey:
  private val Digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
  private val SmallestInteger = "A" + "0" * 26

  /** `generateNKeysBetween`: `count` keys in order. Without a bound, they are open on that side. */
  def between(a: Option[String], b: Option[String], count: Int): ArraySeq[String] =
    if count == 0 then ArraySeq.empty
    else
      val key = between(a, b)
      if count == 1 then ArraySeq(key)
      else
        (a, b) match
          case (_, None) => ArraySeq.iterate(key, count)(previous => between(Some(previous), None))
          case (None, _) => ArraySeq.iterate(key, count)(next => between(None, Some(next))).reverse
          case _ =>
            val middle = count / 2
            (between(a, Some(key), middle) :+ key) ++ between(Some(key), b, count - middle - 1)

  /** `generateKeyBetween` */
  private def between(a: Option[String], b: Option[String]): String =
    a.foreach(validate)
    b.foreach(validate)
    (a, b) match
      case (None, None) => "a0"
      case (None, Some(b)) =>
        val (integer, fraction) = split(b)
        if integer == SmallestInteger then integer + midpoint("", Some(fraction))
        else if integer < b then integer
        else decrement(integer).getOrElse(throw InvalidKey("cannot decrement any more"))
      case (Some(a), None) =>
        val (integer, fraction) = split(a)
        increment(integer).getOrElse(integer + midpoint(fraction, None))
      case (Some(a), Some(b)) =>
        if a >= b then throw InvalidKey(s"$a >= $b")
        val (integerA, fractionA) = split(a)
        val (integerB, fractionB) = split(b)
        if integerA == integerB then integerA + midpoint(fractionA, Some(fractionB))
        else
          val next = increment(integerA).getOrElse(throw InvalidKey("cannot increment any more"))
          if next < b then next else integerA + midpoint(fractionA, None)

  /** A fraction between two fractions; without `b`, between `a` and 1. */
  private def midpoint(a: String, b: Option[String]): String =
    if b.exists(a >= _) then throw InvalidKey(s"$a >= ${b.mkString}")
    if a.endsWith("0") || b.exists(_.endsWith("0")) then throw InvalidKey("trailing zero")
    // `a` counts as followed by zeros.
    val common = b.fold(0)(b => b.lazyZip(a.padTo(b.length, '0')).takeWhile(_ == _).size)
    if common > 0 then b.mkString.take(common) + midpoint(a.drop(common), b.map(_.drop(common)))
    else
      val digitA = a.headOption.fold(0)(Digits.indexOf(_))
      val digitB = b.fold(Digits.length)(b => Digits.indexOf(b.head))
      if digitB - digitA > 1 then Digits((digitA + digitB + 1) / 2).toString // half is rounded up
      else
        b.filter(_.length > 1) match
          case Some(b) => b.take(1)
          case None => s"${Digits(digitA)}${midpoint(a.drop(1), None)}"

  private def integerLength(key: String): Int = key.head match
    case head if head >= 'a' && head <= 'z' => head - 'a' + 2
    case head if head >= 'A' && head <= 'Z' => 'Z' - head + 2
    case head => throw InvalidKey(s"invalid order key head: $head")

  /** The integer part and the fraction. */
  private def split(key: String): (String, String) =
    val length = integerLength(key)
    if length > key.length then throw InvalidKey(s"invalid order key: $key")
    key.splitAt(length)

  private def validate(key: String): Unit =
    val (_, fraction) = split(key)
    if key == SmallestInteger || fraction.endsWith("0") then throw InvalidKey(s"invalid order key: $key")

  /** Adds `by` to the number in `text`; `None` when all digits are `last` and wrap around. */
  private def step(text: String, last: Char, by: Int): Option[String] =
    text.lastIndexWhere(_ != last) match
      case -1 => None
      case i =>
        val wrapped = if by > 0 then Digits.head else Digits.last
        Some(text.take(i) + Digits(Digits.indexOf(text(i)) + by) + wrapped.toString * (text.length - i - 1))

  private def increment(integer: String): Option[String] =
    val head = integer.head
    val rest = integer.tail
    step(rest, Digits.last, 1).map(s"$head" + _).orElse:
      head match
        case 'Z' => Some("a0")
        case 'z' => None
        case _ =>
          // A longer number after "a", a shorter one before.
          val length = if head >= 'a' then rest.length + 1 else rest.length - 1
          Some((head + 1).toChar.toString + "0" * length)

  private def decrement(integer: String): Option[String] =
    val head = integer.head
    val rest = integer.tail
    step(rest, Digits.head, -1).map(s"$head" + _).orElse:
      head match
        case 'a' => Some("Zz")
        case 'A' => None
        case _ =>
          val length = if head < 'a' then rest.length + 1 else rest.length - 1
          Some((head - 1).toChar.toString + "z" * length)
