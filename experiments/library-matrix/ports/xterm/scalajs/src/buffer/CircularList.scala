package xterm.buffer

import scala.reflect.ClassTag

/** Told about every change that moves items to other indexes. */
trait ListObserver:
  def onTrim(amount: Int): Unit
  def onInsert(index: Int, amount: Int): Unit
  def onDelete(index: Int, amount: Int): Unit

/** A list with a maximum length that drops items at the start when it overflows. */
final class CircularList[T <: AnyRef: ClassTag](initialMaxLength: Int, val observer: ListObserver):
  private var slots = new Array[T](initialMaxLength)
  private var start = 0

  /** Growing leaves new items missing; they must be set. */
  var length = 0

  def isFull: Boolean = length == slots.length

  def maxLength: Int = slots.length

  def maxLength_=(value: Int): Unit =
    if value != slots.length then
      val grown = new Array[T](value)
      for i <- 0 until length.min(value) do grown(i) = this(i)
      slots = grown
      start = 0

  private def slot(index: Int): Int = (start + index) % slots.length

  /** Past the end, a slot may still hold an item that was popped or moved away. */
  def apply(index: Int): T = slots(slot(index))

  def get(index: Int): Option[T] = Option(this(index))

  def update(index: Int, value: T): Unit = slots(slot(index)) = value

  /** Sets a slot by an index that may lie before the first item. As in the original, which has no
    * bounds check, such an item lands on the end of the ring once the ring has turned.
    */
  def setUnchecked(index: Int, value: T): Unit =
    val target = slot(index)
    if target >= 0 then slots(target) = value

  def push(value: T): Unit =
    this(length) = value
    if isFull then
      start = (start + 1) % slots.length
      observer.onTrim(1)
    else length += 1

  /** Drops the first item of a full list and returns its slot's item, now the last, for reuse. */
  def recycle(): T =
    start = (start + 1) % slots.length
    observer.onTrim(1)
    this(length - 1)

  def pop(): Unit = length -= 1

  def remove(index: Int): Unit =
    for i <- index until length - 1 do this(i) = this(i + 1)
    length -= 1
    observer.onDelete(index, 1)

  def insert(index: Int, value: T): Unit =
    for i <- length - 1 to index by -1 do this(i + 1) = this(i)
    this(index) = value
    observer.onInsert(index, 1)
    if isFull then
      start += 1
      observer.onTrim(1)
    else length += 1

  def trimStart(count: Int): Unit =
    val trimmed = count.min(length)
    start += trimmed
    length -= trimmed
    observer.onTrim(trimmed)

  /** Moves `count` items by one index, over the item before them. */
  def shiftDown(first: Int, count: Int): Unit =
    for i <- first until first + count do this(i - 1) = this(i)

  /** Moves `count` items by one index, over the item after them. */
  def shiftUp(first: Int, count: Int): Unit =
    for i <- first + count - 1 to first by -1 do this(i + 1) = this(i)
