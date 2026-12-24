package virtual

import scala.collection.mutable.ArrayBuffer

/** `flat` holds start and size of every row, `items` its key or, once it was read, its item, and
  * `built` the indices of the rows with an item.
  */
final class Measurements(
    val flat: Array[Double], val items: Array[Int | VirtualItem], val built: ArrayBuffer[Int]
):
  def length: Int = items.length

  /** Reads the item of a row and builds it on the first read. */
  def itemAt(index: Int): VirtualItem = items(index) match
    case item: VirtualItem => item
    case key: Int =>
      val start = flat(index * 2)
      val size = flat(index * 2 + 1)
      val item = VirtualItem(index, key, start, size, start + size, 0)
      items(index) = item
      built += index
      item

  def keyAt(index: Int): Int = items(index) match
    case item: VirtualItem => item.key
    case key: Int          => key

object Measurements:
  def empty: Measurements = Measurements(Array.empty, Array.empty, ArrayBuffer.empty)
