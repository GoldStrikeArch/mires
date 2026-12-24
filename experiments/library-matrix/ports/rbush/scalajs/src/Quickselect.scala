package rbush

import scala.scalajs.js

object Quickselect:
  /** quickselect 3.0.0: rearranges items so that all items in [left, k] are the smallest. */
  def quickselect[T](arr: js.Array[T], k: Int, from: Int, to: Int, compare: js.Function2[T, T, Double]): Unit =
    var left = from
    var right = to
    while right > left do
      if right - left > 600 then
        val n = (right - left + 1).toDouble
        val m = (k - left + 1).toDouble
        val z = math.log(n)
        val s = 0.5 * math.exp(2 * z / 3)
        val sd = 0.5 * math.sqrt(z * s * (n - s) / n) * (if m - n / 2 < 0 then -1 else 1)
        val newLeft = math.max(left, math.floor(k - m * s / n + sd).toInt)
        val newRight = math.min(right, math.floor(k + (n - m) * s / n + sd).toInt)
        quickselect(arr, k, newLeft, newRight, compare)

      val t = arr(k)
      var i = left
      var j = right

      swap(arr, left, k)
      if compare(arr(right), t) > 0 then swap(arr, left, right)

      while i < j do
        swap(arr, i, j)
        i += 1
        j -= 1
        while compare(arr(i), t) < 0 do i += 1
        while compare(arr(j), t) > 0 do j -= 1

      if compare(arr(left), t) == 0 then swap(arr, left, j)
      else
        j += 1
        swap(arr, j, right)

      if j <= k then left = j + 1
      if k <= j then right = j - 1

  private def swap[T](arr: js.Array[T], i: Int, j: Int): Unit =
    val tmp = arr(i)
    arr(i) = arr(j)
    arr(j) = tmp

  /** Sorts an array so that items come in groups of n unsorted items, with groups sorted between each
    * other; combines selection with a binary divide and conquer approach.
    */
  def multiSelect[T](arr: js.Array[T], from: Int, to: Int, n: Int, compare: js.Function2[T, T, Double]): Unit =
    val stack = js.Array(from, to)
    while stack.length > 0 do
      val right = stack.pop()
      val left = stack.pop()

      if right - left > n then
        val mid = left + math.ceil((right - left).toDouble / n / 2).toInt * n
        quickselect(arr, mid, left, right, compare)

        stack.push(left, mid, mid, right)
