// quickselect 3.0.0: rearranges items so that all items in [left, k] are the smallest.

package rbush

import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.sqrt

typealias Compare<T> = (T, T) -> Double

fun <T> quickselect(arr: Array<T>, k: Int, from: Int, to: Int, compare: Compare<T>) {
    var left = from
    var right = to
    while (right > left) {
        if (right - left > 600) {
            val n = (right - left + 1).toDouble()
            val m = (k - left + 1).toDouble()
            val z = ln(n)
            val s = 0.5 * exp(2 * z / 3)
            val sd = 0.5 * sqrt(z * s * (n - s) / n) * (if (m - n / 2 < 0) -1 else 1)
            val newLeft = maxOf(left, floor(k - m * s / n + sd).toInt())
            val newRight = minOf(right, floor(k + (n - m) * s / n + sd).toInt())
            quickselect(arr, k, newLeft, newRight, compare)
        }

        val t = arr[k]
        var i = left
        var j = right

        swap(arr, left, k)
        if (compare(arr[right], t) > 0) swap(arr, left, right)

        while (i < j) {
            swap(arr, i, j)
            i++
            j--
            while (compare(arr[i], t) < 0) i++
            while (compare(arr[j], t) > 0) j--
        }

        if (compare(arr[left], t) == 0.0) {
            swap(arr, left, j)
        } else {
            j++
            swap(arr, j, right)
        }

        if (j <= k) left = j + 1
        if (k <= j) right = j - 1
    }
}

private fun <T> swap(arr: Array<T>, i: Int, j: Int) {
    val tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp
}

/**
 * Sorts an array so that items come in groups of n unsorted items, with groups sorted between each
 * other; combines selection with a binary divide and conquer approach.
 */
fun <T> multiSelect(arr: Array<T>, from: Int, to: Int, n: Int, compare: Compare<T>) {
    val stack = arrayListOf(from, to)
    while (stack.size > 0) {
        val right = stack.removeAt(stack.size - 1)
        val left = stack.removeAt(stack.size - 1)

        if (right - left <= n) continue

        val mid = left + ceil((right - left).toDouble() / n / 2).toInt() * n
        quickselect(arr, mid, left, right, compare)

        stack.add(left)
        stack.add(mid)
        stack.add(mid)
        stack.add(right)
    }
}
