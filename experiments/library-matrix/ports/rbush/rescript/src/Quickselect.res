// quickselect 3.0.0: rearranges items so that all items in [left, k] are the smallest.

let swap = (arr, i, j) => {
  let tmp = arr->Array.getUnsafe(i)
  arr->Array.setUnsafe(i, arr->Array.getUnsafe(j))
  arr->Array.setUnsafe(j, tmp)
}

let rec quickselect = (arr: array<'a>, k, left, right, compare: ('a, 'a) => float) => {
  let left = ref(left)
  let right = ref(right)
  while right.contents > left.contents {
    if right.contents - left.contents > 600 {
      let n = Int.toFloat(right.contents - left.contents + 1)
      let m = Int.toFloat(k - left.contents + 1)
      let z = Math.log(n)
      let s = 0.5 *. Math.exp(2. *. z /. 3.)
      let sd = 0.5 *. Math.sqrt(z *. s *. (n -. s) /. n) *. (m -. n /. 2. < 0. ? -1. : 1.)
      let kf = Int.toFloat(k)
      let newLeft = Math.Int.max(left.contents, Math.Int.floor(kf -. m *. s /. n +. sd))
      let newRight = Math.Int.min(right.contents, Math.Int.floor(kf +. (n -. m) *. s /. n +. sd))
      quickselect(arr, k, newLeft, newRight, compare)
    }

    let t = arr->Array.getUnsafe(k)
    let i = ref(left.contents)
    let j = ref(right.contents)

    swap(arr, left.contents, k)
    if compare(arr->Array.getUnsafe(right.contents), t) > 0. {
      swap(arr, left.contents, right.contents)
    }

    while i.contents < j.contents {
      swap(arr, i.contents, j.contents)
      i := i.contents + 1
      j := j.contents - 1
      while compare(arr->Array.getUnsafe(i.contents), t) < 0. {
        i := i.contents + 1
      }
      while compare(arr->Array.getUnsafe(j.contents), t) > 0. {
        j := j.contents - 1
      }
    }

    if compare(arr->Array.getUnsafe(left.contents), t) === 0. {
      swap(arr, left.contents, j.contents)
    } else {
      j := j.contents + 1
      swap(arr, j.contents, right.contents)
    }

    if j.contents <= k {
      left := j.contents + 1
    }
    if k <= j.contents {
      right := j.contents - 1
    }
  }
}

/**
 * Sorts an array so that items come in groups of n unsorted items, with groups sorted between
 * each other; combines selection with a binary divide and conquer approach.
 */
let multiSelect = (arr, left, right, n, compare) => {
  let stack = [left, right]
  while Array.length(stack) > 0 {
    let right = stack->Array.pop->Option.getUnsafe
    let left = stack->Array.pop->Option.getUnsafe
    if right - left > n {
      let mid = left + Math.Int.ceil(Int.toFloat(right - left) /. Int.toFloat(n) /. 2.) * n
      quickselect(arr, mid, left, right, compare)
      stack->Array.pushMany([left, mid, mid, right])
    }
  }
}
