// quickselect 3.0.0, on items ordered by one axis. The original takes a comparator; here the axis
// is a parameter, because GopherJS compiles every caller of a func value into a resumable state
// machine.

package main

import "math"

type axis int

const (
	byMinX axis = iota
	byMinY
)

// compareItems is compareMinX or compareMinY.
func compareItems(a, b *Item, by axis) float64 {
	if by == byMinX {
		return a.minX - b.minX
	}
	return a.minY - b.minY
}

// quickselect rearranges items so that all items in [left, k] are the smallest.
func quickselect(arr []*Item, k, left, right int, by axis) {
	for right > left {
		if right-left > 600 {
			n := float64(right - left + 1)
			m := float64(k - left + 1)
			z := math.Log(n)
			s := 0.5 * math.Exp(2*z/3)
			sd := 0.5 * math.Sqrt(z*s*(n-s)/n)
			if m-n/2 < 0 {
				sd = -sd
			}
			newLeft := maxInt(left, int(math.Floor(float64(k)-m*s/n+sd)))
			newRight := minInt(right, int(math.Floor(float64(k)+(n-m)*s/n+sd)))
			quickselect(arr, k, newLeft, newRight, by)
		}

		t := arr[k]
		i := left
		j := right

		arr[left], arr[k] = arr[k], arr[left]
		if compareItems(arr[right], t, by) > 0 {
			arr[left], arr[right] = arr[right], arr[left]
		}

		for i < j {
			arr[i], arr[j] = arr[j], arr[i]
			i++
			j--
			for compareItems(arr[i], t, by) < 0 {
				i++
			}
			for compareItems(arr[j], t, by) > 0 {
				j--
			}
		}

		if compareItems(arr[left], t, by) == 0 {
			arr[left], arr[j] = arr[j], arr[left]
		} else {
			j++
			arr[j], arr[right] = arr[right], arr[j]
		}

		if j <= k {
			left = j + 1
		}
		if k <= j {
			right = j - 1
		}
	}
}

// multiSelect sorts an array so that items come in groups of n unsorted items, with groups sorted
// between each other; it combines selection with a binary divide and conquer approach.
func multiSelect(arr []*Item, left, right, n int, by axis) {
	stack := []int{left, right}
	for len(stack) > 0 {
		right = stack[len(stack)-1]
		left = stack[len(stack)-2]
		stack = stack[:len(stack)-2]

		if right-left <= n {
			continue
		}

		mid := left + int(math.Ceil(float64(right-left)/float64(n)/2))*n
		quickselect(arr, mid, left, right, by)

		stack = append(stack, left, mid, mid, right)
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
