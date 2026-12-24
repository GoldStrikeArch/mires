package main

// comparator orders the items of a sort. As a type parameter it is called directly; the sort package
// goes through a function value or an interface.
type comparator[T any] interface {
	compare(a, b T) int
}

const insertionLimit = 16

// stableSort is a merge sort with insertion sort for short ranges.
func stableSort[T any, C comparator[T]](items []T, by C) {
	if len(items) <= insertionLimit {
		insertionSort(items, 0, len(items), by)
		return
	}
	source := make([]T, len(items))
	copy(source, items)
	mergeSort(items, source, 0, len(items), by)
}

func insertionSort[T any, C comparator[T]](items []T, start, end int, by C) {
	for i := start + 1; i < end; i++ {
		item := items[i]
		j := i - 1
		for j >= start && by.compare(items[j], item) > 0 {
			items[j+1] = items[j]
			j--
		}
		items[j+1] = item
	}
}

// mergeSort sorts target[start:end]; source holds the same items in that range and is overwritten.
func mergeSort[T any, C comparator[T]](target, source []T, start, end int, by C) {
	if end-start <= insertionLimit {
		insertionSort(target, start, end, by)
		return
	}
	middle := (start + end) >> 1
	mergeSort(source, target, start, middle, by)
	mergeSort(source, target, middle, end, by)
	i, j := start, middle
	for k := start; k < end; k++ {
		if j >= end || i < middle && by.compare(source[i], source[j]) <= 0 {
			target[k] = source[i]
			i++
		} else {
			target[k] = source[j]
			j++
		}
	}
}
