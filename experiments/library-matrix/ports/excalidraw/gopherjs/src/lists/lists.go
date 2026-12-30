// Package lists has what the slices package of Go 1.21 does not.
package lists

func Concat[T any](lists ...[]T) []T {
	size := 0
	for _, list := range lists {
		size += len(list)
	}
	all := make([]T, 0, size)
	for _, list := range lists {
		all = append(all, list...)
	}
	return all
}

func Filter[T any](list []T, keep func(T) bool) []T {
	var kept []T
	for _, value := range list {
		if keep(value) {
			kept = append(kept, value)
		}
	}
	return kept
}
