// The built-in sorting functions, in ascending order, and the sorted row model.

package main

import (
	"math"
	"strconv"
)

func compareText(a, b string) int {
	if a == b {
		return 0
	}
	if a > b {
		return 1
	}
	return -1
}

func compareNumber(a, b float64) int {
	if a == b {
		return 0
	}
	if a > b {
		return 1
	}
	return -1
}

func compareBasic(a, b *Cell) int {
	switch {
	case a.kind == numberCell && b.kind == numberCell:
		return compareNumber(a.number, b.number)
	case a.kind == textCell && b.kind == textCell:
		return compareText(a.text, b.text)
	case a.kind == undefinedCell && b.kind == undefinedCell:
		return 0
	}
	return -1
}

// sortableText is the text to sort a value by, empty for a value that is neither a text nor a
// finite number.
func sortableText(value *Cell) string {
	if value.kind == undefinedCell || value.kind == numberCell && (math.IsNaN(value.number) || math.IsInf(value.number, 0)) {
		return ""
	}
	return value.String()
}

func isDigit(code byte) bool { return code^48 <= 9 }

func foldCase(code byte) byte {
	if code > 64 && code < 91 {
		return code + 32
	}
	return code
}

// parseDigits is `parseInt` of a run of digits.
func parseDigits(digits string) float64 {
	value, _ := strconv.ParseFloat(digits, 64) // out of range is +Inf, as in JS
	return value
}

func countRemainingChunks(text string, index int) int {
	count, wasDigit := 0, false
	if index > 0 {
		wasDigit = isDigit(text[index-1])
	} else if len(text) > 0 {
		// The first character always starts a chunk.
		count, wasDigit = 1, isDigit(text[0])
		index = 1
	}
	for ; index < len(text); index++ {
		digit := isDigit(text[index])
		if digit != wasDigit {
			count++
		} else if count == 0 {
			return 1
		}
		wasDigit = digit
	}
	return count
}

// compareChunks compares runs of digits as numbers and the other characters one by one.
func compareChunks(a, b string, ignoreCase bool) int {
	ai, bi := 0, 0
	for ai < len(a) && bi < len(b) {
		ac, bc := a[ai], b[bi]
		if !isDigit(ac) {
			if ac != bc {
				if isDigit(bc) {
					if ai > 0 {
						return 1
					}
					return -1
				}
				if ignoreCase {
					if ac > 127 || bc > 127 {
						return compareChunks(toLower(a), toLower(b), false)
					}
					ac, bc = foldCase(ac), foldCase(bc)
				}
				if ac > bc {
					return 1
				}
				if ac < bc {
					return -1
				}
			}
			ai++
			bi++
			continue
		}
		if !isDigit(bc) {
			if ai > 0 {
				return -1
			}
			return 1
		}
		aStart, bStart := ai, bi
		aNumber, bNumber := float64(ac-48), float64(bc-48)
		for ai++; ai < len(a) && isDigit(a[ai]); ai++ {
			aNumber = aNumber*10 + float64(a[ai]-48)
		}
		for bi++; bi < len(b) && isDigit(b[bi]); bi++ {
			bNumber = bNumber*10 + float64(b[bi]-48)
		}
		if aNumber >= 1e15 {
			aNumber = parseDigits(a[aStart:ai])
		}
		if bNumber >= 1e15 {
			bNumber = parseDigits(b[bStart:bi])
		}
		if aNumber > bNumber {
			return 1
		}
		if aNumber < bNumber {
			return -1
		}
	}
	return countRemainingChunks(a, ai) - countRemainingChunks(b, bi)
}

func isSafeIndex(value *Cell) bool {
	return value.kind == numberCell && value.number >= 0 && value.number <= 1<<53-1 &&
		value.number == math.Floor(value.number)
}

func compareAlphanumeric(a, b *Cell) int {
	if isSafeIndex(a) && isSafeIndex(b) {
		return compareNumber(a.number, b.number)
	}
	return compareChunks(sortableText(a), sortableText(b), true)
}

// compareByColumn compares two rows by a column with the column's sorting function.
func compareByColumn(rowA, rowB *Row, column *Column) int {
	a, b := rowA.getValue(column), rowB.getValue(column)
	switch column.sortFn {
	case sortText:
		return compareText(toLower(sortableText(a)), toLower(sortableText(b)))
	case sortAlphanumeric:
		return compareAlphanumeric(a, b)
	}
	return compareBasic(a, b)
}

type resolvedSort struct {
	column *Column
	desc   bool
}

// sorter sorts the rows of one model. It has a merge sort of its own with a direct comparison:
// sort.SliceStable and slices.SortStableFunc rotate blocks in place instead of using a buffer, and
// Array.prototype.sort is a merge sort with one.
type sorter struct {
	sorting  []*resolvedSort
	flatRows []*Row
}

func (s *sorter) compare(rowA, rowB *Row) int {
	for _, entry := range s.sorting {
		column := entry.column
		order := 0
		if column.sortUndefined != 0 {
			aUndefined := rowA.getValue(column).kind == undefinedCell
			bUndefined := rowB.getValue(column).kind == undefinedCell
			if aUndefined && bUndefined {
				continue
			}
			if aUndefined {
				order = column.sortUndefined
			} else if bUndefined {
				order = -column.sortUndefined
			}
		}
		if order == 0 {
			order = compareByColumn(rowA, rowB, column)
		}
		if order != 0 {
			if entry.desc != column.invertSorting {
				return -order
			}
			return order
		}
	}
	return rowA.index - rowB.index
}

func (s *sorter) mergeSort(rows, buffer []*Row, start, end int) {
	if end-start <= 10 {
		for i := start + 1; i < end; i++ {
			row, j := rows[i], i
			for ; j > start && s.compare(rows[j-1], row) > 0; j-- {
				rows[j] = rows[j-1]
			}
			rows[j] = row
		}
		return
	}
	middle := (start + end) / 2
	s.mergeSort(rows, buffer, start, middle)
	s.mergeSort(rows, buffer, middle, end)
	if s.compare(rows[middle-1], rows[middle]) <= 0 {
		return
	}
	for i := start; i < middle; i++ {
		buffer[i] = rows[i]
	}
	left, right, target := start, middle, start
	for ; left < middle && right < end; target++ {
		if s.compare(buffer[left], rows[right]) <= 0 {
			rows[target] = buffer[left]
			left++
		} else {
			rows[target] = rows[right]
			right++
		}
	}
	for ; left < middle; left++ {
		rows[target] = buffer[left]
		target++
	}
}

// sortData returns the sorted rows and whether any row moved or changed.
func (s *sorter) sortData(rows []*Row) ([]*Row, bool) {
	sortedData := append([]*Row{}, rows...)
	s.mergeSort(sortedData, make([]*Row, len(rows)), 0, len(rows))
	changed := false
	for i, row := range sortedData {
		if row != rows[i] {
			changed = true
		}
		flatIndex := len(s.flatRows)
		s.flatRows = append(s.flatRows, row)
		if len(row.subRows) > 0 {
			if sortedSubRows, subRowsChanged := s.sortData(row.subRows); subRowsChanged {
				cloned := row.withSubRows(sortedSubRows)
				sortedData[i] = cloned
				s.flatRows[flatIndex] = cloned
				changed = true
			}
		}
	}
	return sortedData, changed
}

func createSortedRowModel(sorting *Sorting, rowModel *RowModel, columns columnIndex) *RowModel {
	var resolvedSorting []*resolvedSort
	for _, entry := range sorting.entries {
		if column, ok := columns[entry.id]; ok {
			resolvedSorting = append(resolvedSorting, &resolvedSort{column, entry.desc})
		}
	}
	if len(rowModel.rows) == 0 || len(resolvedSorting) == 0 {
		return rowModel
	}
	s := &sorter{sorting: resolvedSorting}
	rows, _ := s.sortData(rowModel.rows)
	return &RowModel{rows, s.flatRows, rowModel.rowsByID}
}
