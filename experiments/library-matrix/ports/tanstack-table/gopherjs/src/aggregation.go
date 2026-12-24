// The built-in aggregation functions. Those that upstream can merge take the results of sub-groups.

package main

import (
	"math"
	"slices"
)

func (g *Group) aggregate(column *Column) *Cell {
	switch column.aggregationFn {
	case aggregateSum:
		if g.canMerge(column) {
			return sumResults(g.subRowResults(column))
		}
		return sumRows(g.rows, column)
	case aggregateMean:
		return mean(g.rows, column)
	case aggregateMedian:
		return medianOfRows(g.rows, column)
	case aggregateMax:
		if g.canMerge(column) {
			return maxResult(g.subRowResults(column))
		}
		return maxOfRows(g.rows, column)
	case aggregateCount:
		if g.canMerge(column) {
			return sumResults(g.subRowResults(column))
		}
		return number(float64(len(g.rows)))
	case aggregateUniqueCount:
		return uniqueCount(g.rows, column)
	case aggregateFirst:
		if g.canMerge(column) {
			return g.subRowResults(column)[0]
		}
		if len(g.rows) > 0 {
			return g.rows[0].getValue(column)
		}
	}
	return undefined
}

// canMerge reports whether the sub-rows are groups by another column, whose own results can be
// merged.
func (g *Group) canMerge(column *Column) bool {
	for _, row := range g.subRows {
		if row.group == nil || row.group.groupingColumn.index == column.index {
			return false
		}
	}
	return len(g.subRows) > 0
}

func (g *Group) subRowResults(column *Column) []*Cell {
	var results []*Cell
	for _, row := range g.subRows {
		results = append(results, row.getValue(column))
	}
	return results
}

func sumResults(results []*Cell) *Cell {
	sum := 0.0
	for _, value := range results {
		if value.kind == numberCell {
			sum += value.number
		}
	}
	return number(sum)
}

func sumRows(rows []*Row, column *Column) *Cell {
	sum := 0.0
	for _, row := range rows {
		if value := row.getValue(column); value.kind == numberCell {
			sum += value.number
		}
	}
	return number(sum)
}

func mean(rows []*Row, column *Column) *Cell {
	count, sum := 0, 0.0
	for _, row := range rows {
		value := row.getValue(column)
		if value.kind == undefinedCell {
			continue
		}
		if n := value.toNumber(); !math.IsNaN(n) {
			count++
			sum += n
		}
	}
	if count == 0 {
		return undefined
	}
	return number(sum / float64(count))
}

// larger is the larger of a running maximum and a value; only numbers count.
func larger(max, value *Cell) *Cell {
	if value.kind != numberCell || max.kind == numberCell && value.number <= max.number {
		return max
	}
	return value
}

func maxResult(results []*Cell) *Cell {
	max := undefined
	for _, value := range results {
		max = larger(max, value)
	}
	return max
}

func maxOfRows(rows []*Row, column *Column) *Cell {
	max := undefined
	for _, row := range rows {
		max = larger(max, row.getValue(column))
	}
	return max
}

func uniqueCount(rows []*Row, column *Column) *Cell {
	values := map[Cell]struct{}{}
	for _, row := range rows {
		values[*row.getValue(column)] = struct{}{}
	}
	return number(float64(len(values)))
}

func medianOfRows(rows []*Row, column *Column) *Cell {
	var values []float64
	for _, row := range rows {
		if value := row.getValue(column); value.kind == numberCell {
			values = append(values, value.number)
		}
	}
	if len(values) == 0 {
		return undefined
	}
	return number(median(values))
}

// median is the bounded quickselect.
func median(values []float64) float64 {
	mid := len(values) / 2
	odd := len(values)%2 == 1
	left, right := 0, len(values)-1
	budget := len(values) * 8
	for _, value := range values {
		if math.IsNaN(value) {
			budget = 0
			break
		}
	}
	for left < right {
		budget -= right - left + 1
		if budget < 0 {
			slices.Sort(values)
			if odd {
				return values[mid]
			}
			return (values[mid-1] + values[mid]) / 2
		}
		pivot := values[(left+right)/2]
		i, j := left, right
		for i <= j {
			for values[i] < pivot {
				i++
			}
			for values[j] > pivot {
				j--
			}
			if i <= j {
				values[i], values[j] = values[j], values[i]
				i++
				j--
			}
		}
		if mid <= j {
			right = j
		} else if mid >= i {
			left = i
		} else {
			break
		}
	}
	if odd {
		return values[mid]
	}
	lower := values[0]
	for _, value := range values[1:mid] {
		if value > lower {
			lower = value
		}
	}
	return (lower + values[mid]) / 2
}
