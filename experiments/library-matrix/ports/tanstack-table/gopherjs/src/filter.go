// The built-in filter functions with their resolvers, and the filtered row model.

package main

import (
	"math"
	"strings"
)

type filterKind uint8

const (
	searchFilter filterKind = iota
	rangeFilter
)

// FilterValue is a search text or a range of numbers.
type FilterValue struct {
	kind     filterKind
	text     string
	min, max float64
}

// autoRemove reports whether a filter with this value does nothing and is not kept in the state.
func (v FilterValue) autoRemove() bool { return v.kind == searchFilter && v.text == "" }

// resolvedFilter is a filter whose value was normalised once, before any row is tested.
type resolvedFilter struct {
	column   *Column
	filterFn filterFn
	value    FilterValue
}

func resolveFilter(column *Column, fn filterFn, value FilterValue) *resolvedFilter {
	switch {
	case value.kind == searchFilter && fn != inNumberRange:
		value.text = toLower(value.text)
	case value.kind == rangeFilter && fn == inNumberRange:
		if math.IsNaN(value.min) {
			value.min = math.Inf(-1)
		}
		if math.IsNaN(value.max) {
			value.max = math.Inf(1)
		}
		if value.min > value.max {
			value.min, value.max = value.max, value.min
		}
	}
	return &resolvedFilter{column, fn, value}
}

func (f *resolvedFilter) test(row *Row) bool {
	value := row.getValue(f.column)
	if f.filterFn == inNumberRange {
		return f.value.kind == rangeFilter && value.kind == numberCell &&
			value.number >= f.value.min && value.number <= f.value.max
	}
	if value.kind == undefinedCell || f.value.kind != searchFilter {
		return false
	}
	text := toLower(value.String())
	switch f.filterFn {
	case includesString:
		return strings.Contains(text, f.value.text)
	case startsWith:
		return strings.HasPrefix(text, f.value.text)
	}
	return text == f.value.text
}

func (f *resolvedFilter) mark(row *Row) filterMark {
	if f.test(row) {
		return passed
	}
	return failed
}

func resetFilters(row *Row, columnCount int) {
	row.columnFilters = make([]filterMark, columnCount+1)
	row.columnFiltersMeta = make([]*Cell, columnCount)
}

// createFilteredRowModel takes the leaf columns in display order; no global filter is empty.
func createFilteredRowModel(rowModel *RowModel, columnFilters *ColumnFilters, globalFilter string, leafColumns []*Column, columns columnIndex) *RowModel {
	columnCount := len(leafColumns)
	if len(rowModel.rows) == 0 || len(columnFilters.entries) == 0 && globalFilter == "" {
		for _, row := range rowModel.flatRows {
			resetFilters(row, columnCount)
		}
		return rowModel
	}

	var resolvedColumnFilters, resolvedGlobalFilters []*resolvedFilter
	var filterableSlots []int
	for _, entry := range columnFilters.entries {
		if column, ok := columns[entry.id]; ok {
			resolvedColumnFilters = append(resolvedColumnFilters, resolveFilter(column, column.filterFn, entry.value))
			filterableSlots = append(filterableSlots, column.index)
		}
	}
	globalSlot := columnCount
	if globalFilter != "" {
		for _, column := range leafColumns {
			if column.enableGlobalFilter {
				value := FilterValue{kind: searchFilter, text: globalFilter}
				resolvedGlobalFilters = append(resolvedGlobalFilters, resolveFilter(column, includesString, value))
			}
		}
		if len(resolvedGlobalFilters) > 0 {
			filterableSlots = append(filterableSlots, globalSlot)
		}
	}

	for _, row := range rowModel.flatRows {
		resetFilters(row, columnCount)
		for _, filter := range resolvedColumnFilters {
			row.columnFilters[filter.column.index] = filter.mark(row)
		}
		for _, filter := range resolvedGlobalFilters {
			mark := filter.mark(row)
			row.columnFilters[globalSlot] = mark
			if mark == passed {
				break
			}
		}
	}

	f := &rootFilter{filterableSlots: filterableSlots, columnCount: columnCount, rowsByID: map[string]*Row{}}
	rows := f.filterRows(rowModel.rows, 0)
	return &RowModel{rows, f.flatRows, f.rowsByID}
}

const maxLeafRowFilterDepth = 100

// rootFilter keeps the rows that no filter rejected, from the root down.
type rootFilter struct {
	filterableSlots []int
	columnCount     int
	flatRows        []*Row
	rowsByID        map[string]*Row
}

func (f *rootFilter) passes(row *Row) bool {
	for _, slot := range f.filterableSlots {
		if row.columnFilters[slot] == failed {
			return false
		}
	}
	return true
}

func (f *rootFilter) filterRows(rows []*Row, depth int) []*Row {
	var filteredRows []*Row
	for _, row := range rows {
		if !f.passes(row) {
			continue
		}
		if len(row.subRows) > 0 && depth < maxLeafRowFilterDepth {
			newRow := newRow(f.columnCount, row.id, row.original, row.index, row.depth, row.parentID)
			newRow.columnFilters = row.columnFilters
			newRow.columnFiltersMeta = row.columnFiltersMeta
			filteredRows = append(filteredRows, newRow)
			f.flatRows = append(f.flatRows, newRow)
			f.rowsByID[newRow.id] = newRow
			newRow.subRows = f.filterRows(row.subRows, depth+1)
		} else {
			filteredRows = append(filteredRows, row)
			f.flatRows = append(f.flatRows, row)
			f.rowsByID[row.id] = row
			if len(row.subRows) > 0 {
				f.addSubRows(row.subRows)
			}
		}
	}
	return filteredRows
}

func (f *rootFilter) addSubRows(rows []*Row) {
	for _, row := range rows {
		f.flatRows = append(f.flatRows, row)
		f.rowsByID[row.id] = row
		if len(row.subRows) > 0 {
			f.addSubRows(row.subRows)
		}
	}
}
