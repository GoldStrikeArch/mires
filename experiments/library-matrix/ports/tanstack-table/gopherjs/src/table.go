// The table: its state slices, the memoised pipeline of row models, and the core, expanded and
// paginated models. A slice or a model is "the same" when it is the same pointer.

package main

import (
	"slices"
	"strconv"
)

type RowModel struct {
	rows, flatRows []*Row
	rowsByID       map[string]*Row
}

type ColumnSort struct {
	id   string
	desc bool
}

type ColumnFilter struct {
	id    string
	value FilterValue
}

type (
	Sorting       struct{ entries []ColumnSort }
	ColumnFilters struct{ entries []ColumnFilter }
	Grouping      struct{ ids []string }
	Pagination    struct{ pageIndex, pageSize int }
)

// Expanded is the set of expanded rows: all of them, or those with a true entry.
type Expanded struct {
	all bool
	ids map[string]bool
}

type columnIndex map[string]*Column

func indexColumns(columns []*Column) columnIndex {
	index := columnIndex{}
	for _, column := range columns {
		index[column.id] = column
	}
	return index
}

// memo holds the last result of a function and the inputs it came from.
type memo[R any] struct {
	filled  bool
	a, b, c any
	result  R
}

// stale reports whether the inputs differ from the last ones, and remembers them. The caller then
// stores the new result.
func (m *memo[R]) stale(a, b, c any) bool {
	if m.filled && m.a == a && m.b == b && m.c == c {
		return false
	}
	m.filled, m.a, m.b, m.c = true, a, b, c
	return true
}

type Table struct {
	data          [][]*Cell
	columns       []*Column
	columnsByID   columnIndex
	sorting       *Sorting
	columnFilters *ColumnFilters
	// A string, or nil for no filter. (A struct would do, but GopherJS does not copy a struct that is
	// converted to an interface, so the memo's last input would change with the field.)
	globalFilter any
	grouping     *Grouping
	expanded     *Expanded
	pagination   *Pagination

	leafColumns     memo[[]*Column]
	leafColumnsByID memo[columnIndex]
	core            memo[*RowModel]
	filtered        memo[*RowModel]
	grouped         memo[*RowModel]
	sorted          memo[*RowModel]
	expandedRows    memo[*RowModel]
	paginated       memo[*RowModel]
}

func newTable(data [][]*Cell, columns []*Column, pageSize int) *Table {
	return &Table{
		data:          data,
		columns:       columns,
		columnsByID:   indexColumns(columns),
		sorting:       &Sorting{},
		columnFilters: &ColumnFilters{},
		grouping:      &Grouping{},
		expanded:      &Expanded{},
		pagination:    &Pagination{pageSize: pageSize},
	}
}

// getAllLeafColumns returns the leaf columns in display order: the grouped ones first.
func (t *Table) getAllLeafColumns() []*Column {
	if t.leafColumns.stale(t.grouping, nil, nil) {
		leafColumns := t.columns
		if len(t.grouping.ids) > 0 {
			leafColumns = nil
			for _, id := range t.grouping.ids {
				if column, ok := t.columnsByID[id]; ok {
					leafColumns = append(leafColumns, column)
				}
			}
			for _, column := range t.columns {
				if !slices.Contains(t.grouping.ids, column.id) {
					leafColumns = append(leafColumns, column)
				}
			}
		}
		t.leafColumns.result = leafColumns
	}
	return t.leafColumns.result
}

func (t *Table) getAllLeafColumnsByID() columnIndex {
	leafColumns := t.getAllLeafColumns()
	// The leaf columns are new exactly when the grouping is.
	if t.leafColumnsByID.stale(t.grouping, nil, nil) {
		t.leafColumnsByID.result = indexColumns(leafColumns)
	}
	return t.leafColumnsByID.result
}

// Row models

func (t *Table) getCoreRowModel() *RowModel {
	if t.core.stale(nil, nil, nil) { // the data never changes
		t.core.result = createCoreRowModel(len(t.columns), t.data)
	}
	return t.core.result
}

func (t *Table) getFilteredRowModel() *RowModel {
	rowModel := t.getCoreRowModel()
	if t.filtered.stale(rowModel, t.columnFilters, t.globalFilter) {
		search, _ := t.globalFilter.(string)
		t.filtered.result = createFilteredRowModel(rowModel, t.columnFilters, search, t.getAllLeafColumns(), t.columnsByID)
	}
	return t.filtered.result
}

func (t *Table) getGroupedRowModel() *RowModel {
	rowModel := t.getFilteredRowModel()
	if t.grouped.stale(t.grouping, rowModel, nil) {
		t.grouped.result = createGroupedRowModel(t.grouping, rowModel, len(t.columns), t.columnsByID)
	}
	return t.grouped.result
}

func (t *Table) getSortedRowModel() *RowModel {
	rowModel := t.getGroupedRowModel()
	if t.sorted.stale(t.sorting, rowModel, nil) {
		t.sorted.result = createSortedRowModel(t.sorting, rowModel, t.columnsByID)
	}
	return t.sorted.result
}

func (t *Table) getPrePaginatedRowModel() *RowModel {
	rowModel := t.getSortedRowModel()
	if t.expandedRows.stale(t.expanded, rowModel, nil) {
		t.expandedRows.result = createExpandedRowModel(t.expanded, rowModel)
	}
	return t.expandedRows.result
}

func (t *Table) getRowModel() *RowModel {
	rowModel := t.getPrePaginatedRowModel()
	if t.paginated.stale(rowModel, t.pagination, nil) {
		t.paginated.result = createPaginatedRowModel(rowModel, t.pagination)
	}
	return t.paginated.result
}

func createCoreRowModel(columnCount int, data [][]*Cell) *RowModel {
	model := &RowModel{rowsByID: map[string]*Row{}}
	for i, original := range data {
		row := newRow(columnCount, strconv.Itoa(i), original, i, 0, "")
		model.flatRows = append(model.flatRows, row)
		model.rowsByID[row.id] = row
		model.rows = append(model.rows, row)
	}
	return model
}

func createExpandedRowModel(expanded *Expanded, rowModel *RowModel) *RowModel {
	if len(rowModel.rows) == 0 || !expanded.all && len(expanded.ids) == 0 {
		return rowModel
	}
	return &RowModel{expandRows(rowModel.rows, expanded, nil), rowModel.flatRows, rowModel.rowsByID}
}

// expandRows appends the rows, each with its sub-rows if it is expanded, to result.
func expandRows(rows []*Row, expanded *Expanded, result []*Row) []*Row {
	for _, row := range rows {
		result = append(result, row)
		if len(row.subRows) > 0 && (expanded.all || expanded.ids[row.id]) {
			result = expandRows(row.subRows, expanded, result)
		}
	}
	return result
}

func createPaginatedRowModel(rowModel *RowModel, pagination *Pagination) *RowModel {
	if len(rowModel.rows) == 0 {
		return rowModel
	}
	start := min(pagination.pageSize*pagination.pageIndex, len(rowModel.rows))
	end := min(start+pagination.pageSize, len(rowModel.rows))
	rows := append([]*Row{}, rowModel.rows[start:end]...)
	return &RowModel{rows, flattenRows(rows, map[string]bool{}, nil), rowModel.rowsByID}
}

// flattenRows appends the rows that were not seen before, each with its sub-rows, to result.
func flattenRows(rows []*Row, seen map[string]bool, result []*Row) []*Row {
	for _, row := range rows {
		if seen[row.id] {
			continue
		}
		seen[row.id] = true
		result = append(result, row)
		if len(row.subRows) > 0 {
			result = flattenRows(row.subRows, seen, result)
		}
	}
	return result
}

// Setters: a slice that is equal to the current one leaves the current one in place.

func (t *Table) setSorting(entries []ColumnSort) {
	if !slices.Equal(t.sorting.entries, entries) {
		t.sorting = &Sorting{entries}
	}
}

func (t *Table) setColumnFilters(updated []ColumnFilter) {
	columns := t.getAllLeafColumnsByID()
	var entries []ColumnFilter
	for _, entry := range updated {
		if _, ok := columns[entry.id]; !ok || !entry.value.autoRemove() {
			entries = append(entries, entry)
		}
	}
	if !slices.Equal(t.columnFilters.entries, entries) {
		t.columnFilters = &ColumnFilters{entries}
	}
}

// setGlobalFilter takes a string, or nil for no filter.
func (t *Table) setGlobalFilter(filter any) { t.globalFilter = filter }

func (t *Table) setGrouping(ids []string) {
	if !slices.Equal(t.grouping.ids, ids) {
		t.grouping = &Grouping{ids}
	}
}

// setExpanded replaces the expanded state without a comparison, as upstream, where only `true` on
// `true` is no change.
func (t *Table) setExpanded(expanded *Expanded) {
	if !t.expanded.all || !expanded.all {
		t.expanded = expanded
	}
}

func (t *Table) setPagination(pagination Pagination) {
	if *t.pagination != pagination {
		t.pagination = &pagination
	}
}
