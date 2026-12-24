// Columns, rows and `row.getValue`.

package main

type sortFn uint8

const (
	sortText sortFn = iota
	sortAlphanumeric
	sortBasic
)

type filterFn uint8

const (
	includesString filterFn = iota
	startsWith
	equalsString
	inNumberRange
)

type aggregationFn uint8

const (
	aggregateSum aggregationFn = iota
	aggregateMean
	aggregateMedian
	aggregateMax
	aggregateCount
	aggregateUniqueCount
	aggregateFirst
)

// Column is a column definition. index is its slot in the data rows and in the caches.
type Column struct {
	index              int
	id                 string
	sortFn             sortFn
	filterFn           filterFn
	aggregationFn      aggregationFn
	enableGlobalFilter bool
	// The order of an undefined value against a defined one, 0 to leave it to sortFn.
	sortUndefined int
	invertSorting bool
}

// filterMark says whether a row passes a filter.
type filterMark uint8

const (
	untested filterMark = iota
	passed
	failed
)

type Row struct {
	id                  string
	index               int
	original            []*Cell
	depth               int
	parentID            string // empty for a row without a parent
	subRows             []*Row
	valuesCache         []*Cell
	uniqueValuesCache   [][]*Cell
	groupingValuesCache []*Cell
	columnFilters       []filterMark // one per column, and the global filter's in the last slot
	columnFiltersMeta   []*Cell
	group               *Group // nil for a row that is not a group
}

func newRow(columnCount int, id string, original []*Cell, index, depth int, parentID string) *Row {
	return &Row{
		id:                  id,
		index:               index,
		original:            original,
		depth:               depth,
		parentID:            parentID,
		valuesCache:         make([]*Cell, columnCount),
		uniqueValuesCache:   make([][]*Cell, columnCount),
		groupingValuesCache: make([]*Cell, columnCount),
		columnFilters:       make([]filterMark, columnCount+1),
		columnFiltersMeta:   make([]*Cell, columnCount),
	}
}

// withSubRows returns a copy with other sub-rows, which shares everything else.
func (r *Row) withSubRows(subRows []*Row) *Row {
	clone := *r
	clone.subRows = subRows
	return &clone
}

func (r *Row) getValue(column *Column) *Cell {
	if r.group != nil {
		return r.group.getValue(column)
	}
	value := r.valuesCache[column.index]
	if value == nil {
		value = r.original[column.index]
		r.valuesCache[column.index] = value
	}
	return value
}

// Group is what makes a row a group. A sorted clone of the row shares it.
type Group struct {
	groupingColumn *Column
	groupingValue  string
	leafRows       []*Row
	grouping       []*Column
	depth          int
	rows           []*Row // the rows of the group before the next level of grouping
	subRows        []*Row // the sub-rows as grouped, not as sorted
	valuesCache    []*Cell
	// Allocated by the first aggregation.
	aggregationValuesCache []*Cell
}

func (g *Group) getValue(column *Column) *Cell {
	if index := g.groupingIndex(column); index != -1 && index <= g.depth {
		value := g.valuesCache[column.index]
		if value == nil {
			value = g.rows[0].getValue(column)
			g.valuesCache[column.index] = value
		}
		return value
	}
	if g.aggregationValuesCache == nil {
		g.aggregationValuesCache = make([]*Cell, len(g.valuesCache))
	}
	value := g.aggregationValuesCache[column.index]
	if value == nil {
		value = g.aggregate(column)
		g.aggregationValuesCache[column.index] = value
	}
	return value
}

func (g *Group) groupingIndex(column *Column) int {
	for i, grouped := range g.grouping {
		if grouped.index == column.index {
			return i
		}
	}
	return -1
}
