// The grouped row model.

package main

import "strconv"

func resetRowRelationships(rows []*Row, depth int, parentID string) {
	for _, row := range rows {
		row.depth = depth
		row.parentID = parentID
		if len(row.subRows) > 0 {
			resetRowRelationships(row.subRows, depth+1, row.id)
		}
	}
}

// collectLeafRows appends the leaf rows below rows to result.
func collectLeafRows(rows, result []*Row) []*Row {
	for _, row := range rows {
		if len(row.subRows) > 0 {
			result = collectLeafRows(row.subRows, result)
		} else {
			result = append(result, row)
		}
	}
	return result
}

func createGroupedRowModel(grouping *Grouping, rowModel *RowModel, columnCount int, columns columnIndex) *RowModel {
	if len(rowModel.rows) == 0 || len(grouping.ids) == 0 {
		resetRowRelationships(rowModel.rows, 0, "")
		return rowModel
	}
	var existingGrouping []*Column
	for _, id := range grouping.ids {
		if column, ok := columns[id]; ok {
			existingGrouping = append(existingGrouping, column)
		}
	}
	g := &grouper{
		grouping:       existingGrouping,
		sourceRowsByID: rowModel.rowsByID,
		columnCount:    columnCount,
		rowsByID:       map[string]*Row{},
		indexed:        true,
	}
	rows := g.groupUpRecursively(rowModel.rows, 0, "")
	return &RowModel{rows, g.flatRows, g.rowsByID}
}

type grouper struct {
	grouping       []*Column
	sourceRowsByID map[string]*Row
	columnCount    int
	flatRows       []*Row
	rowsByID       map[string]*Row
	// Whether the rows of the first level are the source rows in order, ungrouped and complete.
	indexed bool
}

// groupRows are the rows with one value of the grouping column.
type groupRows struct {
	key, id    string
	rows       []*Row
	hasSubRows bool
}

// appendRows adds rows and what is below them to the model, and the leaf rows to leaves unless nil.
func (g *grouper) appendRows(rows []*Row, depth int, parentID string, leaves *[]*Row) []*Row {
	for _, row := range rows {
		row.depth = depth
		if parentID != "" {
			row.parentID = parentID
		}
		g.flatRows = append(g.flatRows, row)
		g.rowsByID[row.id] = row
		if len(row.subRows) > 0 {
			row.subRows = g.appendRows(row.subRows, depth+1, "", leaves)
		} else if leaves != nil {
			*leaves = append(*leaves, row)
		}
	}
	return append([]*Row{}, rows...)
}

func (g *grouper) groupUpRecursively(rows []*Row, depth int, parentID string) []*Row {
	if depth >= len(g.grouping) {
		return g.appendRows(rows, depth, "", nil)
	}
	column := g.grouping[depth]
	var groups []*groupRows // in the order of their first rows
	groupsByKey := map[string]*groupRows{}
	for i, row := range rows {
		if depth == 0 && g.indexed {
			id := strconv.Itoa(i)
			if g.sourceRowsByID[id] == row {
				g.rowsByID[id] = row
			} else {
				g.indexed = false
			}
		}
		key := row.getValue(column).String()
		group := groupsByKey[key]
		if group == nil {
			id := column.id + ":" + key
			if parentID != "" {
				id = parentID + ">" + id
			}
			group = &groupRows{key: key, id: id}
			groupsByKey[key] = group
			groups = append(groups, group)
		}
		group.rows = append(group.rows, row)
		if len(row.subRows) > 0 {
			group.hasSubRows = true
			g.indexed = false
		}
	}
	var result []*Row
	for i, group := range groups {
		result = append(result, g.groupRow(group, i, column, depth, parentID))
	}
	return result
}

func (g *grouper) groupRow(group *groupRows, index int, column *Column, depth int, parentID string) *Row {
	flatIndex := len(g.flatRows)
	g.flatRows = append(g.flatRows, nil) // a slot for the group's own row
	leafRows := group.rows
	var subRows []*Row
	switch {
	case depth+1 < len(g.grouping):
		subRows = g.groupUpRecursively(group.rows, depth+1, group.id)
		if group.hasSubRows {
			leafRows = collectLeafRows(group.rows, nil)
		}
	case g.indexed:
		subRows = append([]*Row{}, group.rows...)
		for _, row := range group.rows {
			row.depth = depth + 1
			row.parentID = group.id
			g.flatRows = append(g.flatRows, row)
		}
	case group.hasSubRows:
		var leaves []*Row
		subRows = g.appendRows(group.rows, depth+1, group.id, &leaves)
		leafRows = leaves
	default:
		subRows = g.appendRows(group.rows, depth+1, group.id, nil)
	}
	row := newRow(g.columnCount, group.id, leafRows[0].original, index, depth, parentID)
	row.subRows = subRows
	row.group = &Group{
		groupingColumn: column,
		groupingValue:  group.key,
		leafRows:       leafRows,
		grouping:       g.grouping,
		depth:          depth,
		rows:           group.rows,
		subRows:        subRows,
		valuesCache:    row.valuesCache,
	}
	g.flatRows[flatIndex] = row
	g.rowsByID[group.id] = row
	return row
}
