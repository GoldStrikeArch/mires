// The row models. Each function computes one model from its inputs; Table memoises them.

package table

import kotlin.math.min

class RowModel(val rows: ArrayList<Row>, val flatRows: ArrayList<Row>, val rowsById: HashMap<String, Row>)

data class ColumnSort(val id: String, val desc: Boolean)
data class ColumnFilter(val id: String, val value: FilterValue)
data class Pagination(val pageIndex: Int, val pageSize: Int)

/** The expanded rows: all of them, or those with an id in [Rows.ids]. */
sealed interface Expanded {
    object All : Expanded
    class Rows(val ids: HashMap<String, Boolean>) : Expanded
}

internal fun createCoreRowModel(columnCount: Int, data: ArrayList<Array<Cell>>): RowModel {
    val rows = ArrayList<Row>()
    val flatRows = ArrayList<Row>()
    val rowsById = HashMap<String, Row>()
    for (i in 0 until data.size) {
        val row = createRow(columnCount, i.toString(), data[i], i, 0, null)
        flatRows.add(row)
        rowsById[row.id] = row
        rows.add(row)
    }
    return RowModel(rows, flatRows, rowsById)
}

// Filtering

private class ResolvedFilter(val column: Column, val filterFn: FilterFn, value: FilterValue) {
    val value = resolveFilterValue(filterFn, value)
}

private const val MAX_LEAF_ROW_FILTER_DEPTH = 100

private fun resetFilters(row: Row, columnCount: Int) {
    row.columnFilters = filterSlots(columnCount)
    row.columnFiltersMeta = slots(columnCount)
}

/** [leafColumns] are the columns in display order. */
internal fun createFilteredRowModel(
    rowModel: RowModel,
    columnFilters: ArrayList<ColumnFilter>,
    globalFilter: String?,
    leafColumns: ArrayList<Column>,
    getColumn: (String) -> Column?,
): RowModel {
    val columnCount = leafColumns.size
    val flatRows = rowModel.flatRows
    if (rowModel.rows.isEmpty() || (columnFilters.isEmpty() && globalFilter.isNullOrEmpty())) {
        for (i in 0 until flatRows.size) resetFilters(flatRows[i], columnCount)
        return rowModel
    }

    val resolvedColumnFilters = ArrayList<ResolvedFilter>()
    val filterableSlots = ArrayList<Int>()
    for ((id, value) in columnFilters) {
        val column = getColumn(id) ?: continue
        resolvedColumnFilters.add(ResolvedFilter(column, column.filterFn, value))
        filterableSlots.add(column.index)
    }
    val resolvedGlobalFilters = ArrayList<ResolvedFilter>()
    val globalSlot = columnCount
    if (!globalFilter.isNullOrEmpty()) {
        for (column in leafColumns) {
            if (!column.enableGlobalFilter) continue
            resolvedGlobalFilters.add(
                ResolvedFilter(column, FilterFn.IncludesString, FilterValue.Search(globalFilter)),
            )
        }
        if (resolvedGlobalFilters.size > 0) filterableSlots.add(globalSlot)
    }

    for (i in 0 until flatRows.size) {
        val row = flatRows[i]
        resetFilters(row, columnCount)
        for (j in 0 until resolvedColumnFilters.size) {
            val filter = resolvedColumnFilters[j]
            row.columnFilters[filter.column.index] = testFilter(filter.filterFn, row, filter.column, filter.value)
        }
        if (resolvedGlobalFilters.size > 0) {
            var passes = false
            for (j in 0 until resolvedGlobalFilters.size) {
                val filter = resolvedGlobalFilters[j]
                if (testFilter(filter.filterFn, row, filter.column, filter.value)) {
                    passes = true
                    break
                }
            }
            row.columnFilters[globalSlot] = passes
        }
    }

    return filterRowModelFromRoot(rowModel.rows, columnCount) { row ->
        var passes = true
        for (i in 0 until filterableSlots.size) {
            if (row.columnFilters[filterableSlots[i]] == false) {
                passes = false
                break
            }
        }
        passes
    }
}

private fun filterRowModelFromRoot(
    rowsToFilter: ArrayList<Row>, columnCount: Int, filterRow: (Row) -> Boolean,
): RowModel {
    val flatRows = ArrayList<Row>()
    val rowsById = HashMap<String, Row>()

    fun recurse(rows: ArrayList<Row>, depth: Int): ArrayList<Row> {
        val filteredRows = ArrayList<Row>()
        for (i in 0 until rows.size) {
            val row = rows[i]
            if (!filterRow(row)) continue
            if (row.subRows.size > 0 && depth < MAX_LEAF_ROW_FILTER_DEPTH) {
                val newRow = createRow(columnCount, row.id, row.original, row.index, row.depth, row.parentId)
                newRow.columnFilters = row.columnFilters
                newRow.columnFiltersMeta = row.columnFiltersMeta
                filteredRows.add(newRow)
                flatRows.add(newRow)
                rowsById[newRow.id] = newRow
                newRow.subRows = recurse(row.subRows, depth + 1)
            } else {
                filteredRows.add(row)
                flatRows.add(row)
                rowsById[row.id] = row
                if (row.subRows.size > 0) addSubRowsToFlatArrays(row.subRows, flatRows, rowsById)
            }
        }
        return filteredRows
    }

    return RowModel(recurse(rowsToFilter, 0), flatRows, rowsById)
}

private fun addSubRowsToFlatArrays(
    subRows: ArrayList<Row>, flatRows: ArrayList<Row>, rowsById: HashMap<String, Row>,
) {
    for (row in subRows) {
        flatRows.add(row)
        rowsById[row.id] = row
        if (row.subRows.size > 0) addSubRowsToFlatArrays(row.subRows, flatRows, rowsById)
    }
}

// Grouping

private class GroupRows(val key: String, val id: String, val rows: ArrayList<Row>) {
    var hasSubRows = false
}

private fun resetRowRelationships(rows: ArrayList<Row>, depth: Int, parentId: String?) {
    for (i in 0 until rows.size) {
        val row = rows[i]
        row.depth = depth
        row.parentId = parentId
        if (row.subRows.size > 0) resetRowRelationships(row.subRows, depth + 1, row.id)
    }
}

/** Appends the leaf rows below [rows]. */
private fun collectLeafRows(rows: ArrayList<Row>, result: ArrayList<Row>) {
    for (row in rows) {
        if (row.subRows.size > 0) collectLeafRows(row.subRows, result) else result.add(row)
    }
}

internal fun createGroupedRowModel(
    grouping: List<String>, rowModel: RowModel, columnCount: Int, getColumn: (String) -> Column?,
): RowModel {
    if (rowModel.rows.isEmpty() || grouping.isEmpty()) {
        resetRowRelationships(rowModel.rows, 0, null)
        return rowModel
    }
    val existingGrouping = grouping.mapNotNullTo(ArrayList()) { getColumn(it) }
    val grouper = Grouper(existingGrouping, rowModel.rowsById, columnCount)
    val rows = grouper.groupUpRecursively(rowModel.rows, 0, null)
    return RowModel(rows, grouper.flatRows, grouper.rowsById)
}

private class Grouper(
    private val grouping: ArrayList<Column>,
    private val sourceRowsById: HashMap<String, Row>,
    private val columnCount: Int,
) {
    val flatRows = ArrayList<Row>()
    val rowsById = HashMap<String, Row>()

    /** Whether the rows of the first level are the source rows in order, ungrouped and complete. */
    private var indexed = true

    private fun appendRows(
        rows: ArrayList<Row>, depth: Int, parentId: String?, leaves: ArrayList<Row>?,
    ): ArrayList<Row> {
        for (i in 0 until rows.size) {
            val row = rows[i]
            row.depth = depth
            if (parentId != null) row.parentId = parentId
            flatRows.add(row)
            rowsById[row.id] = row
            if (row.subRows.size > 0) {
                row.subRows = appendRows(row.subRows, depth + 1, null, leaves)
            } else {
                leaves?.add(row)
            }
        }
        return ArrayList(rows)
    }

    fun groupUpRecursively(rows: ArrayList<Row>, depth: Int, parentId: String?): ArrayList<Row> {
        if (depth >= grouping.size) return appendRows(rows, depth, null, null)
        val column = grouping[depth]
        val groups = ArrayList<GroupRows>()
        val groupsByKey = HashMap<String, GroupRows>()
        for (i in 0 until rows.size) {
            val row = rows[i]
            if (depth == 0 && indexed) {
                val id = i.toString()
                if (sourceRowsById[id] === row) rowsById[id] = row else indexed = false
            }
            val key = cellToString(row.getValue(column))
            var group = groupsByKey[key]
            if (group == null) {
                val id = "${column.id}:$key"
                group = GroupRows(key, if (parentId != null) "$parentId>$id" else id, ArrayList())
                groupsByKey[key] = group
                groups.add(group)
            }
            group.rows.add(row)
            if (row.subRows.size > 0) {
                group.hasSubRows = true
                indexed = false
            }
        }
        val groupRows = ArrayList<Row>()
        for (group in groups) groupRows.add(createGroupRow(group, groupRows.size, column, depth, parentId))
        return groupRows
    }

    private fun createGroupRow(group: GroupRows, index: Int, column: Column, depth: Int, parentId: String?): Row {
        val id = group.id
        val groupedRows = group.rows
        val flatIndex = flatRows.size
        // A placeholder until the group's own row exists.
        flatRows.add(groupedRows[0])
        val leafRows = if (group.hasSubRows) ArrayList() else groupedRows
        val subRows: ArrayList<Row>
        if (depth + 1 < grouping.size) {
            subRows = groupUpRecursively(groupedRows, depth + 1, id)
            if (group.hasSubRows) collectLeafRows(groupedRows, leafRows)
        } else if (indexed) {
            subRows = ArrayList(groupedRows)
            for (i in 0 until groupedRows.size) {
                val row = groupedRows[i]
                row.depth = depth + 1
                row.parentId = id
                flatRows.add(row)
            }
        } else {
            subRows = appendRows(groupedRows, depth + 1, id, if (group.hasSubRows) leafRows else null)
        }
        val row = createRow(columnCount, id, leafRows[0].original, index, depth, parentId)
        row.subRows = subRows
        row.group = Group(column, group.key, leafRows, grouping, depth, groupedRows, subRows, row.valuesCache)
        flatRows[flatIndex] = row
        rowsById[id] = row
        return row
    }
}

// Sorting

private class ResolvedSort(val column: Column, val desc: Boolean)

private fun compareRows(sorting: ArrayList<ResolvedSort>, rowA: Row, rowB: Row): Int {
    for (i in 0 until sorting.size) {
        val entry = sorting[i]
        val column = entry.column
        val sortUndefined = column.sortUndefined
        var order = 0
        if (sortUndefined != 0) {
            val aUndefined = rowA.getValue(column) == null
            val bUndefined = rowB.getValue(column) == null
            if (aUndefined && bUndefined) continue
            if (aUndefined || bUndefined) order = if (aUndefined) sortUndefined else -sortUndefined
        }
        if (order == 0) order = compareByColumn(rowA, rowB, column)
        if (order != 0) {
            if (entry.desc) order = -order
            return if (column.invertSorting) -order else order
        }
    }
    return rowA.index - rowB.index
}

internal fun createSortedRowModel(
    sorting: ArrayList<ColumnSort>, rowModel: RowModel, getColumn: (String) -> Column?,
): RowModel {
    val resolvedSorting = ArrayList<ResolvedSort>()
    for ((id, desc) in sorting) {
        val column = getColumn(id)
        if (column != null) resolvedSorting.add(ResolvedSort(column, desc))
    }
    if (rowModel.rows.isEmpty() || resolvedSorting.isEmpty()) return rowModel

    val flatRows = ArrayList<Row>()

    /** Returns the sorted rows, or [rows] itself when no row moved or changed. */
    fun sortData(rows: ArrayList<Row>): ArrayList<Row> {
        val sortedData = ArrayList(rows)
        sortedData.sortWith { a, b -> compareRows(resolvedSorting, a, b) }
        var changed = false
        for (i in 0 until sortedData.size) {
            val row = sortedData[i]
            if (row !== rows[i]) changed = true
            val flatIndex = flatRows.size
            flatRows.add(row)
            if (row.subRows.size > 0) {
                val sortedSubRows = sortData(row.subRows)
                if (sortedSubRows !== row.subRows) {
                    val cloned = row.withSubRows(sortedSubRows)
                    sortedData[i] = cloned
                    flatRows[flatIndex] = cloned
                    changed = true
                }
            }
        }
        return if (changed) sortedData else rows
    }

    return RowModel(sortData(rowModel.rows), flatRows, rowModel.rowsById)
}

// Expanding

internal fun createExpandedRowModel(expanded: Expanded, rowModel: RowModel): RowModel {
    if (rowModel.rows.isEmpty() || (expanded is Expanded.Rows && expanded.ids.isEmpty())) return rowModel
    val rows = ArrayList<Row>()

    fun handleRow(row: Row) {
        rows.add(row)
        if (row.subRows.size > 0 && (expanded !is Expanded.Rows || expanded.ids[row.id] == true)) {
            for (subRow in row.subRows) handleRow(subRow)
        }
    }

    for (row in rowModel.rows) handleRow(row)
    return RowModel(rows, rowModel.flatRows, rowModel.rowsById)
}

// Pagination

internal fun createPaginatedRowModel(rowModel: RowModel, pagination: Pagination): RowModel {
    val length = rowModel.rows.size
    if (length == 0) return rowModel
    val start = min(pagination.pageSize * pagination.pageIndex, length)
    val rows = ArrayList(rowModel.rows.subList(start, min(start + pagination.pageSize, length)))
    val flatRows = ArrayList<Row>()
    val seen = HashSet<String>()

    fun handleRow(row: Row) {
        if (!seen.add(row.id)) return
        flatRows.add(row)
        for (subRow in row.subRows) handleRow(subRow)
    }

    for (row in rows) handleRow(row)
    return RowModel(rows, flatRows, rowModel.rowsById)
}
