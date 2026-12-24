// The table: its state slices and the memoised pipeline of row models. A slice or a model is "the
// same" when it is the same object.

package table

/** The last result of a function and the inputs it came from. */
private class Memo<R : Any> {
    private var a: Any? = null
    private var b: Any? = null
    private var c: Any? = null
    private var result: R? = null

    inline fun get(a: Any?, b: Any?, c: Any?, compute: () -> R): R {
        val last = result
        if (last != null && this.a === a && this.b === b && this.c === c) return last
        val next = compute()
        this.a = a
        this.b = b
        this.c = c
        result = next
        return next
    }
}

class Table(
    private val data: ArrayList<Array<Cell>>,
    private val columns: ArrayList<Column>,
    private var pagination: Pagination,
) {
    private val columnsById = byId(columns)
    private val getColumn: (String) -> Column? = { columnsById[it] }

    private var sorting = ArrayList<ColumnSort>()
    private var columnFilters = ArrayList<ColumnFilter>()
    private var globalFilter: String? = null
    private var grouping: List<String> = emptyList()
    private var expanded: Expanded = Expanded.Rows(HashMap())

    private val leafColumnsMemo = Memo<ArrayList<Column>>()
    private val leafColumnsByIdMemo = Memo<HashMap<String, Column>>()
    private val coreMemo = Memo<RowModel>()
    private val filteredMemo = Memo<RowModel>()
    private val groupedMemo = Memo<RowModel>()
    private val sortedMemo = Memo<RowModel>()
    private val expandedMemo = Memo<RowModel>()
    private val paginatedMemo = Memo<RowModel>()

    /** The leaf columns in display order: the grouped ones first. */
    fun getAllLeafColumns(): ArrayList<Column> = leafColumnsMemo.get(grouping, null, null) {
        if (grouping.isEmpty()) return@get columns
        val leafColumns = grouping.mapNotNullTo(ArrayList(), getColumn)
        columns.filterTo(leafColumns) { it.id !in grouping }
    }

    private fun getAllLeafColumnsById(): HashMap<String, Column> {
        val leafColumns = getAllLeafColumns()
        return leafColumnsByIdMemo.get(leafColumns, null, null) { byId(leafColumns) }
    }

    // Row models

    fun getCoreRowModel(): RowModel = coreMemo.get(data, null, null) { createCoreRowModel(columns.size, data) }

    fun getFilteredRowModel(): RowModel {
        val rowModel = getCoreRowModel()
        return filteredMemo.get(rowModel, columnFilters, globalFilter) {
            createFilteredRowModel(rowModel, columnFilters, globalFilter, getAllLeafColumns(), getColumn)
        }
    }

    fun getGroupedRowModel(): RowModel {
        val rowModel = getFilteredRowModel()
        return groupedMemo.get(grouping, rowModel, null) {
            createGroupedRowModel(grouping, rowModel, columns.size, getColumn)
        }
    }

    fun getSortedRowModel(): RowModel {
        val rowModel = getGroupedRowModel()
        return sortedMemo.get(sorting, rowModel, null) { createSortedRowModel(sorting, rowModel, getColumn) }
    }

    fun getPrePaginatedRowModel(): RowModel {
        val rowModel = getSortedRowModel()
        return expandedMemo.get(expanded, rowModel, null) { createExpandedRowModel(expanded, rowModel) }
    }

    fun getRowModel(): RowModel {
        val rowModel = getPrePaginatedRowModel()
        return paginatedMemo.get(rowModel, pagination, null) { createPaginatedRowModel(rowModel, pagination) }
    }

    // Setters: a slice that is equal to the current one leaves the current one in place.

    fun setSorting(sorting: ArrayList<ColumnSort>) {
        if (this.sorting != sorting) this.sorting = sorting
    }

    fun setColumnFilters(updater: (ArrayList<ColumnFilter>) -> ArrayList<ColumnFilter>) {
        val columnsById = getAllLeafColumnsById()
        val columnFilters = updater(columnFilters).filterTo(ArrayList()) { (id, value) ->
            id !in columnsById || !autoRemove(value)
        }
        if (this.columnFilters != columnFilters) this.columnFilters = columnFilters
    }

    fun setGlobalFilter(globalFilter: String?) {
        this.globalFilter = globalFilter
    }

    fun setGrouping(grouping: List<String>) {
        if (this.grouping != grouping) this.grouping = grouping
    }

    /** The expanded state is replaced without a comparison, as upstream. */
    fun setExpanded(expanded: Expanded) {
        this.expanded = expanded
    }

    fun setPagination(pagination: Pagination) {
        if (this.pagination != pagination) this.pagination = pagination
    }
}

private fun byId(columns: ArrayList<Column>): HashMap<String, Column> = columns.associateByTo(HashMap()) { it.id }
