// The table: its state slices and the memoised pipeline of row models. A slice or a model is "the
// same" when it is the same object.
package table

import scala.scalajs.js

/** The last result of a function and the inputs it came from. */
final class Memo[R]:
  private var a: Any = null
  private var b: Any = null
  private var c: Any = null
  private var result: js.UndefOr[R] = js.undefined

  @inline def get(a: Any, b: Any, c: Any)(compute: => R): R =
    if result.isDefined && same(this.a, a) && same(this.b, b) && same(this.c, c) then result.get
    else
      val next = compute
      this.a = a
      this.b = b
      this.c = c
      result = next
      next

  @inline private def same(a: Any, b: Any): Boolean = a.asInstanceOf[AnyRef] eq b.asInstanceOf[AnyRef]

final class Table(data: js.Array[js.Array[Cell]], columns: js.Array[Column], private var pagination: Pagination):
  private val columnsById = byId(columns)

  private var sorting = js.Array[ColumnSort]()
  private var columnFilters = js.Array[ColumnFilter]()
  private var globalFilter: String | Null = null
  private var grouping = js.Array[String]()
  private var expanded = Expanded(StringMap[Boolean]())

  private val leafColumnsMemo = Memo[js.Array[Column]]()
  private val leafColumnsByIdMemo = Memo[StringMap[Column]]()
  private val coreMemo = Memo[RowModel]()
  private val filteredMemo = Memo[RowModel]()
  private val groupedMemo = Memo[RowModel]()
  private val sortedMemo = Memo[RowModel]()
  private val expandedMemo = Memo[RowModel]()
  private val paginatedMemo = Memo[RowModel]()

  private def byId(columns: js.Array[Column]): StringMap[Column] =
    val byId = StringMap[Column]()
    for i <- 0 until columns.length do byId.set(columns(i).id, columns(i))
    byId

  /** The leaf columns in display order: the grouped ones first. */
  def getAllLeafColumns(): js.Array[Column] =
    leafColumnsMemo.get(grouping, null, null) {
      if grouping.length == 0 then columns
      else
        val leafColumns = js.Array[Column]()
        for i <- 0 until grouping.length do
          for column <- columnsById.get(grouping(i)) do leafColumns.push(column)
        for i <- 0 until columns.length do
          if !grouping.contains(columns(i).id) then leafColumns.push(columns(i))
        leafColumns
    }

  private def getAllLeafColumnsById(): StringMap[Column] =
    val leafColumns = getAllLeafColumns()
    leafColumnsByIdMemo.get(leafColumns, null, null)(byId(leafColumns))

  // Row models

  def getCoreRowModel(): RowModel =
    coreMemo.get(data, null, null)(RowModels.core(columns.length, data))

  def getFilteredRowModel(): RowModel =
    val rowModel = getCoreRowModel()
    filteredMemo.get(rowModel, columnFilters, globalFilter) {
      RowModels.filtered(rowModel, columnFilters, globalFilter, getAllLeafColumns(), columnsById)
    }

  def getGroupedRowModel(): RowModel =
    val rowModel = getFilteredRowModel()
    groupedMemo.get(grouping, rowModel, null) {
      RowModels.grouped(grouping, rowModel, columns.length, columnsById)
    }

  def getSortedRowModel(): RowModel =
    val rowModel = getGroupedRowModel()
    sortedMemo.get(sorting, rowModel, null)(RowModels.sorted(sorting, rowModel, columnsById))

  def getPrePaginatedRowModel(): RowModel =
    val rowModel = getSortedRowModel()
    expandedMemo.get(expanded, rowModel, null)(RowModels.expanded(expanded, rowModel))

  def getRowModel(): RowModel =
    val rowModel = getPrePaginatedRowModel()
    paginatedMemo.get(rowModel, pagination, null)(RowModels.paginated(rowModel, pagination))

  // Setters: a slice that is equal to the current one leaves the current one in place.

  private def sameItems[A](a: js.Array[A], b: js.Array[A]): Boolean =
    var i = 0
    while i < a.length && i < b.length && a(i) == b(i) do i += 1
    i == a.length && i == b.length

  def setSorting(sorting: js.Array[ColumnSort]): Unit =
    if !sameItems(this.sorting, sorting) then this.sorting = sorting

  def setColumnFilters(updater: js.Array[ColumnFilter] => js.Array[ColumnFilter]): Unit =
    val leafColumnsById = getAllLeafColumnsById()
    val columnFilters = updater(this.columnFilters)
      .filter(filter => leafColumnsById.get(filter.id).isEmpty || !FilterFns.autoRemove(filter.value))
    if !sameItems(this.columnFilters, columnFilters) then this.columnFilters = columnFilters

  def setGlobalFilter(globalFilter: String | Null): Unit = this.globalFilter = globalFilter

  def setGrouping(grouping: js.Array[String]): Unit =
    if !sameItems(this.grouping, grouping) then this.grouping = grouping

  /** The expanded state is replaced without a comparison, as upstream. */
  def setExpanded(expanded: Expanded): Unit = this.expanded = expanded

  def setPagination(pagination: Pagination): Unit =
    if this.pagination != pagination then this.pagination = pagination
