package table

import scala.scalajs.js

final class RowModel(val rows: js.Array[Row], val flatRows: js.Array[Row], val rowsById: StringMap[Row])

final case class ColumnSort(id: String, desc: Boolean)
final case class ColumnFilter(id: String, value: FilterValue)
final case class Pagination(pageIndex: Int, pageSize: Int)

/** The expanded rows: all of them when `ids` is null, or those with a true entry. */
final class Expanded(val ids: StringMap[Boolean] | Null):
  def isEmpty: Boolean = ids != null && ids.asInstanceOf[StringMap[Boolean]].size == 0

  def contains(row: Row): Boolean =
    ids == null || ids.asInstanceOf[StringMap[Boolean]].get(row.id).getOrElse(false)

object Expanded:
  /** One instance, so that expanding everything twice changes nothing. */
  val All = Expanded(null)

final class ResolvedFilter(val column: Column, val filterFn: FilterFn, filterValue: FilterValue):
  val value: FilterValue = FilterFns.resolve(filterFn, filterValue)

final class ResolvedSort(val column: Column, val desc: Boolean)

final class GroupRows(val key: String, val id: String, val rows: js.Array[Row]):
  var hasSubRows = false

/** The row models. Each function computes one model from its inputs; Table memoises them. */
object RowModels:
  private final val MaxLeafRowFilterDepth = 100

  def core(columnCount: Int, data: js.Array[js.Array[Cell]]): RowModel =
    val rows = js.Array[Row]()
    val flatRows = js.Array[Row]()
    val rowsById = StringMap[Row]()
    for i <- 0 until data.length do
      val row = Row.create(columnCount, i.toString, data(i), i, 0, null)
      flatRows.push(row)
      rowsById.set(row.id, row)
      rows.push(row)
    RowModel(rows, flatRows, rowsById)

  // Filtering

  private def resetFilters(row: Row, columnCount: Int): Unit =
    row.columnFilters = Mark.slots(columnCount)
    row.columnFiltersMeta = Cell.slots(columnCount)

  /** `leafColumns` are the columns in display order; no global filter is null. */
  def filtered(
      rowModel: RowModel,
      columnFilters: js.Array[ColumnFilter],
      globalFilter: String | Null,
      leafColumns: js.Array[Column],
      columnsById: StringMap[Column]
  ): RowModel =
    val columnCount = leafColumns.length
    val flatRows = rowModel.flatRows
    val globalSearch = if globalFilter == null then "" else globalFilter.asInstanceOf[String]
    if rowModel.rows.length == 0 || (columnFilters.length == 0 && globalSearch.isEmpty) then
      for i <- 0 until flatRows.length do resetFilters(flatRows(i), columnCount)
      rowModel
    else
      val resolvedColumnFilters = js.Array[ResolvedFilter]()
      val filterableSlots = js.Array[Int]()
      for i <- 0 until columnFilters.length do
        val filter = columnFilters(i)
        for column <- columnsById.get(filter.id) do
          resolvedColumnFilters.push(ResolvedFilter(column, column.filterFn, filter.value))
          filterableSlots.push(column.index)
      val resolvedGlobalFilters = js.Array[ResolvedFilter]()
      val globalSlot = columnCount
      if !globalSearch.isEmpty then
        for i <- 0 until columnCount do
          val column = leafColumns(i)
          if column.enableGlobalFilter then
            resolvedGlobalFilters.push(ResolvedFilter(column, FilterFn.IncludesString, Search(globalSearch)))
        if resolvedGlobalFilters.length > 0 then filterableSlots.push(globalSlot)

      for i <- 0 until flatRows.length do
        val row = flatRows(i)
        resetFilters(row, columnCount)
        for j <- 0 until resolvedColumnFilters.length do
          val filter = resolvedColumnFilters(j)
          row.columnFilters(filter.column.index) = mark(row, filter)
        if resolvedGlobalFilters.length > 0 then
          var j = 0
          while j < resolvedGlobalFilters.length && mark(row, resolvedGlobalFilters(j)) == Mark.Failed do j += 1
          row.columnFilters(globalSlot) = if j < resolvedGlobalFilters.length then Mark.Passed else Mark.Failed

      RootFilter(filterableSlots, columnCount).run(rowModel.rows)

  @inline private def mark(row: Row, filter: ResolvedFilter): Mark =
    if FilterFns.test(filter.filterFn, row, filter.column, filter.value) then Mark.Passed else Mark.Failed

  private final class RootFilter(filterableSlots: js.Array[Int], columnCount: Int):
    private val flatRows = js.Array[Row]()
    private val rowsById = StringMap[Row]()

    def run(rows: js.Array[Row]): RowModel = RowModel(recurse(rows, 0), flatRows, rowsById)

    private def passes(row: Row): Boolean =
      var i = 0
      while i < filterableSlots.length && row.columnFilters(filterableSlots(i)) != Mark.Failed do i += 1
      i == filterableSlots.length

    private def recurse(rows: js.Array[Row], depth: Int): js.Array[Row] =
      val filteredRows = js.Array[Row]()
      for i <- 0 until rows.length do
        val row = rows(i)
        if passes(row) then
          if row.subRows.length > 0 && depth < MaxLeafRowFilterDepth then
            val newRow = Row.create(columnCount, row.id, row.original, row.index, row.depth, row.parentId)
            newRow.columnFilters = row.columnFilters
            newRow.columnFiltersMeta = row.columnFiltersMeta
            filteredRows.push(newRow)
            flatRows.push(newRow)
            rowsById.set(newRow.id, newRow)
            newRow.subRows = recurse(row.subRows, depth + 1)
          else
            filteredRows.push(row)
            flatRows.push(row)
            rowsById.set(row.id, row)
            if row.subRows.length > 0 then addSubRows(row.subRows)
      filteredRows

    private def addSubRows(subRows: js.Array[Row]): Unit =
      for i <- 0 until subRows.length do
        val row = subRows(i)
        flatRows.push(row)
        rowsById.set(row.id, row)
        if row.subRows.length > 0 then addSubRows(row.subRows)

  // Grouping

  private def resetRowRelationships(rows: js.Array[Row], depth: Int, parentId: String | Null): Unit =
    for i <- 0 until rows.length do
      val row = rows(i)
      row.depth = depth
      row.parentId = parentId
      if row.subRows.length > 0 then resetRowRelationships(row.subRows, depth + 1, row.id)

  /** Appends the leaf rows below `rows`. */
  private def collectLeafRows(rows: js.Array[Row], result: js.Array[Row]): Unit =
    for i <- 0 until rows.length do
      val row = rows(i)
      if row.subRows.length > 0 then collectLeafRows(row.subRows, result) else result.push(row)

  def grouped(
      grouping: js.Array[String],
      rowModel: RowModel,
      columnCount: Int,
      columnsById: StringMap[Column]
  ): RowModel =
    if rowModel.rows.length == 0 || grouping.length == 0 then
      resetRowRelationships(rowModel.rows, 0, null)
      rowModel
    else
      val existingGrouping = js.Array[Column]()
      for i <- 0 until grouping.length do
        for column <- columnsById.get(grouping(i)) do existingGrouping.push(column)
      Grouper(existingGrouping, rowModel, columnCount).run()

  private final class Grouper(grouping: js.Array[Column], rowModel: RowModel, columnCount: Int):
    private val flatRows = js.Array[Row]()
    private val rowsById = StringMap[Row]()

    /** Whether the rows of the first level are the source rows in order, ungrouped and complete. */
    private var indexed = true

    def run(): RowModel = RowModel(groupUpRecursively(rowModel.rows, 0, null), flatRows, rowsById)

    private def appendRows(
        rows: js.Array[Row],
        depth: Int,
        parentId: String | Null,
        leaves: js.Array[Row] | Null
    ): js.Array[Row] =
      for i <- 0 until rows.length do
        val row = rows(i)
        row.depth = depth
        if parentId != null then row.parentId = parentId
        flatRows.push(row)
        rowsById.set(row.id, row)
        if row.subRows.length > 0 then row.subRows = appendRows(row.subRows, depth + 1, null, leaves)
        else if leaves != null then leaves.asInstanceOf[js.Array[Row]].push(row)
      rows.jsSlice()

    private def groupUpRecursively(rows: js.Array[Row], depth: Int, parentId: String | Null): js.Array[Row] =
      if depth >= grouping.length then appendRows(rows, depth, null, null)
      else
        val column = grouping(depth)
        val groups = js.Array[GroupRows]()
        val groupsByKey = StringMap[GroupRows]()
        for i <- 0 until rows.length do
          val row = rows(i)
          if depth == 0 && indexed then
            val id = i.toString
            val source = rowModel.rowsById.get(id)
            if source.isDefined && (source.get eq row) then rowsById.set(id, row) else indexed = false
          val key = Cell.toText(row.getValue(column))
          val existing = groupsByKey.get(key)
          val group =
            if existing.isDefined then existing.get
            else
              val id = column.id + ":" + key
              val group = GroupRows(key, if parentId != null then s"$parentId>$id" else id, js.Array())
              groupsByKey.set(key, group)
              groups.push(group)
              group
          group.rows.push(row)
          if row.subRows.length > 0 then
            group.hasSubRows = true
            indexed = false
        val groupRows = js.Array[Row]()
        for i <- 0 until groups.length do groupRows.push(groupRow(groups(i), i, column, depth, parentId))
        groupRows

    private def groupRow(group: GroupRows, index: Int, column: Column, depth: Int, parentId: String | Null): Row =
      val id = group.id
      val groupedRows = group.rows
      val flatIndex = flatRows.length
      // A placeholder until the group's own row exists.
      flatRows.push(groupedRows(0))
      val leafRows = if group.hasSubRows then js.Array[Row]() else groupedRows
      val subRows =
        if depth + 1 < grouping.length then
          val subRows = groupUpRecursively(groupedRows, depth + 1, id)
          if group.hasSubRows then collectLeafRows(groupedRows, leafRows)
          subRows
        else if indexed then
          for i <- 0 until groupedRows.length do
            val row = groupedRows(i)
            row.depth = depth + 1
            row.parentId = id
            flatRows.push(row)
          groupedRows.jsSlice()
        else appendRows(groupedRows, depth + 1, id, if group.hasSubRows then leafRows else null)
      val row = Row.create(columnCount, id, leafRows(0).original, index, depth, parentId)
      row.subRows = subRows
      row.group = Group(column, group.key, leafRows, grouping, depth, groupedRows, subRows, row.valuesCache)
      flatRows(flatIndex) = row
      rowsById.set(id, row)
      row

  // Sorting

  private def compareRows(sorting: js.Array[ResolvedSort], rowA: Row, rowB: Row): Int =
    var i = 0
    var order = 0
    while order == 0 && i < sorting.length do
      val entry = sorting(i)
      val column = entry.column
      val sortUndefined = column.sortUndefined
      val aUndefined = sortUndefined != 0 && Cell.isUndefined(rowA.getValue(column))
      val bUndefined = sortUndefined != 0 && Cell.isUndefined(rowB.getValue(column))
      order =
        if aUndefined then if bUndefined then 0 else sortUndefined
        else if bUndefined then -sortUndefined
        else SortFns.compare(rowA, rowB, column)
      if entry.desc != column.invertSorting then order = -order
      i += 1
    if order != 0 then order else rowA.index - rowB.index

  def sorted(
      sorting: js.Array[ColumnSort],
      rowModel: RowModel,
      columnsById: StringMap[Column]
  ): RowModel =
    val resolvedSorting = js.Array[ResolvedSort]()
    for i <- 0 until sorting.length do
      val sort = sorting(i)
      for column <- columnsById.get(sort.id) do resolvedSorting.push(ResolvedSort(column, sort.desc))
    if rowModel.rows.length == 0 || resolvedSorting.length == 0 then rowModel
    else
      val flatRows = js.Array[Row]()
      val compare: js.Function2[Row, Row, Int] = (a, b) => compareRows(resolvedSorting, a, b)
      RowModel(sortData(rowModel.rows, compare, flatRows), flatRows, rowModel.rowsById)

  /** Returns the sorted rows, or `rows` itself when no row moved or changed. */
  private def sortData(
      rows: js.Array[Row],
      compare: js.Function2[Row, Row, Int],
      flatRows: js.Array[Row]
  ): js.Array[Row] =
    val sortedData = rows.jsSlice()
    sortedData.sort(compare)
    var changed = false
    for i <- 0 until sortedData.length do
      val row = sortedData(i)
      if row ne rows(i) then changed = true
      val flatIndex = flatRows.length
      flatRows.push(row)
      if row.subRows.length > 0 then
        val sortedSubRows = sortData(row.subRows, compare, flatRows)
        if sortedSubRows ne row.subRows then
          val cloned = row.withSubRows(sortedSubRows)
          sortedData(i) = cloned
          flatRows(flatIndex) = cloned
          changed = true
    if changed then sortedData else rows

  // Expanding

  def expanded(expanded: Expanded, rowModel: RowModel): RowModel =
    if rowModel.rows.length == 0 || expanded.isEmpty then rowModel
    else
      val rows = js.Array[Row]()
      def handleRows(from: js.Array[Row]): Unit =
        for i <- 0 until from.length do
          val row = from(i)
          rows.push(row)
          if row.subRows.length > 0 && expanded.contains(row) then handleRows(row.subRows)
      handleRows(rowModel.rows)
      RowModel(rows, rowModel.flatRows, rowModel.rowsById)

  // Pagination

  def paginated(rowModel: RowModel, pagination: Pagination): RowModel =
    if rowModel.rows.length == 0 then rowModel
    else
      val start = pagination.pageSize * pagination.pageIndex
      val rows = rowModel.rows.jsSlice(start, start + pagination.pageSize)
      val flatRows = js.Array[Row]()
      val seen = ValueSet()
      def handleRows(from: js.Array[Row]): Unit =
        for i <- 0 until from.length do
          val row = from(i)
          if !seen.has(row.id) then
            seen.add(row.id)
            flatRows.push(row)
            if row.subRows.length > 0 then handleRows(row.subRows)
      handleRows(rows)
      RowModel(rows, flatRows, rowModel.rowsById)
