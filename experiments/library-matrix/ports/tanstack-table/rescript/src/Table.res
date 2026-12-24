// The table: its state slices and the memoised pipeline of row models. A slice or a model is
// "the same" when it is the same object.

open RowModels

/** The last result of a function and the inputs it came from. */
type memo<'a, 'b, 'c, 'result> = {mutable last: option<('a, 'b, 'c, 'result)>}

let memo = () => {last: None}

let memoise = (memo, a, b, c, compute) =>
  switch memo.last {
  | Some((lastA, lastB, lastC, result)) if lastA === a && lastB === b && lastC === c => result
  | _ =>
    let result = compute()
    memo.last = Some((a, b, c, result))
    result
  }

type t = {
  data: array<array<Cell.t>>,
  columns: array<Row.column>,
  columnsById: dict<Row.column>,
  // State
  mutable sorting: array<columnSort>,
  mutable columnFilters: array<columnFilter>,
  mutable globalFilter: option<string>,
  mutable grouping: array<string>,
  mutable expanded: expanded,
  mutable pagination: pagination,
  // Memos
  leafColumns: memo<array<string>, unit, unit, array<Row.column>>,
  leafColumnsById: memo<array<Row.column>, unit, unit, dict<Row.column>>,
  coreRowModel: memo<array<array<Cell.t>>, unit, unit, RowModels.t>,
  filteredRowModel: memo<RowModels.t, array<columnFilter>, option<string>, RowModels.t>,
  groupedRowModel: memo<array<string>, RowModels.t, unit, RowModels.t>,
  sortedRowModel: memo<array<columnSort>, RowModels.t, unit, RowModels.t>,
  expandedRowModel: memo<expanded, RowModels.t, unit, RowModels.t>,
  paginatedRowModel: memo<RowModels.t, pagination, unit, RowModels.t>,
}

let byId = columns => {
  let result = Dict.make()
  columns->Array.forEach((column: Row.column) => result->Dict.set(column.id, column))
  result
}

let make = (~data, ~columns, ~pagination) => {
  data,
  columns,
  columnsById: byId(columns),
  sorting: [],
  columnFilters: [],
  globalFilter: None,
  grouping: [],
  expanded: Rows(Dict.make()),
  pagination,
  leafColumns: memo(),
  leafColumnsById: memo(),
  coreRowModel: memo(),
  filteredRowModel: memo(),
  groupedRowModel: memo(),
  sortedRowModel: memo(),
  expandedRowModel: memo(),
  paginatedRowModel: memo(),
}

let getColumn = (table, id) => table.columnsById->Dict.get(id)

/** The leaf columns in display order: the grouped ones first. */
let getAllLeafColumns = table => {
  let {grouping, columns} = table
  table.leafColumns->memoise(grouping, (), (), () =>
    if Array.length(grouping) === 0 {
      columns
    } else {
      grouping
      ->Array.filterMap(id => table->getColumn(id))
      ->Array.concat(columns->Array.filter(column => !(grouping->Array.includes(column.id))))
    }
  )
}

let getAllLeafColumnsById = table => {
  let columns = getAllLeafColumns(table)
  table.leafColumnsById->memoise(columns, (), (), () => byId(columns))
}

// Row models

let getCoreRowModel = table =>
  table.coreRowModel->memoise(table.data, (), (), () =>
    core(Array.length(table.columns), table.data)
  )

let getFilteredRowModel = table => {
  let rowModel = getCoreRowModel(table)
  let {columnFilters, globalFilter} = table
  table.filteredRowModel->memoise(rowModel, columnFilters, globalFilter, () =>
    filtered(rowModel, columnFilters, globalFilter, getAllLeafColumns(table), id =>
      table->getColumn(id)
    )
  )
}

let getGroupedRowModel = table => {
  let {grouping} = table
  let rowModel = getFilteredRowModel(table)
  table.groupedRowModel->memoise(grouping, rowModel, (), () =>
    grouped(grouping, rowModel, Array.length(table.columns), id => table->getColumn(id))
  )
}

let getSortedRowModel = table => {
  let {sorting} = table
  let rowModel = getGroupedRowModel(table)
  table.sortedRowModel->memoise(sorting, rowModel, (), () =>
    sorted(sorting, rowModel, id => table->getColumn(id))
  )
}

let getExpandedRowModel = table => {
  let {expanded} = table
  let rowModel = getSortedRowModel(table)
  table.expandedRowModel->memoise(expanded, rowModel, (), () => expandedRows(expanded, rowModel))
}

let getPrePaginatedRowModel = getExpandedRowModel

let getRowModel = table => {
  let rowModel = getPrePaginatedRowModel(table)
  let {pagination} = table
  table.paginatedRowModel->memoise(rowModel, pagination, (), () => paginated(rowModel, pagination))
}

// Setters: a slice that is equal to the current one leaves the current one in place.

let sameItems = (a, b, same) =>
  a === b ||
    (Array.length(a) === Array.length(b) &&
      a->Array.everyWithIndex((item, i) => same(item, b->Array.getUnsafe(i))))

let setSorting = (table, sorting) =>
  if !sameItems(table.sorting, sorting, (a, b) => a.id === b.id && a.desc === b.desc) {
    table.sorting = sorting
  }

let sameFilterValue = (a: FilterFns.value, b: FilterFns.value) =>
  switch (a, b) {
  | (Search(a), Search(b)) => a === b
  | (Range(aMin, aMax), Range(bMin, bMax)) => aMin === bMin && aMax === bMax
  | _ => false
  }

let setColumnFilters = (table, updater) => {
  let columnsById = getAllLeafColumnsById(table)
  let columnFilters = updater(table.columnFilters)->Array.filter(({id, value}) =>
    switch columnsById->Dict.get(id) {
    | Some(_) => !FilterFns.autoRemove(value)
    | None => true
    }
  )
  if (
    !sameItems(table.columnFilters, columnFilters, (a, b) =>
      a.id === b.id && sameFilterValue(a.value, b.value)
    )
  ) {
    table.columnFilters = columnFilters
  }
}

let setGlobalFilter = (table, globalFilter) => table.globalFilter = globalFilter

let setGrouping = (table, grouping) =>
  if !sameItems(table.grouping, grouping, (a, b) => a === b) {
    table.grouping = grouping
  }

/** The expanded state is replaced without a comparison, as upstream. */
let setExpanded = (table, expanded) => table.expanded = expanded

let setPagination = (table, pagination) => {
  let {pageIndex, pageSize} = table.pagination
  if pageIndex !== pagination.pageIndex || pageSize !== pagination.pageSize {
    table.pagination = pagination
  }
}
