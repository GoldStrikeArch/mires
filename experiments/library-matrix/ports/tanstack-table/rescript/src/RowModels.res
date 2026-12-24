// The row models. Each function computes one model from its inputs; Table memoises them.

type t = {
  rows: array<Row.t>,
  flatRows: array<Row.t>,
  rowsById: dict<Row.t>,
}

type columnSort = {id: string, desc: bool}
type columnFilter = {id: string, value: FilterFns.value}
type expanded = All | Rows(dict<bool>)
type pagination = {pageIndex: int, pageSize: int}

let core = (columnCount, data: array<array<Cell.t>>) => {
  let rows = []
  let flatRows = []
  let rowsById = Dict.make()
  for i in 0 to Array.length(data) - 1 {
    let original = data->Array.getUnsafe(i)
    let id = Int.toString(i)
    let row = Row.make(~columnCount, ~id, ~original, ~index=i, ~depth=0, ~parentId=None)
    flatRows->Array.push(row)
    rowsById->Dict.set(row.id, row)
    rows->Array.push(row)
  }
  {rows, flatRows, rowsById}
}

// Filtering

type resolvedFilter = {column: Row.column, filterFn: Row.filterFn, value: FilterFns.value}

let maxLeafRowFilterDepth = 100

let rec addSubRowsToFlatArrays = (subRows, flatRows, rowsById) =>
  subRows->Array.forEach((row: Row.t) => {
    flatRows->Array.push(row)
    rowsById->Dict.set(row.id, row)
    if Array.length(row.subRows) > 0 {
      addSubRowsToFlatArrays(row.subRows, flatRows, rowsById)
    }
  })

let filterRowModelFromRoot = (rows, filterRow, columnCount) => {
  let flatRows = []
  let rowsById = Dict.make()
  let rec recurse = (rows, depth) => {
    let filteredRows = []
    for i in 0 to Array.length(rows) - 1 {
      let row: Row.t = rows->Array.getUnsafe(i)
      if filterRow(row) {
        if Array.length(row.subRows) > 0 && depth < maxLeafRowFilterDepth {
          let {id, original, index, depth: rowDepth, parentId} = row
          let newRow = Row.make(~columnCount, ~id, ~original, ~index, ~depth=rowDepth, ~parentId)
          newRow.columnFilters = row.columnFilters
          newRow.columnFiltersMeta = row.columnFiltersMeta
          filteredRows->Array.push(newRow)
          flatRows->Array.push(newRow)
          rowsById->Dict.set(id, newRow)
          newRow.subRows = recurse(row.subRows, depth + 1)
        } else {
          filteredRows->Array.push(row)
          flatRows->Array.push(row)
          rowsById->Dict.set(row.id, row)
          if Array.length(row.subRows) > 0 {
            addSubRowsToFlatArrays(row.subRows, flatRows, rowsById)
          }
        }
      }
    }
    filteredRows
  }
  let rows = recurse(rows, 0)
  {rows, flatRows, rowsById}
}

let resetFilters = (row: Row.t, columnCount) => {
  row.columnFilters = Row.filterSlots(columnCount)
  row.columnFiltersMeta = Cell.slots(columnCount)
}

/** `leafColumns` are the columns in display order, `getColumn` finds a column by id. */
let filtered = (rowModel, columnFilters, globalFilter, leafColumns, getColumn) => {
  let columnCount = Array.length(leafColumns)
  let globalFilter = globalFilter->Option.getOr("")
  let hasGlobalFilter = globalFilter !== ""
  let {rows, flatRows} = rowModel
  if Array.length(rows) === 0 || (Array.length(columnFilters) === 0 && !hasGlobalFilter) {
    for i in 0 to Array.length(flatRows) - 1 {
      flatRows->Array.getUnsafe(i)->resetFilters(columnCount)
    }
    rowModel
  } else {
    let resolvedColumnFilters = columnFilters->Array.filterMap(({id, value}) =>
      getColumn(id)->Option.map((column: Row.column) => {
        column,
        filterFn: column.filterFn,
        value: FilterFns.resolveFilterValue(column.filterFn, value),
      })
    )
    let filterableSlots = resolvedColumnFilters->Array.map(({column}) => column.index)
    let globalSlot = columnCount
    let resolvedGlobalFilters = hasGlobalFilter
      ? leafColumns
        ->Array.filter((column: Row.column) => column.enableGlobalFilter)
        ->Array.map(column => {
          column,
          filterFn: IncludesString,
          value: FilterFns.resolveFilterValue(IncludesString, Search(globalFilter)),
        })
      : []
    if Array.length(resolvedGlobalFilters) > 0 {
      filterableSlots->Array.push(globalSlot)
    }

    for i in 0 to Array.length(flatRows) - 1 {
      let row = flatRows->Array.getUnsafe(i)
      row->resetFilters(columnCount)
      for j in 0 to Array.length(resolvedColumnFilters) - 1 {
        let {column, filterFn, value} = resolvedColumnFilters->Array.getUnsafe(j)
        row.columnFilters->Array.setUnsafe(
          column.index,
          Some(FilterFns.test(filterFn, row, column, value)),
        )
      }
      let count = Array.length(resolvedGlobalFilters)
      if count > 0 {
        let j = ref(0)
        let passes = ref(false)
        while !passes.contents && j.contents < count {
          let {column, filterFn, value} = resolvedGlobalFilters->Array.getUnsafe(j.contents)
          passes := FilterFns.test(filterFn, row, column, value)
          j := j.contents + 1
        }
        row.columnFilters->Array.setUnsafe(globalSlot, Some(passes.contents))
      }
    }

    let filterCount = Array.length(filterableSlots)
    let rec passesFrom = (row: Row.t, i) =>
      i === filterCount ||
        (row.columnFilters->Array.getUnsafe(filterableSlots->Array.getUnsafe(i)) !== Some(false) &&
          passesFrom(row, i + 1))
    filterRowModelFromRoot(rows, row => passesFrom(row, 0), columnCount)
  }
}

// Grouping

type groupRows = {id: string, rows: array<Row.t>, mutable hasSubRows: bool}

let rec resetRowRelationships = (rows, depth, parentId) =>
  for i in 0 to Array.length(rows) - 1 {
    let row: Row.t = rows->Array.getUnsafe(i)
    row.depth = depth
    row.parentId = parentId
    if Array.length(row.subRows) > 0 {
      resetRowRelationships(row.subRows, depth + 1, Some(row.id))
    }
  }

/** Appends the leaf rows below `rows`. */
let rec collectLeafRows = (rows, result) =>
  rows->Array.forEach((row: Row.t) =>
    if Array.length(row.subRows) > 0 {
      collectLeafRows(row.subRows, result)
    } else {
      result->Array.push(row)
    }
  )

let grouped = (grouping, rowModel: t, columnCount, getColumn) =>
  if Array.length(rowModel.rows) === 0 || Array.length(grouping) === 0 {
    resetRowRelationships(rowModel.rows, 0, None)
    rowModel
  } else {
    let existingGrouping: array<Row.column> = grouping->Array.filterMap(getColumn)
    let flatRows = []
    let rowsById = Dict.make()
    // Whether the rows of the first level are the source rows in order, ungrouped and complete.
    let indexed = ref(true)

    let rec appendRows = (rows, depth, parentId, leaves) => {
      for i in 0 to Array.length(rows) - 1 {
        let row: Row.t = rows->Array.getUnsafe(i)
        row.depth = depth
        if parentId !== None {
          row.parentId = parentId
        }
        flatRows->Array.push(row)
        rowsById->Dict.set(row.id, row)
        if Array.length(row.subRows) > 0 {
          row.subRows = appendRows(row.subRows, depth + 1, None, leaves)
        } else {
          switch leaves {
          | Some(leaves) => leaves->Array.push(row)
          | None => ()
          }
        }
      }
      rows->Array.copy
    }

    let rec groupUpRecursively = (rows, depth, parentId) =>
      switch existingGrouping[depth] {
      | None => appendRows(rows, depth, None, None)
      | Some(column) =>
        let last = depth + 1 === Array.length(existingGrouping)
        let groups = Map.make()
        let sourceIndex = rowModel.rowsById
        for i in 0 to Array.length(rows) - 1 {
          let row = rows->Array.getUnsafe(i)
          if depth === 0 && indexed.contents {
            let key = Int.toString(i)
            if sourceIndex->Dict.get(key) === Some(row) {
              rowsById->Dict.set(key, row)
            } else {
              indexed := false
            }
          }
          let key = Cell.toString(Row.getValue(row, column))
          let group = switch groups->Map.get(key) {
          | Some(group) =>
            group.rows->Array.push(row)
            group
          | None =>
            let id = column.id ++ ":" ++ key
            let id = switch parentId {
            | Some(parentId) => parentId ++ ">" ++ id
            | None => id
            }
            let group = {id, rows: [row], hasSubRows: false}
            groups->Map.set(key, group)
            group
          }
          if Array.length(row.subRows) > 0 {
            group.hasSubRows = true
            indexed := false
          }
        }

        let groupRows = []
        groups->Map.forEachWithKey(({id, rows, hasSubRows}, groupingValue) => {
          let flatIndex = Array.length(flatRows)
          // A placeholder until the group's own row exists.
          flatRows->Array.push(rows->Array.getUnsafe(0))
          let leafRows = ref(rows)
          let subRows = if !last {
            let subRows = groupUpRecursively(rows, depth + 1, Some(id))
            if hasSubRows {
              leafRows := []
              collectLeafRows(rows, leafRows.contents)
            }
            subRows
          } else if indexed.contents {
            for i in 0 to Array.length(rows) - 1 {
              let row = rows->Array.getUnsafe(i)
              row.depth = depth + 1
              row.parentId = Some(id)
              flatRows->Array.push(row)
            }
            rows->Array.copy
          } else {
            let leaves = hasSubRows ? Some([]) : None
            let subRows = appendRows(rows, depth + 1, Some(id), leaves)
            switch leaves {
            | Some(leaves) => leafRows := leaves
            | None => ()
            }
            subRows
          }
          let leafRows = leafRows.contents
          let row = Row.make(
            ~columnCount,
            ~id,
            ~original=(leafRows->Array.getUnsafe(0)).original,
            ~index=Array.length(groupRows),
            ~depth,
            ~parentId,
          )
          row.subRows = subRows
          row.group = Some({
            groupingColumn: column,
            groupingValue,
            leafRows,
            grouping: existingGrouping,
            groupingDepth: depth,
            groupedRows: rows,
            groupedSubRows: subRows,
            groupedValuesCache: row.valuesCache,
            aggregationValuesCache: None,
          })
          flatRows->Array.setUnsafe(flatIndex, row)
          rowsById->Dict.set(id, row)
          groupRows->Array.push(row)
        })
        groupRows
      }

    let rows = groupUpRecursively(rowModel.rows, 0, None)
    {rows, flatRows, rowsById}
  }

// Sorting

type resolvedSort = {column: Row.column, desc: bool}

let compareRows = (sorting, rowA: Row.t, rowB: Row.t) => {
  let count = Array.length(sorting)
  let rec compareFrom = i =>
    if i === count {
      rowA.index - rowB.index
    } else {
      let {column, desc} = sorting->Array.getUnsafe(i)
      let {sortUndefined} = column
      let aUndefined = sortUndefined !== 0 && Row.getValue(rowA, column) === Undefined
      let bUndefined = sortUndefined !== 0 && Row.getValue(rowB, column) === Undefined
      if aUndefined && bUndefined {
        compareFrom(i + 1)
      } else {
        let order = if aUndefined {
          sortUndefined
        } else if bUndefined {
          -sortUndefined
        } else {
          SortFns.compare(rowA, rowB, column)
        }
        if order === 0 {
          compareFrom(i + 1)
        } else {
          let order = desc ? -order : order
          column.invertSorting ? -order : order
        }
      }
    }
  compareFrom(0)
}

let sorted = (sorting, rowModel: t, getColumn) => {
  let resolvedSorting =
    sorting->Array.filterMap(({id, desc}) => getColumn(id)->Option.map(column => {column, desc}))
  if Array.length(rowModel.rows) === 0 || Array.length(resolvedSorting) === 0 {
    rowModel
  } else {
    let flatRows = []
    let compare = (rowA, rowB) => Int.toFloat(compareRows(resolvedSorting, rowA, rowB))
    // Returns the sorted rows, or None when no row moved or changed.
    let rec sortData = rows => {
      let sortedData = rows->Array.copy
      sortedData->Array.sort(compare)
      let changed = ref(false)
      for i in 0 to Array.length(sortedData) - 1 {
        let row: Row.t = sortedData->Array.getUnsafe(i)
        if row !== rows->Array.getUnsafe(i) {
          changed := true
        }
        let flatIndex = Array.length(flatRows)
        flatRows->Array.push(row)
        if Array.length(row.subRows) > 0 {
          let (subRows, subRowsChanged) = sortData(row.subRows)
          if subRowsChanged {
            let cloned = {...row, subRows}
            sortedData->Array.setUnsafe(i, cloned)
            flatRows->Array.setUnsafe(flatIndex, cloned)
            changed := true
          }
        }
      }
      (sortedData, changed.contents)
    }
    let (rows, _) = sortData(rowModel.rows)
    {rows, flatRows, rowsById: rowModel.rowsById}
  }
}

// Expanding

let isExpanded = (expanded, row: Row.t) =>
  switch expanded {
  | All => true
  | Rows(ids) => ids->Dict.get(row.id) === Some(true)
  }

let expandedRows = (expanded, rowModel: t) => {
  let nothingExpanded = switch expanded {
  | All => false
  | Rows(ids) => Array.length(Dict.keysToArray(ids)) === 0
  }
  if Array.length(rowModel.rows) === 0 || nothingExpanded {
    rowModel
  } else {
    let rows = []
    let rec handleRow = (row: Row.t) => {
      rows->Array.push(row)
      if Array.length(row.subRows) > 0 && isExpanded(expanded, row) {
        row.subRows->Array.forEach(handleRow)
      }
    }
    rowModel.rows->Array.forEach(handleRow)
    {...rowModel, rows}
  }
}

// Pagination

let paginated = (rowModel: t, {pageIndex, pageSize}): t =>
  if Array.length(rowModel.rows) === 0 {
    rowModel
  } else {
    let start = pageSize * pageIndex
    let rows = rowModel.rows->Array.slice(~start, ~end=start + pageSize)
    let flatRows = []
    let seen = Set.make()
    let rec handleRow = (row: Row.t) =>
      if !(seen->Set.has(row.id)) {
        seen->Set.add(row.id)
        flatRows->Array.push(row)
        if Array.length(row.subRows) > 0 {
          row.subRows->Array.forEach(handleRow)
        }
      }
    rows->Array.forEach(handleRow)
    {rows, flatRows, rowsById: rowModel.rowsById}
  }
