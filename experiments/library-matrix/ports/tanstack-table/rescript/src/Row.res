// Columns, rows and `row.getValue`, with the aggregation functions that a group row's values need.
// These functions call each other: the aggregate of a group may read the aggregates of its groups.

type sortFn = Text | Alphanumeric | Basic
type filterFn = IncludesString | StartsWith | EqualsString | InNumberRange
type aggregationFn = Sum | Mean | Median | Max | Count | UniqueCount | First

/** A column definition. `index` is its slot in the data rows and in the caches. */
type column = {
  index: int,
  id: string,
  sortFn: sortFn,
  /** The order of an undefined value against a defined one, 0 to leave it to `sortFn`. */
  sortUndefined: int,
  invertSorting: bool,
  filterFn: filterFn,
  aggregationFn: aggregationFn,
  enableGlobalFilter: bool,
}

type rec t = {
  id: string,
  index: int,
  original: array<Cell.t>,
  mutable depth: int,
  mutable parentId: option<string>,
  mutable subRows: array<t>,
  valuesCache: array<Cell.t>,
  uniqueValuesCache: array<option<array<Cell.t>>>,
  groupingValuesCache: array<Cell.t>,
  /** Whether the row passes each column's filter, and the global filter in the last slot. */
  mutable columnFilters: array<option<bool>>,
  mutable columnFiltersMeta: array<Cell.t>,
  mutable group: option<group>,
}
/** What makes a row a group. A sorted clone of the row shares it. */
and group = {
  groupingColumn: column,
  groupingValue: string,
  leafRows: array<t>,
  grouping: array<column>,
  groupingDepth: int,
  /** The rows of the group before the next level of grouping. */
  groupedRows: array<t>,
  /** The sub-rows as grouped, not as sorted. */
  groupedSubRows: array<t>,
  groupedValuesCache: array<Cell.t>,
  mutable aggregationValuesCache: option<array<Cell.t>>,
}

let filterSlots = (columnCount): array<option<bool>> => Array.make(~length=columnCount + 1, None)

let make = (~columnCount, ~id, ~original, ~index, ~depth, ~parentId) => {
  id,
  index,
  original,
  depth,
  parentId,
  subRows: [],
  valuesCache: Cell.slots(columnCount),
  uniqueValuesCache: Array.make(~length=columnCount, None),
  groupingValuesCache: Cell.slots(columnCount),
  columnFilters: filterSlots(columnCount),
  columnFiltersMeta: Cell.slots(columnCount),
  group: None,
}

let median = values => {
  let length = Array.length(values)
  let mid = length / 2
  let isOdd = mod(length, 2) === 1
  let at = i => values->Array.getUnsafe(i)
  let left = ref(0)
  let right = ref(length - 1)
  let budget = ref(values->Array.some(Float.isNaN) ? 0 : length * 8)
  let result = ref(None)
  let searching = ref(true)
  while searching.contents && left.contents < right.contents {
    budget := budget.contents - (right.contents - left.contents + 1)
    if budget.contents < 0 {
      values->Array.sort((a, b) => a -. b)
      result := Some(isOdd ? at(mid) : (at(mid - 1) +. at(mid)) /. 2.)
      searching := false
    } else {
      let pivot = at((left.contents + right.contents) / 2)
      let i = ref(left.contents)
      let j = ref(right.contents)
      while i.contents <= j.contents {
        while at(i.contents) < pivot {
          i := i.contents + 1
        }
        while at(j.contents) > pivot {
          j := j.contents - 1
        }
        if i.contents <= j.contents {
          let temp = at(i.contents)
          values->Array.setUnsafe(i.contents, at(j.contents))
          values->Array.setUnsafe(j.contents, temp)
          i := i.contents + 1
          j := j.contents - 1
        }
      }
      if mid <= j.contents {
        right := j.contents
      } else if mid >= i.contents {
        left := i.contents
      } else {
        searching := false
      }
    }
  }
  switch result.contents {
  | Some(result) => result
  | None if isOdd => at(mid)
  | None =>
    let lower = ref(at(0))
    for i in 1 to mid - 1 {
      if at(i) > lower.contents {
        lower := at(i)
      }
    }
    (lower.contents +. at(mid)) /. 2.
  }
}

/** The larger of a running maximum and a value; only numbers count. */
let larger = (max: Cell.t, value: Cell.t): Cell.t =>
  switch (value, max) {
  | (Number(number), Number(high)) => number > high ? value : max
  | (Number(_), _) => value
  | _ => max
  }

let sumResults = (results: array<Cell.t>): Cell.t => {
  let sum = ref(0.)
  for i in 0 to Array.length(results) - 1 {
    switch results->Array.getUnsafe(i) {
    | Number(number) => sum := sum.contents +. number
    | _ => ()
    }
  }
  Number(sum.contents)
}

let rec getValue = (row: t, column: column): Cell.t =>
  switch row.group {
  | None =>
    switch row.valuesCache->Array.getUnsafe(column.index) {
    | Unset =>
      let value = row.original->Array.getUnsafe(column.index)
      row.valuesCache->Array.setUnsafe(column.index, value)
      value
    | value => value
    }
  | Some(group) => getGroupValue(group, column)
  }

and getGroupValue = (group, column) => {
  let groupingIndex = group.grouping->Array.findIndex(({index}) => index === column.index)
  if groupingIndex !== -1 && groupingIndex <= group.groupingDepth {
    let cache = group.groupedValuesCache
    switch cache->Array.getUnsafe(column.index) {
    | Unset =>
      let value = getValue(group.groupedRows->Array.getUnsafe(0), column)
      cache->Array.setUnsafe(column.index, value)
      value
    | value => value
    }
  } else {
    let cache = switch group.aggregationValuesCache {
    | Some(cache) => cache
    | None =>
      let cache = Cell.slots(Array.length(group.groupedValuesCache))
      group.aggregationValuesCache = Some(cache)
      cache
    }
    switch cache->Array.getUnsafe(column.index) {
    | Unset =>
      let value = aggregateColumnValue(group, column)
      cache->Array.setUnsafe(column.index, value)
      value
    | value => value
    }
  }
}

and aggregateColumnValue = ({groupedRows: rows, groupedSubRows: subRows}, column) =>
  switch column.aggregationFn {
  | Sum if canMerge(subRows, column) => sumResults(subRowResults(subRows, column))
  | Count if canMerge(subRows, column) => sumResults(subRowResults(subRows, column))
  | Max if canMerge(subRows, column) =>
    subRowResults(subRows, column)->Array.reduce(Cell.Undefined, larger)
  | First if canMerge(subRows, column) => subRowResults(subRows, column)->Array.getUnsafe(0)
  | Sum => sum(rows, column)
  | Mean => mean(rows, column)
  | Median => medianOfRows(rows, column)
  | Max => max(rows, column)
  | Count => Number(rows->Array.length->Int.toFloat)
  | UniqueCount => uniqueCount(rows, column)
  | First =>
    switch rows[0] {
    | Some(row) => getValue(row, column)
    | None => Undefined
    }
  }

/** Whether the sub-rows are groups by another column, whose own results can be merged. */
and canMerge = (subRows, column) =>
  Array.length(subRows) > 0 &&
    subRows->Array.every(row =>
      switch row.group {
      | Some({groupingColumn}) => groupingColumn.index !== column.index
      | None => false
      }
    )

and subRowResults = (subRows, column) => {
  let results = []
  for i in 0 to Array.length(subRows) - 1 {
    results->Array.push(getValue(subRows->Array.getUnsafe(i), column))
  }
  results
}

and sum = (rows, column) => {
  let sum = ref(0.)
  for i in 0 to Array.length(rows) - 1 {
    switch getValue(rows->Array.getUnsafe(i), column) {
    | Number(number) => sum := sum.contents +. number
    | _ => ()
    }
  }
  Number(sum.contents)
}

and mean = (rows, column) => {
  let count = ref(0)
  let sum = ref(0.)
  for i in 0 to Array.length(rows) - 1 {
    switch getValue(rows->Array.getUnsafe(i), column) {
    | Undefined | Unset => ()
    | value =>
      let number = Cell.toNumber(value)
      if !Float.isNaN(number) {
        count := count.contents + 1
        sum := sum.contents +. number
      }
    }
  }
  count.contents > 0 ? Number(sum.contents /. Int.toFloat(count.contents)) : Undefined
}

and medianOfRows = (rows, column) => {
  let values = []
  for i in 0 to Array.length(rows) - 1 {
    switch getValue(rows->Array.getUnsafe(i), column) {
    | Number(number) => values->Array.push(number)
    | _ => ()
    }
  }
  Array.length(values) > 0 ? Number(median(values)) : Undefined
}

and max = (rows, column) => {
  let max = ref(Cell.Undefined)
  for i in 0 to Array.length(rows) - 1 {
    max := larger(max.contents, getValue(rows->Array.getUnsafe(i), column))
  }
  max.contents
}

and uniqueCount = (rows, column) => {
  let values = Set.make()
  for i in 0 to Array.length(rows) - 1 {
    values->Set.add(getValue(rows->Array.getUnsafe(i), column))
  }
  Number(values->Set.size->Int.toFloat)
}
