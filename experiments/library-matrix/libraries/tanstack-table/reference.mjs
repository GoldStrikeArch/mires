// A data grid on headless TanStack Table v9: a seeded user sorts, filters, searches, groups,
// expands and pages through generated people, and every step reads the values of the visible page
// as a renderer would.
import {
  aggregationFns, columnFilteringFeature, columnGroupingFeature, constructTable, createExpandedRowModel,
  createFilteredRowModel, createGroupedRowModel, createPaginatedRowModel, createSortedRowModel, filterFns,
  globalFilteringFeature, rowAggregationFeature, rowExpandingFeature, rowPaginationFeature, rowSortingFeature,
  sortFns, storeReactivityBindings, tableFeatures,
} from '../../node_modules/@tanstack/table-core/matrix-entry.mjs'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0
const mixString = (h, s) => {
  for (let i = 0; i < s.length; i++) h = mix(h, s.charCodeAt(i))
  return h
}

const FIRST = ['Ada', 'Alan', 'Barbara', 'Claude', 'Dennis', 'Donald', 'Edsger', 'Frances', 'Grace', 'Guido', 'Hedy',
  'Jean', 'John', 'Karen', 'Katherine', 'Ken', 'Leslie', 'Linus', 'Margaret', 'Niklaus', 'Radia', 'Robin', 'Shafi', 'Tony']
const LAST = ['Allen', 'Backus', 'Dijkstra', 'Goldwasser', 'Hamilton', 'Hoare', 'Hopper', 'Johnson', 'Kernighan', 'Knuth',
  'Lamarr', 'Lamport', 'Liskov', 'Lovelace', 'Milner', 'Perlman', 'Ritchie', 'Shannon', 'Thompson', 'Torvalds', 'Turing', 'Wirth']
const STATUS = ['relationship', 'complicated', 'single']
const REGION = ['north', 'south', 'east', 'west', 'central', 'coast', 'island']
const SEARCH = ['an', 'er', 'th', 'on', 'li', 'gr', 'zz', 'a1', '7']

const makePeople = (next, count) => {
  const int = (n) => Math.floor(next() * n)
  return Array.from({ length: count }, () => ({
    firstName: FIRST[int(FIRST.length)],
    lastName: LAST[int(LAST.length)],
    code: 'abcdefgh'[int(8)] + int(400) + '-' + int(30),
    age: int(40) === 0 ? undefined : 18 + int(60),
    visits: int(1000),
    progress: int(10000) / 100,
    status: STATUS[int(STATUS.length)],
    region: REGION[int(REGION.length)],
  }))
}

const COLUMNS = [
  { accessorKey: 'firstName', sortFn: 'text', filterFn: 'includesString', aggregationFn: 'uniqueCount', enableGlobalFilter: true },
  { accessorKey: 'lastName', sortFn: 'text', filterFn: 'includesString', aggregationFn: 'count', enableGlobalFilter: true },
  { accessorKey: 'code', sortFn: 'alphanumeric', filterFn: 'startsWith', aggregationFn: 'first', enableGlobalFilter: true },
  { accessorKey: 'age', sortFn: 'basic', filterFn: 'inNumberRange', aggregationFn: 'mean', enableGlobalFilter: false },
  { accessorKey: 'visits', sortFn: 'basic', filterFn: 'inNumberRange', aggregationFn: 'sum', enableGlobalFilter: false },
  { accessorKey: 'progress', sortFn: 'basic', filterFn: 'inNumberRange', aggregationFn: 'median', enableGlobalFilter: false },
  { accessorKey: 'status', sortFn: 'text', filterFn: 'equalsString', aggregationFn: 'count', enableGlobalFilter: true },
  { accessorKey: 'region', sortFn: 'text', filterFn: 'equalsString', aggregationFn: 'max', enableGlobalFilter: true },
]
const GROUPINGS = [['status'], ['region'], ['region', 'status'], ['status', 'region', 'firstName']]

export function run(input) {
  const data = makePeople(mulberry32(input.seed + input.salt), input.rows)
  const next = mulberry32(input.seed)
  const int = (n) => Math.floor(next() * n)
  const table = constructTable({
    data,
    columns: COLUMNS,
    features: tableFeatures({
      coreReactivityFeature: storeReactivityBindings(),
      columnFilteringFeature, globalFilteringFeature, columnGroupingFeature, rowAggregationFeature,
      rowExpandingFeature, rowSortingFeature, rowPaginationFeature,
      filteredRowModel: createFilteredRowModel(), groupedRowModel: createGroupedRowModel(),
      sortedRowModel: createSortedRowModel(), expandedRowModel: createExpandedRowModel(),
      paginatedRowModel: createPaginatedRowModel(),
      sortFns, filterFns, aggregationFns,
    }),
    globalFilterFn: 'includesString',
    initialState: { pagination: { pageIndex: 0, pageSize: input.pageSize } },
    autoResetAll: false,
  })
  const columns = table.getAllLeafColumns()
  const out = []
  let hash = 0

  const filterValue = (id) => {
    switch (id) {
      case 'firstName': return FIRST[int(FIRST.length)].slice(0, 2)
      case 'lastName': return LAST[int(LAST.length)].slice(1, 3)
      case 'code': return 'ABCDEFGH'[int(8)] + (1 + int(9))
      case 'age': { const low = 18 + int(40); return [low, low + 5 + int(30)] }
      case 'visits': { const low = int(700); return [low + 300, low] }
      case 'progress': { const low = int(60); return [low + 0.5, low + 40.25] }
      case 'status': return STATUS[int(STATUS.length)]
      default: return REGION[int(REGION.length)]
    }
  }

  const act = (op) => {
    // Every change but paging returns to the first page, as a grid does.
    if (op !== 'page') table.setPagination({ pageIndex: 0, pageSize: input.pageSize })
    switch (op) {
      case 'sort': table.setSorting([{ id: COLUMNS[int(8)].accessorKey, desc: int(2) === 1 }]); break
      case 'multisort': {
        const first = int(8)
        table.setSorting([
          { id: COLUMNS[first].accessorKey, desc: int(2) === 1 },
          { id: COLUMNS[(first + 1 + int(7)) % 8].accessorKey, desc: int(2) === 1 },
        ])
        break
      }
      case 'unsort': table.setSorting([]); break
      case 'filter': { const id = COLUMNS[int(8)].accessorKey; table.setColumnFilters([{ id, value: filterValue(id) }]); break }
      case 'narrow': {
        const id = COLUMNS[int(8)].accessorKey
        const value = filterValue(id)
        table.setColumnFilters((old) => [...old.filter((filter) => filter.id !== id), { id, value }])
        break
      }
      case 'unfilter': table.setColumnFilters([]); break
      case 'search': table.setGlobalFilter(SEARCH[int(SEARCH.length)]); break
      case 'unsearch': table.setGlobalFilter(undefined); break
      case 'group': table.setGrouping(GROUPINGS[int(GROUPINGS.length)]); break
      case 'ungroup': table.setGrouping([]); break
      case 'expand': table.setExpanded(true); break
      case 'open': {
        const expanded = {}
        for (const row of table.getSortedRowModel().rows.slice(0, 5)) expanded[row.id] = true
        table.setExpanded(expanded)
        break
      }
      case 'collapse': table.setExpanded({}); break
      case 'page': {
        const pages = Math.ceil(table.getPrePaginatedRowModel().rows.length / input.pageSize)
        table.setPagination({ pageIndex: int(Math.max(pages, 1)), pageSize: input.pageSize })
        break
      }
    }
  }

  const render = (op) => {
    const model = table.getRowModel()
    const cells = []
    for (const row of model.rows) {
      hash = mix(mixString(hash, row.id), row.depth)
      const line = [row.id, row.depth, row.subRows.length]
      for (const column of columns) {
        const value = row.getValue(column.id)
        if (typeof value === 'string') hash = mixString(hash, value)
        else if (value !== undefined) hash = mix(hash, value)
        if (input.detail) line.push(value === undefined ? null : value)
      }
      if (input.detail) cells.push(line)
    }
    const step = [op, table.getFilteredRowModel().flatRows.length, table.getGroupedRowModel().rows.length,
      table.getPrePaginatedRowModel().rows.length, model.rows.length, model.flatRows.length, hash]
    if (input.detail) step.push(cells)
    out.push(step)
  }

  render('mount')
  for (let repeat = 0; repeat < input.repeat; repeat++) {
    for (const op of input.script) {
      act(op)
      render(op)
    }
  }
  return out
}
