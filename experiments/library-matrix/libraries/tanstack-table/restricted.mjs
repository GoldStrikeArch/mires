// JavaScript control for the typed ports' Table subset. The npm adapter in reference.mjs
// measures the full feature registry, store and dynamic lookup paths separately.
const FIRST = ['Ada', 'Alan', 'Barbara', 'Claude', 'Dennis', 'Donald', 'Edsger', 'Frances', 'Grace', 'Guido', 'Hedy',
  'Jean', 'John', 'Karen', 'Katherine', 'Ken', 'Leslie', 'Linus', 'Margaret', 'Niklaus', 'Radia', 'Robin', 'Shafi', 'Tony']
const LAST = ['Allen', 'Backus', 'Dijkstra', 'Goldwasser', 'Hamilton', 'Hoare', 'Hopper', 'Johnson', 'Kernighan', 'Knuth',
  'Lamarr', 'Lamport', 'Liskov', 'Lovelace', 'Milner', 'Perlman', 'Ritchie', 'Shannon', 'Thompson', 'Torvalds', 'Turing', 'Wirth']
const STATUS = ['relationship', 'complicated', 'single']
const REGION = ['north', 'south', 'east', 'west', 'central', 'coast', 'island']
const SEARCH = ['an', 'er', 'th', 'on', 'li', 'gr', 'zz', 'a1', '7']
const GROUPINGS = [['status'], ['region'], ['region', 'status'], ['status', 'region', 'firstName']]

function column(id, sort, filter, aggregation, global) {
  return { id, sort, filter, aggregation, global, sortUndefined: 1, invertSorting: false }
}

const COLUMNS = [
  column('firstName', 'text', 'includesString', 'uniqueCount', true),
  column('lastName', 'text', 'includesString', 'count', true),
  column('code', 'alphanumeric', 'startsWith', 'first', true),
  column('age', 'basic', 'inNumberRange', 'mean', false),
  column('visits', 'basic', 'inNumberRange', 'sum', false),
  column('progress', 'basic', 'inNumberRange', 'median', false),
  column('status', 'text', 'equalsString', 'count', true),
  column('region', 'text', 'equalsString', 'max', true),
].map((definition, index) => ({ ...definition, index }))

function randomInt(seed) {
  return (limit) => {
    seed = (seed + 0x6d2b79f5) | 0
    let bits = Math.imul(seed ^ (seed >>> 15), seed | 1)
    bits ^= bits + Math.imul(bits ^ (bits >>> 7), bits | 61)
    return Math.floor(((bits ^ (bits >>> 14)) >>> 0) / 4294967296 * limit)
  }
}

function people(input) {
  const draw = randomInt(input.seed + input.salt)
  return Array.from({ length: input.rows }, () => [
    FIRST[draw(FIRST.length)],
    LAST[draw(LAST.length)],
    'abcdefgh'[draw(8)] + draw(400) + '-' + draw(30),
    draw(40) === 0 ? undefined : 18 + draw(60),
    draw(1000),
    draw(10000) / 100,
    STATUS[draw(STATUS.length)],
    REGION[draw(REGION.length)],
  ])
}

// null is never a cell value. An undefined age or aggregate is a cached result.
const slots = (count) => new Array(count).fill(null)

function makeRow(id, index, original, depth, parentId) {
  const count = original.length
  return {
    id, index, original, depth, parentId, subRows: [], group: undefined,
    values: slots(count), uniqueValues: slots(count), groupingValues: slots(count),
    columnFilters: slots(count + 1), columnFiltersMeta: slots(count),
  }
}

function getValue(row, column) {
  const { index } = column
  const { group, values } = row
  if (!group) {
    if (values[index] === null) values[index] = row.original[index]
    return values[index]
  }

  // A sorted copy shares the group's original children and its lazily allocated cache.
  const level = group.columns.indexOf(column)
  if (level >= 0 && level <= row.depth) {
    if (values[index] === null) values[index] = getValue(group.members[0], column)
    return values[index]
  }
  const cache = group.aggregates ??= slots(values.length)
  if (cache[index] === null) cache[index] = aggregate(group, column)
  return cache[index]
}

// Select the upper middle element. Limit the total length scanned by partitions
// before falling back to sorting, including the upstream fallback for NaN.
function median(values) {
  if (!values.length) return undefined
  const middle = Math.floor(values.length / 2)
  let budget = values.includes(NaN) ? 0 : 8 * values.length
  let low = 0
  let high = values.length - 1
  while (low < high) {
    budget -= high - low + 1
    if (budget < 0) {
      values.sort((a, b) => a - b)
      return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2
    }
    const pivot = values[Math.floor((low + high) / 2)]
    let left = low
    let right = high
    while (left <= right) {
      while (values[left] < pivot) left++
      while (values[right] > pivot) right--
      if (left <= right) {
        const value = values[left]
        values[left++] = values[right]
        values[right--] = value
      }
    }
    if (middle <= right) high = right
    else if (middle >= left) low = left
    else break
  }
  if (values.length % 2) return values[middle]
  let lower = values[0]
  for (let i = 1; i < middle; i++) lower = Math.max(lower, values[i])
  return (lower + values[middle]) / 2
}

function merge(kind, results) {
  switch (kind) {
    case 'first': return results[0]
    case 'count':
    case 'sum': return results.reduce((sum, value) => typeof value === 'number' ? sum + value : sum, 0)
    case 'max': return results.reduce(larger, undefined)
    default: throw new Error('Cannot merge ' + kind)
  }
}

function larger(max, value) {
  return typeof value === 'number' && (max === undefined || value > max) ? value : max
}

function aggregate({ members, children }, column) {
  const kind = column.aggregation
  if ((kind === 'sum' || kind === 'count' || kind === 'max' || kind === 'first') &&
      children.length && children.every(row => row.group && row.group.column !== column)) {
    // Even first reads all the sub-results, filling their caches.
    return merge(kind, children.map(row => getValue(row, column)))
  }
  switch (kind) {
    case 'count': return members.length
    case 'first': return getValue(members[0], column)
    case 'uniqueCount': {
      const distinct = new Set()
      for (const row of members) distinct.add(getValue(row, column))
      return distinct.size
    }
    case 'max': {
      let max
      for (const row of members) max = larger(max, getValue(row, column))
      return max
    }
    case 'median': {
      const numbers = []
      for (const row of members) {
        const value = getValue(row, column)
        if (typeof value === 'number') numbers.push(value)
      }
      return median(numbers)
    }
    case 'sum': {
      let total = 0
      for (const row of members) {
        const value = getValue(row, column)
        if (typeof value === 'number') total += value
      }
      return total
    }
    case 'mean': {
      let total = 0
      let count = 0
      for (const row of members) {
        const value = getValue(row, column)
        if (value !== undefined && !Number.isNaN(+value)) {
          total += +value
          count++
        }
      }
      return count ? total / count : undefined
    }
    default: throw new Error('Unknown aggregation ' + kind)
  }
}

function core(data) {
  const rows = []
  const flatRows = []
  const rowsById = new Map()
  for (let i = 0; i < data.length; i++) {
    const row = makeRow(String(i), i, data[i], 0, undefined)
    rows.push(row)
    flatRows.push(row)
    rowsById.set(row.id, row)
  }
  return { rows, flatRows, rowsById }
}

function resolveFilter(column, value, kind = column.filter) {
  if (kind === 'inNumberRange') {
    let [low, high] = value
    if (Number.isNaN(low)) low = -Infinity
    if (Number.isNaN(high)) high = Infinity
    return { column, kind, value: low > high ? [high, low] : [low, high] }
  }
  return { column, kind, value: value.toLowerCase() }
}

function testFilter(row, { column, kind, value }) {
  const cell = getValue(row, column)
  if (kind === 'inNumberRange') {
    return typeof cell === 'number' && cell >= value[0] && cell <= value[1]
  }
  if (cell === undefined) return false
  const text = String(cell).toLowerCase()
  switch (kind) {
    case 'includesString': return text.includes(value)
    case 'startsWith': return text.startsWith(value)
    case 'equalsString': return text === value
    default: throw new Error('Unknown filter ' + kind)
  }
}

function resetFilters(row, count) {
  row.columnFilters = slots(count + 1)
  row.columnFiltersMeta = slots(count)
}

function filtered(source, filters, search, columns, byId) {
  const count = columns.length
  if (!source.rows.length || (!filters.length && !search)) {
    for (const row of source.flatRows) resetFilters(row, count)
    return source
  }
  const active = filters.map(({ id, value }) => resolveFilter(byId.get(id), value))
  const global = search
    ? columns.filter(column => column.global).map(column => resolveFilter(column, search, 'includesString'))
    : []
  const required = active.map(filter => filter.column.index)
  if (global.length) required.push(count)

  // Mark all rows before filtering. A failed column does not suppress the other tests.
  for (const row of source.flatRows) {
    resetFilters(row, count)
    for (const filter of active) row.columnFilters[filter.column.index] = testFilter(row, filter)
    if (global.length) row.columnFilters[count] = global.some(filter => testFilter(row, filter))
  }
  const flatRows = []
  const rowsById = new Map()
  const maxFilterDepth = 100
  function visit(input, depth) {
    const rows = []
    for (const row of input) {
      if (depth <= maxFilterDepth && required.some(index => row.columnFilters[index] === false)) continue
      let result = row
      if (row.subRows.length && depth < maxFilterDepth) {
        result = makeRow(row.id, row.index, row.original, row.depth, row.parentId)
        result.columnFilters = row.columnFilters
        result.columnFiltersMeta = row.columnFiltersMeta
      }
      rows.push(result)
      flatRows.push(result)
      rowsById.set(row.id, result)
      if (row.subRows.length) {
        const children = visit(row.subRows, depth + 1)
        if (result !== row) result.subRows = children
      }
    }
    return rows
  }
  return { rows: visit(source.rows, 0), flatRows, rowsById }
}

function grouped(source, grouping, byId) {
  function reset(rows, depth, parentId) {
    for (const row of rows) {
      row.depth = depth
      row.parentId = parentId
      if (row.subRows.length) reset(row.subRows, depth + 1, row.id)
    }
  }

  if (!source.rows.length || !grouping.length) {
    reset(source.rows, 0, undefined)
    return source
  }
  const columns = grouping.map(id => byId.get(id))
  const flatRows = []
  const rowsById = new Map()
  let indexed = true

  function collectLeaves(rows, leaves) {
    for (const row of rows) {
      if (row.subRows.length) collectLeaves(row.subRows, leaves)
      else leaves.push(row)
    }
  }

  function appendRows(rows, depth, parentId, leaves) {
    for (const row of rows) {
      row.depth = depth
      if (parentId !== undefined) row.parentId = parentId
      flatRows.push(row)
      rowsById.set(row.id, row)
      if (row.subRows.length) row.subRows = appendRows(row.subRows, depth + 1, undefined, leaves)
      else leaves?.push(row)
    }
    return rows.slice()
  }

  function groupRows(rows, depth, parentId) {
    const column = columns[depth]
    const buckets = new Map()
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i]
      // A flat, complete index lets the final group skip indexing its members again.
      if (depth === 0 && indexed) {
        const key = String(i)
        if (source.rowsById.get(key) === row) rowsById.set(key, row)
        else indexed = false
      }
      const key = String(getValue(row, column))
      let bucket = buckets.get(key)
      if (!bucket) {
        const name = column.id + ':' + key
        bucket = { id: parentId ? parentId + '>' + name : name, members: [], hasSubRows: false }
        buckets.set(key, bucket)
      }
      bucket.members.push(row)
      if (row.subRows.length) {
        bucket.hasSubRows = true
        indexed = false
      }
    }

    const result = []
    for (const [key, { id, members, hasSubRows }] of buckets) {
      const position = flatRows.length
      flatRows.push(undefined)
      let children
      const leafRows = hasSubRows ? [] : members
      if (depth + 1 < columns.length) {
        children = groupRows(members, depth + 1, id)
        if (hasSubRows) collectLeaves(members, leafRows)
      } else if (indexed) {
        children = members.slice()
        for (const row of members) {
          row.depth = depth + 1
          row.parentId = id
          flatRows.push(row)
        }
      } else {
        children = appendRows(members, depth + 1, id, hasSubRows ? leafRows : undefined)
      }
      const row = makeRow(id, result.length, leafRows[0].original, depth, parentId)
      row.subRows = children
      row.group = { column, key, columns, members, children, leafRows, aggregates: undefined }
      flatRows[position] = row
      rowsById.set(id, row)
      result.push(row)
    }
    return result
  }
  return { rows: groupRows(source.rows, 0, undefined), flatRows, rowsById }
}

const compare = (a, b) => a === b ? 0 : a > b ? 1 : -1
const digit = code => code >= 48 && code <= 57
const lower = code => code >= 65 && code <= 90 ? code + 32 : code

function remainingChunks(text, start) {
  let chunks = 0
  let previous = start ? digit(text.charCodeAt(start - 1)) : undefined
  for (let i = start; i < text.length; i++) {
    const numeric = digit(text.charCodeAt(i))
    if (numeric !== previous) chunks++
    else if (!chunks) return 1
    previous = numeric
  }
  return chunks
}

// Compare the ASCII codes in place. Numeric runs compare by value without
// caching a tokenised representation on the row.
function compareChunks(a, b) {
  let i = 0
  let j = 0
  while (i < a.length && j < b.length) {
    const x = a.charCodeAt(i)
    const y = b.charCodeAt(j)
    if (digit(x) !== digit(y)) {
      const order = digit(x) ? 1 : -1
      return i ? -order : order
    }
    if (!digit(x)) {
      if (x !== y) {
        const order = compare(lower(x), lower(y))
        if (order) return order
      }
      i++
      j++
      continue
    }
    const startA = i
    const startB = j
    let left = 0
    let right = 0
    while (i < a.length && digit(a.charCodeAt(i))) left = left * 10 + a.charCodeAt(i++) - 48
    while (j < b.length && digit(b.charCodeAt(j))) right = right * 10 + b.charCodeAt(j++) - 48
    if (left >= 1e15) left = parseInt(a.slice(startA, i), 10)
    if (right >= 1e15) right = parseInt(b.slice(startB, j), 10)
    if (left !== right) return compare(left, right)
  }
  return remainingChunks(a, i) - remainingChunks(b, j)
}

function compareValues(a, b, column) {
  const x = getValue(a, column)
  const y = getValue(b, column)
  switch (column.sort) {
    case 'basic': return compare(x, y)
    case 'text': return compare(String(x).toLowerCase(), String(y).toLowerCase())
    case 'alphanumeric':
      if (Number.isSafeInteger(x) && Number.isSafeInteger(y) && x >= 0 && y >= 0) return compare(x, y)
      return compareChunks(String(x), String(y))
    default: throw new Error('Unknown sort ' + column.sort)
  }
}

function sorted(source, sorting, byId) {
  const keys = sorting.map(({ id, desc }) => ({ column: byId.get(id), desc }))
  if (!source.rows.length || !keys.length) return source

  function compareRows(a, b) {
    for (const { column, desc } of keys) {
      let order = 0
      if (column.sortUndefined) {
        const missingA = getValue(a, column) === undefined
        const missingB = getValue(b, column) === undefined
        if (missingA && missingB) continue
        if (missingA !== missingB) order = missingA ? column.sortUndefined : -column.sortUndefined
      }
      if (!order) order = compareValues(a, b, column)
      if (order) return desc !== column.invertSorting ? -order : order
    }
    return a.index - b.index
  }

  const flatRows = []
  function sortRows(input) {
    const rows = input.slice().sort(compareRows)
    let changed = false
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i]
      if (row !== input[i]) changed = true
      const position = flatRows.length
      flatRows.push(row)
      if (row.subRows.length) {
        const children = sortRows(row.subRows)
        if (children.changed) {
          rows[i] = { ...row, subRows: children.rows }
          flatRows[position] = rows[i]
          changed = true
        }
      }
    }
    return { rows, changed }
  }
  return { rows: sortRows(source.rows).rows, flatRows, rowsById: source.rowsById }
}

function expanded(source, state) {
  if (!source.rows.length || (state !== true && !state.size)) return source
  const rows = []
  function visit(row) {
    rows.push(row)
    if (row.subRows.length && (state === true || state.get(row.id))) row.subRows.forEach(visit)
  }
  source.rows.forEach(visit)
  return { ...source, rows }
}

function paginated(source, { pageIndex, pageSize }) {
  if (!source.rows.length) return source
  const start = pageIndex * pageSize
  const rows = source.rows.slice(start, start + pageSize)
  const flatRows = []
  const seen = new Set()
  // A page can include a group and some of its descendants. Its flat model
  // includes each descendant once, even those outside the visible page.
  function visit(row) {
    if (seen.has(row.id)) return
    seen.add(row.id)
    flatRows.push(row)
    if (row.subRows.length) row.subRows.forEach(visit)
  }
  rows.forEach(visit)
  return { rows, flatRows, rowsById: source.rowsById }
}

const sameItems = (a, b, same = Object.is) =>
  a === b || (a.length === b.length && a.every((item, i) => same(item, b[i])))

function sameFilter(a, b) {
  if (a.id !== b.id) return false
  return a.value === b.value || (Array.isArray(a.value) && Array.isArray(b.value) && sameItems(a.value, b.value))
}

function memo(compute) {
  let previous
  let result
  return (...inputs) => {
    if (!previous || !sameItems(previous, inputs)) {
      result = compute(...inputs)
      previous = inputs
    }
    return result
  }
}

const indexColumns = columns => new Map(columns.map(column => [column.id, column]))

function createTable(data, columns, pageSize) {
  const byId = indexColumns(columns)
  let sorting = []
  let filters = []
  let search
  let grouping = []
  let expansion = new Map()
  let pagination = { pageIndex: 0, pageSize }

  const leaves = memo(ids => ids.length
    ? [...ids.map(id => byId.get(id)), ...columns.filter(column => !ids.includes(column.id))]
    : columns)
  const leafIndex = memo(indexColumns)
  const coreModel = memo(core)
  // Changing grouping alone leaves the filtered model intact. Display order
  // is consulted only on the next filter change.
  const filterModel = memo((source, filters, search) => filtered(source, filters, search, leaves(grouping), byId))
  const groupModel = memo((source, grouping) => grouped(source, grouping, byId))
  const sortModel = memo((source, sorting) => sorted(source, sorting, byId))
  const expandModel = memo(expanded)
  const pageModel = memo(paginated)

  const getFiltered = () => filterModel(coreModel(data), filters, search)
  const getGrouped = () => groupModel(getFiltered(), grouping)
  const getSorted = () => sortModel(getGrouped(), sorting)
  const getExpanded = () => expandModel(getSorted(), expansion)
  const getPage = () => pageModel(getExpanded(), pagination)

  return {
    getColumns: () => leaves(grouping),
    getFiltered, getGrouped, getSorted, getExpanded, getPage,
    setSorting(next) {
      if (!sameItems(sorting, next, (a, b) => a.id === b.id && a.desc === b.desc)) sorting = next
    },
    setFilters(update) {
      const lookup = leafIndex(leaves(grouping))
      const next = update(filters).filter(({ id, value }) => !lookup.has(id) || value !== '')
      if (!sameItems(filters, next, sameFilter)) filters = next
    },
    setSearch(next) { search = next },
    setGrouping(next) {
      if (!sameItems(grouping, next)) grouping = next
    },
    // Expanded maps are replaced outright. Repeated true is already identical.
    setExpanded(next) { expansion = next },
    setPagination(next) {
      if (pagination.pageIndex !== next.pageIndex || pagination.pageSize !== next.pageSize) pagination = next
    },
  }
}

function filterValue(id, draw) {
  switch (id) {
    case 'firstName': return FIRST[draw(FIRST.length)].slice(0, 2)
    case 'lastName': return LAST[draw(LAST.length)].slice(1, 3)
    case 'code': return 'ABCDEFGH'[draw(8)] + (1 + draw(9))
    case 'age': {
      const low = 18 + draw(40)
      return [low, low + 5 + draw(30)]
    }
    case 'visits': {
      const low = draw(700)
      return [low + 300, low]
    }
    case 'progress': {
      const low = draw(60)
      return [low + 0.5, low + 40.25]
    }
    case 'status': return STATUS[draw(STATUS.length)]
    case 'region': return REGION[draw(REGION.length)]
    default: throw new Error('Unknown column ' + id)
  }
}

function act(table, op, draw, pageSize) {
  if (op !== 'page') table.setPagination({ pageIndex: 0, pageSize })
  const count = COLUMNS.length
  switch (op) {
    case 'sort':
      table.setSorting([{ id: COLUMNS[draw(count)].id, desc: draw(2) === 1 }])
      break
    case 'multisort': {
      const first = draw(count)
      const desc = draw(2) === 1
      const second = (first + 1 + draw(count - 1)) % count
      table.setSorting([{ id: COLUMNS[first].id, desc }, { id: COLUMNS[second].id, desc: draw(2) === 1 }])
      break
    }
    case 'unsort': table.setSorting([]); break
    case 'filter':
    case 'narrow': {
      const id = COLUMNS[draw(count)].id
      const value = filterValue(id, draw)
      table.setFilters(old => op === 'filter' ? [{ id, value }] : [...old.filter(item => item.id !== id), { id, value }])
      break
    }
    case 'unfilter': table.setFilters(() => []); break
    case 'search': table.setSearch(SEARCH[draw(SEARCH.length)]); break
    case 'unsearch': table.setSearch(undefined); break
    case 'group': table.setGrouping(GROUPINGS[draw(GROUPINGS.length)]); break
    case 'ungroup': table.setGrouping([]); break
    case 'expand': table.setExpanded(true); break
    case 'collapse': table.setExpanded(new Map()); break
    case 'open': {
      const selected = new Map()
      for (const row of table.getSorted().rows.slice(0, 5)) selected.set(row.id, true)
      table.setExpanded(selected)
      break
    }
    case 'page': {
      const pages = Math.ceil(table.getExpanded().rows.length / pageSize)
      table.setPagination({ pageIndex: draw(Math.max(1, pages)), pageSize })
      break
    }
  }
}

const mix = (hash, number) => (Math.imul(hash, 31) + number) | 0

function mixString(hash, text) {
  for (let i = 0; i < text.length; i++) hash = mix(hash, text.charCodeAt(i))
  return hash
}

export function run(input) {
  const table = createTable(people(input), COLUMNS, input.pageSize)
  const draw = randomInt(input.seed)
  const columns = table.getColumns()
  const steps = []
  let hash = 0

  function render(op) {
    const page = table.getPage()
    const cells = []
    for (const row of page.rows) {
      hash = mix(mixString(hash, row.id), row.depth)
      const line = [row.id, row.depth, row.subRows.length]
      for (const column of columns) {
        const value = getValue(row, column)
        if (typeof value === 'string') hash = mixString(hash, value)
        else if (value !== undefined) hash = mix(hash, value)
        if (input.detail) line.push(value ?? null)
      }
      if (input.detail) cells.push(line)
    }
    const step = [
      op, table.getFiltered().flatRows.length, table.getGrouped().rows.length,
      table.getExpanded().rows.length, page.rows.length, page.flatRows.length, hash,
    ]
    if (input.detail) step.push(cells)
    steps.push(step)
  }

  render('mount')
  for (let i = 0; i < input.repeat; i++) {
    for (const op of input.script) {
      act(table, op, draw, input.pageSize)
      render(op)
    }
  }
  return steps
}
