// The table's state: js-framework-benchmark's row data, seeded, with more kinds of reorder.
import { mulberry32 } from './random.mjs'

let next = mulberry32(0)
let nextId = 1

export const seed = (value, firstId) => {
  next = mulberry32(value)
  nextId = firstId
}

const random = (max) => Math.floor(next() * max)

const A = ['pretty', 'large', 'big', 'small', 'tall', 'short', 'long', 'handsome', 'plain', 'quaint', 'clean',
  'elegant', 'easy', 'angry', 'crazy', 'helpful', 'mushy', 'odd', 'unsightly', 'adorable', 'important', 'inexpensive',
  'cheap', 'expensive', 'fancy', 'naïve']
const C = ['red', 'yellow', 'blue', 'green', 'pink', 'brown', 'purple', 'brown', 'white', 'black', 'orange', '紫色']
const N = ['table', 'chair', 'house', 'bbq', 'desk', 'car', 'pony', 'cookie', 'sandwich', 'burger', 'pizza', 'mouse',
  'keyboard', '🦊']

const label = () => {
  const a = A[random(A.length)]
  const c = C[random(C.length)]
  const n = N[random(N.length)]
  return `${a} ${c} ${n}`
}

const createRow = () => {
  const id = nextId++
  return { id, label: label() }
}

const createRows = (count) => {
  const rows = []
  for (let i = 0; i < count; i++) rows.push(createRow())
  return rows
}

export const shuffled = (items) => {
  const out = items.slice()
  for (let i = out.length - 1; i > 0; i--) {
    const j = random(i + 1)
    const item = out[i]
    out[i] = out[j]
    out[j] = item
  }
  return out
}

export const sample = (items, least) => shuffled(items).slice(0, least + random(items.length - least + 1))

export const emptyTable = { rows: [], selected: 0 }

const editTenth = (rows) => {
  const out = rows.slice()
  for (let edits = Math.ceil(rows.length / 10); edits > 0; edits--) {
    const index = random(rows.length)
    out[index] = { id: rows[index].id, label: label() }
  }
  return out
}

const swapped = (rows) => {
  if (rows.length < 2) return rows
  const out = rows.slice()
  const i = random(rows.length)
  const j = random(rows.length)
  out[i] = rows[j]
  out[j] = rows[i]
  return out
}

const inserted = (rows) => {
  const out = []
  for (const row of rows) {
    if (random(10) === 0) out.push(createRow())
    out.push(row)
  }
  out.push(createRow())
  return out
}

export const reduce = (table, action) => {
  const { rows, selected } = table
  switch (action.type) {
    case 'create': return { rows: createRows(action.count), selected: 0 }
    case 'append': return { rows: rows.concat(createRows(action.count)), selected }
    case 'update': return { rows: rows.map((row, i) => i % 10 === 0 ? { id: row.id, label: row.label + ' !!!' } : row), selected }
    case 'edit': return { rows: editTenth(rows), selected }
    case 'shuffle': return { rows: shuffled(rows), selected }
    case 'swap': return { rows: swapped(rows), selected }
    case 'insert': return { rows: inserted(rows), selected }
    case 'drop': return { rows: rows.filter(() => random(10) !== 0), selected }
    case 'reverse': return { rows: rows.slice().reverse(), selected }
    case 'clear': return { rows: [], selected: 0 }
    case 'remove': return { rows: rows.filter((row) => row.id !== action.id), selected }
    case 'select': return { rows, selected: action.id }
  }
}
