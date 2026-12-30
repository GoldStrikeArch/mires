// The table's state (libraries/preact/store.mjs).
type row = {id: int, label: string}
type table = {rows: array<row>, selected: int}

type action =
  | Create(int)
  | Append(int)
  | Update
  | Edit
  | Shuffle
  | Swap
  | Insert
  | Drop
  | Reverse
  | Clear
  | Remove(int)
  | Select(int)

let next = ref(Random.mulberry32(0))
let nextId = ref(1)

let seed = (value, firstId) => {
  next := Random.mulberry32(value)
  nextId := firstId
}

let random = max => Math.Int.floor(next.contents() *. Int.toFloat(max))

let adjectives = [
  "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean",
  "elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important",
  "inexpensive", "cheap", "expensive", "fancy", "naïve",
]
let colours = [
  "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange", "紫色",
]
let nouns = [
  "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse",
  "keyboard", "🦊",
]

let pick = words => words->Array.getUnsafe(random(words->Array.length))

let label = () => {
  let adjective = pick(adjectives)
  let colour = pick(colours)
  let noun = pick(nouns)
  `${adjective} ${colour} ${noun}`
}

let createRow = () => {
  let id = nextId.contents
  nextId := id + 1
  {id, label: label()}
}

let createRows = count => Array.fromInitializer(~length=count, _ => createRow())

let swapItems = (items, i, j) => {
  let item = items->Array.getUnsafe(i)
  items->Array.setUnsafe(i, items->Array.getUnsafe(j))
  items->Array.setUnsafe(j, item)
}

let shuffled = items => {
  let out = items->Array.copy
  for i in out->Array.length - 1 downto 1 {
    out->swapItems(i, random(i + 1))
  }
  out
}

let sample = (items, least) => {
  let items = shuffled(items)
  items->Array.slice(~start=0, ~end=least + random(items->Array.length - least + 1))
}

let emptyTable = {rows: [], selected: 0}

let editTenth = rows => {
  let length = rows->Array.length
  let out = rows->Array.copy
  for _ in 1 to (length + 9) / 10 {
    let index = random(length)
    out->Array.setUnsafe(index, {id: (rows->Array.getUnsafe(index)).id, label: label()})
  }
  out
}

let swapped = rows =>
  if rows->Array.length < 2 {
    rows
  } else {
    let out = rows->Array.copy
    let i = random(rows->Array.length)
    let j = random(rows->Array.length)
    out->swapItems(i, j)
    out
  }

let inserted = rows => {
  let out = []
  rows->Array.forEach(row => {
    if random(10) === 0 {
      out->Array.push(createRow())
    }
    out->Array.push(row)
  })
  out->Array.push(createRow())
  out
}

let reduce = ({rows, selected} as table, action) =>
  switch action {
  | Create(count) => {rows: createRows(count), selected: 0}
  | Append(count) => {...table, rows: rows->Array.concat(createRows(count))}
  | Update => {
      ...table,
      rows: rows->Array.mapWithIndex((row, i) => mod(i, 10) === 0 ? {...row, label: row.label ++ " !!!"} : row),
    }
  | Edit => {...table, rows: editTenth(rows)}
  | Shuffle => {...table, rows: shuffled(rows)}
  | Swap => {...table, rows: swapped(rows)}
  | Insert => {...table, rows: inserted(rows)}
  | Drop => {...table, rows: rows->Array.filter(_ => random(10) !== 0)}
  | Reverse => {...table, rows: rows->Array.toReversed}
  | Clear => {rows: [], selected: 0}
  | Remove(id) => {rows: rows->Array.filter(row => row.id !== id), selected}
  | Select(id) => {rows, selected: id}
  }
