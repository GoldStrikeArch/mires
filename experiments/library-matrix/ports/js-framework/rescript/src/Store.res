// The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
// `react-hooks` entry (libraries/js-framework/reference.mjs).
let mulberry32 = (seed: int) => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(s ^^^ s >>> 15, 1 ||| s)
    let t = (t + Math.Int.imul(t ^^^ t >>> 7, 61 ||| t)) ^^^ t
    let bits = Int.toFloat(t ^^^ t >>> 14)
    (bits < 0. ? bits + 4294967296. : bits) / 4294967296.
  }
}

let next = ref(mulberry32(0))
let nextId = ref(1)
let rows = ref(1000)

let reset = (~seed, ~firstId, ~count) => {
  next := mulberry32(seed)
  nextId := firstId
  rows := count
}

let random = max => mod(Float.toInt(Math.round(next.contents() * 1000.)), max)

let adjectives = [
  "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint",
  "clean", "elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly",
  "adorable", "important", "inexpensive", "cheap", "expensive", "fancy",
]
let colours = [
  "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange",
]
let nouns = [
  "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger",
  "pizza", "mouse", "keyboard",
]

type row = {id: int, label: string}
type state = {data: array<row>, selected: int}
type action = Run | RunLots | Add | Update | Clear | SwapRows | Remove(int) | Select(int)

let pick = words => words->Array.getUnsafe(random(Array.length(words)))

let buildData = count =>
  Array.fromInitializer(~length=count, _ => {
    let id = nextId.contents
    nextId := id + 1
    let adjective = pick(adjectives)
    let colour = pick(colours)
    let noun = pick(nouns)
    {id, label: `${adjective} ${colour} ${noun}`}
  })

let initialState = {data: [], selected: 0}

let reducer = ({data, selected}, action) =>
  switch action {
  | Run => {data: buildData(rows.contents), selected: 0}
  | RunLots => {data: buildData(rows.contents * 10), selected: 0}
  | Add => {data: data->Array.concat(buildData(rows.contents)), selected}
  | Update =>
    let newData = data->Array.copy
    let i = ref(0)
    while i.contents < Array.length(newData) {
      let r = newData->Array.getUnsafe(i.contents)
      newData->Array.setUnsafe(i.contents, {id: r.id, label: r.label ++ " !!!"})
      i := i.contents + 10
    }
    {data: newData, selected}
  | Clear => {data: [], selected: 0}
  | SwapRows =>
    let newData = data->Array.copy
    let last = rows.contents - 2
    if Array.length(data) > last {
      let d1 = newData->Array.getUnsafe(1)
      let d998 = newData->Array.getUnsafe(last)
      newData->Array.setUnsafe(1, d998)
      newData->Array.setUnsafe(last, d1)
    }
    {data: newData, selected}
  | Remove(id) =>
    let idx = data->Array.findIndex(d => d.id === id)
    {
      data: data->Array.slice(~start=0, ~end=idx)->Array.concat(data->Array.slice(~start=idx + 1)),
      selected,
    }
  | Select(id) => {data, selected: id}
  }
