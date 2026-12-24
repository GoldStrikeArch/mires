// The seeded program of libraries/tanstack-table/reference.mjs. The input record is the corpus
// object itself.

type input = {
  seed: int,
  salt: int,
  rows: int,
  pageSize: int,
  repeat: int,
  script: array<string>,
  detail: bool,
}

/** `Math.imul`: ReScript's `*` rounds before it wraps. */
let imul = Math.Int.imul

/** `(Math.imul(hash, 31) + value) | 0`, where the value may have a fraction. */
let mixNumber = (hash, value) => (imul(hash, 31)->Int.toFloat +. value)->Float.toInt

let mixString = (hash, text) => {
  let hash = ref(hash)
  for i in 0 to String.length(text) - 1 {
    hash := imul(hash.contents, 31) + text->String.charCodeAtUnsafe(i)
  }
  hash.contents
}

let mulberry32 = seed => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let t = imul(state.contents ^^^ state.contents >>> 15, 1 ||| state.contents)
    let t = t + imul(t ^^^ t >>> 7, 61 ||| t) ^^^ t
    let t = t ^^^ t >>> 14
    // ReScript drops `>>> 0` on an int, so read the sign bit apart.
    (t < 0 ? Int.toFloat(t) +. 4294967296. : Int.toFloat(t)) /. 4294967296.
  }
}

/** A random integer below n. */
let below = (next, n) => Math.floor(next() *. Int.toFloat(n))->Float.toInt

let pick = (next, items) => items->Array.getUnsafe(below(next, Array.length(items)))

let firstNames = [
  "Ada", "Alan", "Barbara", "Claude", "Dennis", "Donald", "Edsger", "Frances", "Grace", "Guido",
  "Hedy", "Jean", "John", "Karen", "Katherine", "Ken", "Leslie", "Linus", "Margaret", "Niklaus",
  "Radia", "Robin", "Shafi", "Tony",
]
let lastNames = [
  "Allen", "Backus", "Dijkstra", "Goldwasser", "Hamilton", "Hoare", "Hopper", "Johnson",
  "Kernighan", "Knuth", "Lamarr", "Lamport", "Liskov", "Lovelace", "Milner", "Perlman", "Ritchie",
  "Shannon", "Thompson", "Torvalds", "Turing", "Wirth",
]
let statuses = ["relationship", "complicated", "single"]
let regions = ["north", "south", "east", "west", "central", "coast", "island"]
let searches = ["an", "er", "th", "on", "li", "gr", "zz", "a1", "7"]

/** One value per column, in the order of `columns`. */
let makePeople = (next, count): array<array<Cell.t>> =>
  Array.fromInitializer(~length=count, _ => {
    let firstName = pick(next, firstNames)
    let lastName = pick(next, lastNames)
    let letter = "abcdefgh"->String.charAt(below(next, 8))
    let number = below(next, 400)
    let code = letter ++ Int.toString(number) ++ "-" ++ Int.toString(below(next, 30))
    let age = below(next, 40) === 0 ? Cell.Undefined : Number(Int.toFloat(18 + below(next, 60)))
    let visits = below(next, 1000)
    let progress = Int.toFloat(below(next, 10000)) /. 100.
    let status = pick(next, statuses)
    [
      Cell.Text(firstName),
      Text(lastName),
      Text(code),
      age,
      Number(Int.toFloat(visits)),
      Number(progress),
      Text(status),
      Text(pick(next, regions)),
    ]
  })

let column = (index, id, sortFn, filterFn, aggregationFn, enableGlobalFilter): Row.column => {
  index,
  id,
  sortFn,
  sortUndefined: 1,
  invertSorting: false,
  filterFn,
  aggregationFn,
  enableGlobalFilter,
}
let columns = [
  column(0, "firstName", Text, IncludesString, UniqueCount, true),
  column(1, "lastName", Text, IncludesString, Count, true),
  column(2, "code", Alphanumeric, StartsWith, First, true),
  column(3, "age", Basic, InNumberRange, Mean, false),
  column(4, "visits", Basic, InNumberRange, Sum, false),
  column(5, "progress", Basic, InNumberRange, Median, false),
  column(6, "status", Text, EqualsString, Count, true),
  column(7, "region", Text, EqualsString, Max, true),
]
let groupings = [
  ["status"],
  ["region"],
  ["region", "status"],
  ["status", "region", "firstName"],
]

let filterValue = (next, id): FilterFns.value =>
  switch id {
  | "firstName" => Search(pick(next, firstNames)->String.slice(~start=0, ~end=2))
  | "lastName" => Search(pick(next, lastNames)->String.slice(~start=1, ~end=3))
  | "code" =>
    let letter = "ABCDEFGH"->String.charAt(below(next, 8))
    Search(letter ++ Int.toString(1 + below(next, 9)))
  | "age" =>
    let low = 18 + below(next, 40)
    Range(Int.toFloat(low), Int.toFloat(low + 5 + below(next, 30)))
  | "visits" =>
    let low = below(next, 700)
    Range(Int.toFloat(low + 300), Int.toFloat(low))
  | "progress" =>
    let low = Int.toFloat(below(next, 60))
    Range(low +. 0.5, low +. 40.25)
  | "status" => Search(pick(next, statuses))
  | _ => Search(pick(next, regions))
  }

let columnId = index => (columns->Array.getUnsafe(index)).id

let act = (table, next, pageSize, op) => {
  // Every change but paging returns to the first page, as a grid does.
  if op !== "page" {
    table->Table.setPagination({pageIndex: 0, pageSize})
  }
  switch op {
  | "sort" =>
    let id = columnId(below(next, 8))
    table->Table.setSorting([{id, desc: below(next, 2) === 1}])
  | "multisort" =>
    let first = below(next, 8)
    let firstDesc = below(next, 2) === 1
    let second = mod(first + 1 + below(next, 7), 8)
    table->Table.setSorting([
      {id: columnId(first), desc: firstDesc},
      {id: columnId(second), desc: below(next, 2) === 1},
    ])
  | "unsort" => table->Table.setSorting([])
  | "filter" =>
    let id = columnId(below(next, 8))
    let value = filterValue(next, id)
    table->Table.setColumnFilters(_ => [{id, value}])
  | "narrow" =>
    let id = columnId(below(next, 8))
    let value = filterValue(next, id)
    table->Table.setColumnFilters(old => [...old->Array.filter(filter => filter.id !== id), {id, value}])
  | "unfilter" => table->Table.setColumnFilters(_ => [])
  | "search" => table->Table.setGlobalFilter(Some(pick(next, searches)))
  | "unsearch" => table->Table.setGlobalFilter(None)
  | "group" => table->Table.setGrouping(pick(next, groupings))
  | "ungroup" => table->Table.setGrouping([])
  | "expand" => table->Table.setExpanded(All)
  | "open" =>
    let expanded = Dict.make()
    Table.getSortedRowModel(table).rows
    ->Array.slice(~start=0, ~end=5)
    ->Array.forEach(row => expanded->Dict.set(row.id, true))
    table->Table.setExpanded(Rows(expanded))
  | "collapse" => table->Table.setExpanded(Rows(Dict.make()))
  | "page" =>
    let rowCount = Array.length(Table.getPrePaginatedRowModel(table).rows)
    let pages = Math.ceil(Int.toFloat(rowCount) /. Int.toFloat(pageSize))->Float.toInt
    table->Table.setPagination({pageIndex: below(next, Math.Int.max(pages, 1)), pageSize})
  | _ => ()
  }
}

let int = (number): JSON.t => Number(Int.toFloat(number))

/** Reads every cell of the visible page, and reports on the step. */
let render = (table, previousHash, detail, op): (int, JSON.t) => {
  let model = Table.getRowModel(table)
  let cells = []
  let hash = ref(previousHash)
  model.rows->Array.forEach(row => {
    hash := mixNumber(mixString(hash.contents, row.id), Int.toFloat(row.depth))
    let line = [JSON.String(row.id), int(row.depth), int(Array.length(row.subRows))]
    columns->Array.forEach(column => {
      let value = Row.getValue(row, column)
      switch value {
      | Text(text) => hash := mixString(hash.contents, text)
      | Number(number) => hash := mixNumber(hash.contents, number)
      | Undefined | Unset => ()
      }
      if detail {
        line->Array.push(
          switch value {
          | Text(text) => String(text)
          | Number(number) => Number(number)
          | Undefined | Unset => Null
          },
        )
      }
    })
    if detail {
      cells->Array.push(JSON.Array(line))
    }
  })
  let step = [
    JSON.String(op),
    int(Array.length(Table.getFilteredRowModel(table).flatRows)),
    int(Array.length(Table.getGroupedRowModel(table).rows)),
    int(Array.length(Table.getPrePaginatedRowModel(table).rows)),
    int(Array.length(model.rows)),
    int(Array.length(model.flatRows)),
    int(hash.contents),
  ]
  if detail {
    step->Array.push(Array(cells))
  }
  (hash.contents, Array(step))
}

let run = input => {
  let {pageSize, detail} = input
  let data = makePeople(mulberry32(input.seed + input.salt), input.rows)
  let next = mulberry32(input.seed)
  let table = Table.make(~data, ~columns, ~pagination={pageIndex: 0, pageSize})
  let (firstHash, mount) = render(table, 0, detail, "mount")
  let hash = ref(firstHash)
  let out = [mount]
  for _ in 1 to input.repeat {
    input.script->Array.forEach(op => {
      act(table, next, pageSize, op)
      let (nextHash, step) = render(table, hash.contents, detail, op)
      hash := nextHash
      out->Array.push(step)
    })
  }
  out
}
