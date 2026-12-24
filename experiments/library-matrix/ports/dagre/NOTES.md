# dagre ports

All ports implement the layout pipeline of `@dagrejs/dagre` 3.1.5 and the graph of `@dagrejs/graphlib`
that it runs on, function by function, with the seeded driver of `libraries/dagre/reference.mjs` in the
port's language.

## What every port does

- Every graph (input, layout, simplified, tree, layer, block and constraint graphs) is keyed by string
  ids in insertion-ordered maps. The four adjacency maps per node, the edge id built by string
  concatenation on every edge lookup, and the fresh array returned by `nodes()`, `edges()`, `inEdges()`,
  `outEdges()`, `predecessors()`, `successors()` and `children()` are all kept.
- The redundant work of the original is kept: `simplify` and `asNonCompoundGraph` copies, the slack
  recomputed twice per comparison in `enterEdge`, `initLowLimValues` and `initCutValues` over the whole
  tree after every exchange, the edge scans of `leaveEdge` and `findMinSlackEdge`, a new layer matrix per
  sweep, the shallow or deep copy of the best layering, the pairwise scan of equal barycenters, a new
  block graph per alignment, and the deep copy of all node labels, which is kept with the input graph.
- `compareByOldOrder` runs in the comparators as in the original (two node lookups per call), with no old
  nodes, so it returns 0.
- The unique-id counter restarts at each `run`. The original's counter keeps growing, so its generated
  names get longer; no result depends on them.
- Reductions that build a new accumulator object per step (`barycenter`, `findSmallestWidthAlignment`)
  are loops with local variables.

## What no port does

The driver cannot reach these, and the contract leaves them out: clusters, the other rankers, greedy
`acyclic`, custom orders and dynamic layout. A node with children is an error. The passes that only look
for clusters still run, in the original's order, because the original pays for them on a flat graph too:
the edge walk over the set of isolated children, `sumWeights`, the `nestingEdge` test in `cleanup`,
`assignRankMinMax`, the path walk of `parentDummyChains`, `addBorderSegments`, `expandSubgraphs`,
`removeBorderNodes` and the scan of `findType2Conflicts`. `constraints`, `corePath`, `align` and
`rankalign` are implemented and stay at their defaults, so the corpus does not check their other values.
`canonicalize` lower-cases the keys of a label, which has no meaning for typed records.

## Rust, Scala.js, Kotlin, Dart and GopherJS

| Language | Ordered map | Labels | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `ordered_map.rs`: a `HashMap` from key to slot and a `Vec` of slots. | `Rc` records with `Cell` and `RefCell` fields; `Option` for fields that may be absent. No `unsafe`. | `HashMap`, `HashSet`, `sort_by` |
| Scala.js | The engine's `Map` and `Set`, through two small facades. | Classes with `var` fields; `js.UndefOr` for optional numbers, `null` for absent references. | `js.Array`, the engine's sort |
| Kotlin | `linkedStringMapOf`, `linkedStringSetOf`, `stringSetOf`. | Classes with `var` fields and nullable types. | `ArrayList`, `sortWith` |
| Dart | Map and set literals, which keep insertion order. | Classes with nullable fields. | `List`, `Map`, `Set` |
| GopherJS | `ordered_map.go`: a Go `map` to entries that are also in a doubly linked list. | Pointers to structs; `hasRank`, `hasPosition` and similar flags, `""` for an absent name. | Go `map`, `append` |

Common to the five:

- Ranks, orders and minlens are ints; weights, cut values and coordinates are doubles. The rank of a
  label, `(w - v) / 2 + v`, is exact, since every rank difference is even at that point. The two median
  neighbours come from an integer floor and ceil of `(size - 1) / 2`.
- Dummy kinds are enums in Rust, Kotlin and Dart and string constants in Scala.js and Go. The
  `toLowerCase()` of `labelpos` in `sep` is gone.
- The deep copy of the node labels is a typed copy, not a trip through JSON text, as in the other four
  ports. The original's `JSON.parse(JSON.stringify(…))` is probably slower, which favours all nine.
- `mix` truncates the fractional sum before it wraps to 32 bits, as `| 0` does.

### Forced deviations

- **Rust** has no insertion-ordered map in `std`. With the `indexmap` crate, `swap_remove` changes the
  order and `shift_remove` is linear, so the port has its own: a removal leaves an empty slot, and the
  slots are compacted when more than half are empty. Removal takes amortised constant time.
- **Go** iterates over a `map` in random order, hence the linked list. Removal takes constant time.
- **Rust** ownership: methods such as `nodes()` return a fresh vector of borrowed ids, and a pass that
  removes nodes or edges while it walks copies the ids first (`owned`, `owned_edges`). The points of an
  edge are copied to the input label, where the original shares the array. The better layering is moved
  where the original makes a shallow copy. The conflict entries sit in one vector and refer to each other
  by place.
- **Rust** gives the root of a layer graph a blank label, because every node has one there; the original
  leaves it undefined.
- **Dart** promises no stable sort in `List.sort`, and **Go** calls `sort` through interfaces, which makes
  every caller resumable in GopherJS. Both ports have their own stable sort.
- The recursive walks are recursive in all five. `bench-large` passes in Node with a 100 KB stack.

### What favours or hurts a language

- Scala.js uses the engine's `Map` and arrays directly, so its code is the closest to the original's.
- Rust looks a key up in the engine's `Map` and then in the slots, one step more than the original. Its
  bundle is large (279 KB), since each generic graph and sort is compiled per type.
- Kotlin's maps for string keys sit on the engine's; `nodesByRank` is a hash map keyed by int.
- Dart checks types at calls of its generic graph class, and its sort is compiled Dart code.
- GopherJS prefixes each map key with `"$"`, so every lookup builds a string on top of the edge id. This
  works against it. Generic code is compiled per type, which gives 270 KB.

## ReScript, Melange, js_of_ocaml and Elm

These four run the same passes as the other five.

| Language | Graph and labels | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| ReScript | A record of JS `Map`s keyed by string; mutable records as labels, shared by reference. | None beyond the common ones below. | `Map`, `Set`, `Array.from`, `Array.prototype.sort` |
| Melange | As ReScript. | As ReScript. | The same, through `[@@mel.*]` externals |
| js_of_ocaml | The same OCaml modules as Melange, except `vec`, `string_map`, `string_set`, `prim` and `host`. | The ordered map is written in OCaml, see below. | `String.hash` on every map access, `Array.stable_sort` |
| Elm · persistent data | Immutable records in `Array` stores; the graphs hold indices. | See below. | `Dict`, `Set`, `Array`, `List.sortBy`, `List.sortWith` |

Common to the four:

- Ranks, orders, weights and cut values are ints. The rank of a label, `(w - v) / 2 + v`, is exact, since
  every rank difference is even at that point.
- Dummy kinds and `labelpos` are variants, so the comparisons of `dummy` strings and the `toLowerCase()` of
  `labelpos` in `sep` are gone. Fields that a label may lack are options. In OCaml, `rank` and the tree's
  `parent` have a sentinel instead, because `Some` allocates in js_of_ocaml.
- `nodesByRank` is an array by rank in ReScript, Melange and js_of_ocaml, and a `Dict` in Elm.
- Graphlib's plain objects used as dictionaries are ordered maps (`Map` in ReScript and Melange). No key
  looks like an array index, so the order is the same; the engine's cost for `delete` and for iteration
  differs.
- The deep copy of the node labels is a typed copy, not a trip through JSON text. The original's
  `JSON.parse(JSON.stringify(…))` is probably slower, which favours all four.

### Forced deviations

- **js_of_ocaml** has no insertion-ordered map. `Hashtbl` is unordered and `Map` is a sorted tree, so
  `string_map.ml` is a hash table whose entries are also in a doubly linked list. Removal takes constant
  time. Each lookup hashes the whole key in a runtime function, where an engine caches the hash in the string.
  Edge ids are built anew for each lookup, so an engine has to hash those as well. This works against it.
- **Elm** has no mutation, no hash map and no insertion-ordered map:
  - `OrderedDict` gives each entry a sequence number and holds it in a `Dict` by key and in a `Dict` by
    number. A lookup is one tree search with string comparisons, a write changes two trees, and `keys` and
    `values` walk the second. Maps whose order cannot be seen (adjacency by node, edge labels, `root`,
    `align`, coordinates) are plain `Dict`s. All of this is O(log n) where the original is O(1).
  - Labels that several graphs share and change sit once in an `Array`, and the graphs hold the index.
    A change is an `Array.set` of a new record that every graph sees. A read is a `Dict` lookup and an
    `Array.get`, one step more than the original. Labels that never change after they are set (simplified
    edges, layer edges, blocks) are values in the graph. So are the labels of the input graph, which only
    `updateInputGraph` changes.
  - `setRank` and `setOrder` build the 15-field record in full. Other changes use `{ n | … }`, which copies
    the fields in a generic loop.
  - `takeReversedPairs` is one loop where the original has two nested ones, because Elm turns only calls of
    a function to itself into a loop. `graphlib`'s walks keep an explicit stack, as a list.
  - The recursive walks (`acyclic`, `longestPath`, `tightTree`, `dfsAssignLowLim`, `initOrder`) take several
    JS frames per level. `bench-large` passes in Node with a 500 KB stack and fails with 250 KB; the default
    is 984 KB. The original and the other three pass with 100 KB. Much deeper graphs would fail in Elm first.
  - The snapshot has no purpose in Elm, where the old labels cannot change. It is built all the same.

### What favours or hurts a language

- ReScript and Melange use the engine's own `Map` and mutable records, so their code is close to the
  original's. They have the best starting point of the four.
- js_of_ocaml strings are JS strings here, but its map is not the engine's.
- Elm pays the most, in every pass: each write of a rank, an order or an edge allocates tree paths.
