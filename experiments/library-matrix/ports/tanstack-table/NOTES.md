# `@tanstack/table-core` 9.3.4: port notes

Every port has the original's pipeline (core, filtered, grouped, sorted, expanded, paginated), one
memo per model, one cache slot per row and column, and aggregations that run when a group value is
first read. Columns are run-time data: their functions are looked up by kind for each value.

| Port | Representation | Deviations and why | Standard library in the hot path |
| --- | --- | --- | --- |
| Rust | `Rc<Row>` with interior mutability only for what later models change; `enum Value` with `Rc<str>` | Caches are `OnceCell`s, read by reference. A copy of a row shares its caches through an `Rc`. | `Rc`, `Vec`, `slice::sort_by`; `mires::collections::HashMap` |
| ReScript | Records; an unboxed variant, so a cell is a plain JS value | None beyond the common ones | JS arrays, `Map`, `Set`, native sort |
| Melange | Same OCaml core as js_of_ocaml; boxed cells (`Text`, `Number`) | JS containers in place of `Hashtbl`, whose functor added 60 KB | JS arrays, `Map`, `Set`, native sort |
| js_of_ocaml | Same OCaml core; boxed cells | Arrays are a small growable vector | `Array.stable_sort`, `Hashtbl.Make`; JS `toLowerCase` and `indexOf` |
| Scala.js | Classes; a cell is `Any`, a plain JS value | None beyond the common ones | `js.Array`, JS `Map` and `Set` through facades, native sort |
| Dart | Classes; a cell is `Object?`, a plain JS value | Own stable merge sort: `List.sort` is not stable | `List`, `Map`, `Set` |
| Kotlin | Classes; a cell is `Any?`, a plain JS value | None beyond the common ones | `ArrayList`, `HashMap`, `HashSet`, `sortWith` |
| Elm · persistent data | Rows are records in one `Array`; models hold indices into it | See below | `Array`, `Dict`, `Set` |
| GopherJS | Pointers to structs; a cell is a pointer to a `{kind, text, number}` struct | Own stable merge sort and own `toLower`, because `sort` and `strings.ToLower` make every caller resumable | Slices, `map` with string keys, `slices.Sort` |

## Elm

Upstream, rows are mutable objects shared by all models. Elm has neither mutation nor identity, so:

- Every function that may fill a cache or move a row takes the store and returns the next one.
  Caches are lazy and shared as upstream, and a sorted copy of a group uses its owner's caches.
- A state slice or model carries a version, new whenever upstream has a new object. Memos compare
  versions.
- Rows made by a model are dropped from the store when that model is made again.
- Sorting is an own merge sort, because `List.sortWith` cannot pass the store between comparisons.
- `alphanumeric` walks both texts with `String.uncons`; Elm strings have no access by index.

The cost: the first read of a cell copies the row's cache, the row record and a path in the store,
and every later read still allocates a pair. A new parent, depth or filter mark also copies the row
and a path. `Dict` is a balanced tree with string comparisons where the others hash.

## Common to all ports

- **When models are recomputed.** Counters in the readable output of each port and in the original
  were compared at every step of all 13 cases: runs of each of the six models, filter calls,
  accessor calls, aggregations and merges are equal in all nine ports.
- **Slots instead of objects.** `_valuesCache[column.id]` is an array slot by column index, as are
  the filter marks. Data rows are arrays too. The column ids in the state are resolved through a map.
- **Group values.** Upstream replaces `getValue` on each group row with a closure. The ports keep a
  shared group record and branch on it.
- **`alphanumeric`.** In this version it scans character codes, without a regular expression, and
  caches nothing. The ports do the same.
- **Merging.** `sum`, `count`, `max` and `first` merge the results of sub-groups; `mean`, `median`
  and `uniqueCount` read the rows again. `median` is the bounded quickselect.
- **Dropped generality.** Nothing in the program reaches these: `getSubRows` in the options, filter
  meta from filter functions, the feature registry and its atoms, `first`/`last` for
  `sortUndefined`, several aggregations per column, and dates.
- **Text.** Rust and GopherJS strings are UTF-8, and Elm iterates code points. The data is ASCII;
  other text could sort or hash differently there.
- **GopherJS.** `globalFilter` is an interface holding a string. As a struct it exposed a compiler
  bug: converting a struct to an interface does not copy it, so the memo saw its own old key change.

## Reading the times

- Cells are plain JS values in ReScript, Scala.js, Dart and Kotlin, as in the original. They are
  boxed in Melange, js_of_ocaml, Elm, Rust and GopherJS.
- ReScript, Melange and Scala.js use the engine's sort, `Map` and `Set`, as the original does.
  js_of_ocaml, Kotlin and Elm bring their own hash tables or trees, and js_of_ocaml, Rust, Dart,
  Elm and GopherJS their own sort. The number of comparisons differs a little between sorts.
- Rust also counts references, and each `&Row` taken out of an `Rc` creates a reference value.
- GopherJS lowercases text byte by byte in Go, where the others call the engine's `toLowerCase` or
  their library's wrapper around it. Its `append` allocates a slice header.
- dart2js compiles the whole program and folds `sortUndefined` and `invertSorting`, which are the
  same for all columns. The source does not rely on it.
