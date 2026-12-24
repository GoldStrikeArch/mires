# TanStack Table

The library is headless `@tanstack/table-core` 9.3.4. `reference.mjs` generates people, builds one table with eight columns and drives it through state changes; after each one it reads every cell of the visible page, as a renderer does.

## What a port implements

The table core and the row-model pipeline, in the language itself, for the features the program registers. The upstream files are `node_modules/@tanstack/table-core/dist/{core,features}/**`:

- **Rows.** `constructRow` (id, index, original, depth, parentId, subRows, value caches), `createCoreRowModel` with `rows`, `flatRows` and `rowsById`, and `row.getValue` with its per-row cache. Rows are shared mutable objects: grouping rewrites their `depth` and `parentId`, ungrouping restores them, and filtering stores each row's `columnFilters` and `columnFiltersMeta`.
- **Row models.** Filtered (column filters and the global filter, `filterRowModelFromRoot`), grouped (recursive, with the `indexed` shortcut), sorted (`sortUndefined: 1`, stable, ties by `index`, sub-rows sorted and changed parents cloned), expanded, and paginated (including its `flatRows` with the seen-id set). Each is memoised on the identity of its inputs, in the upstream order: core, filtered, grouped, sorted, expanded, paginated.
- **Functions.** Sorting: `text`, `alphanumeric` (`compareChunks`), `basic`. Filters: `includesString`, `startsWith`, `equalsString`, `inNumberRange` with `resolveFilterValue`, `resolveDataValue` and `autoRemove`. Aggregation: `sum`, `mean`, `median` (the bounded quickselect), `max`, `count`, `uniqueCount`, `first`, evaluated lazily on `getValue` of a group row, cached per group, with `merge` over sub-groups where upstream merges.
- **State.** Immutable slices for sorting, column filters, global filter, grouping, expanded and pagination. A setter keeps the previous slice when the new one is structurally equal (`stateSlicesEqual`), so the row models are not recomputed.

The feature registry, the prototype assembly, the atoms of `@tanstack/store` and TypeScript-only parts are the library's way to compose code in JavaScript. A port registers the same features statically and reads state slices directly. No timers or microtasks: `autoResetAll` is `false`.

## Representation

- A cell value is undefined, a string or a number. Model it with the language's variant or dynamic type, not one typed getter per column: columns are data, chosen at run time.
- The value, aggregation and filter caches are objects with one slot per column id, which JavaScript engines lay out as records. A port gives each column an index and uses one slot array per row and cache, created when upstream creates the cache.
- `rowsById`, the group map, the expanded map and the seen set are the language's usual string-keyed map or set, insertion-ordered where upstream iterates it. Row ids are strings.
- `Array.prototype.sort` is a stable merge sort; use the language's stable sort for objects.

## Output

After each step: the action, filtered `flatRows` length, grouped root count, row count before paging, rows on the page, page `flatRows` length and the running hash of the visible cells; with `detail`, also the visible cells themselves (`null` for an undefined value). `mix` truncates `imul(h, 31) + v` to 32 bits, and `v` may be fractional.

## Elm · persistent data

Row models share row indices in a persistent `Array` store. Cache fills and grouping edits pass the updated store onward. Versions track dependency identity. A stable merge sort threads the store through comparisons so lazy caches remain visible. Its comparison count can differ from JavaScript’s sort. Include the cost of copying paths and of the sort when interpreting the result.
