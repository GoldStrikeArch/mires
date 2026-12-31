# rbush 4.0.1

The workload is the seeded program in `reference.mjs`: bulk loads, then rounds of single inserts, removes of random live items, searches and collision tests, then `all()`. Every port runs the same program in its own language, including mulberry32 and the item generator, in the same draw order. `input` holds only the parameters, so the boundary is a few numbers in and a result array out.

## What a port implements

`rbush/index.js` and `quickselect` 3.0.0, function by function: `load`, `insert`, `remove`, `search`, `collides`, `all`, `_build` (overlap-minimising top-down bulk load), `_chooseSubtree`, `_split`, `_splitRoot`, `_adjustParentBBoxes`, `_condense`, `_chooseSplitIndex`, `_chooseSplitAxis`, `_allDistMargin`, `multiSelect` and `quickselect` with its sampling step above 600 elements.

- An item is one allocated record with four doubles and an integer id. `remove` finds it by identity, as `indexOf` does without an `equals` function.
- Nodes hold a growable child array, `height`, `leaf` and four doubles. Children are nodes or items.
- `_chooseSplitAxis` sorts the children with a stable sort by minX or minY, as `Array.prototype.sort` does.
- `search`, `all` and `collides` use an explicit stack in rbush's order, so the order of results is part of the output.

A port may pick its language's natural representation for "a node or an item" (a sum type, a base class, two arrays). It may not add indices, cached searches, parent pointers, a different split rule, or packed storage that rbush does not have.

## Output

One row per round when `detail` is set (`hits`, `hash`, `collisions`), then the totals row, then, with `detail`, every node in pre-order (height, leaf, child count, box). An empty tree's box is `Infinity, Infinity, -Infinity, -Infinity`. `hash` mixes the ids in result order as int32: `hash = hash * 31 + id`.

## Domain

Coordinates are finite doubles. Sizes and counts are non-negative int32. `maxEntries` is at least 4. `seed` is any 32-bit signed integer (`-2147483648..=2147483647`), converted to Mulberry32's 32-bit unsigned state with two's-complement wrapping.

## Elm · persistent data

Elm keeps each node’s ordered children in a list and rebuilds the path on insert and remove. A bulk-load swap updates two paths of a persistent `Array`. Removal compares the unique item ids at the leaf, with the same search and no id index. The sampling formula uses `e ^ x`, which can round differently from `Math.exp` near a floor boundary.
