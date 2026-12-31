# Immutable.js 5.2.1 (Map and List)

The workload is the seeded program in `reference.mjs`. A map phase mixes `set`, `delete`, `get`, `update` and `withMutations`; a list phase mixes `push`, `set`, `get`, `pop`, `unshift`, `shift`, `slice` and `withMutations`. Old versions are kept every `keep` operations and read again at the end, so a port that mutates shared structure fails.

## What a port implements

- From `src/Map.js`: `ArrayMapNode` (up to 8 entries), `BitmapIndexedNode` (up to 16 children), `HashArrayMapNode` (packs below 8), `HashCollisionNode` (with the lazy index that 5.2 builds from 16 entries; upstream draws its hash base per process, a port uses the fallback `0x9e37`), `ValueNode`, with their `get` and `update` methods, `updateMap`, `expandNodes`, `packNodes`, `mergeIntoNode`, and owner ids for `withMutations`.
- From `src/List.js`: `VNode` with 32 children, the tail, `listNodeFor`, `updateList`, `updateVNode`, `setListBounds` with negative origins, `removeBefore`, `removeAfter`, and owner ids.
- From `src/Hash.js`: `hashString` (without the string cache, which only strings longer than 16 characters use), the integer path of `hashNumber`, and `smi`.
- `is` on integers and strings is value equality.

`set` returns the same map when the value is unchanged. Iteration follows the trie, so the final `order` hash fixes the exact layout. The program counts sizes and values as int32.

A port writes these structures itself. It may not use its language's own persistent map or vector (Scala's `HashMap`, OCaml's `Map`, Elm's `Dict` and `Array` as the collection under test), and it may not use a mutable map with copies.

## Domain

Keys are ASCII strings or int32 numbers, one kind per run. Values are int32. `keyStyle: "collide"` gives every key the same 32-bit hash. For `keyStyle: "text"`, key `n` is formatted as `'k' + (n + salt)` without 32-bit integer wrapping (matching JS double addition for int32 `salt` and `n`).

## Elm · persistent data

Elm builds the map trie and list trie described above. `Array` holds slots within a node or the entries of a collision bucket. At 16 entries the first read builds a secondary `Dict` from hash to candidate positions, then checks key equality. Reads return the indexed version for reuse. A change to the bucket discards its index. An older saved version can require its own index build.

Elm has no mutable owner tokens or in-place transient edits. Each `withMutations` session performs all 32 operations as persistent updates, copying paths for changed values. It cannot maintain an editable collision index during the session. The result measures persistent edits and saved versions, with extra copying and potentially repeated scans during a batch. It does not measure transient update performance.
