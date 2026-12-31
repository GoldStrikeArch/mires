# Yjs

The library is `yjs` 13.6.33 with the parts of `lib0` it uses. `reference.mjs` lets several peers edit one document (a text, a map, a list of nested maps), broadcasts every update as bytes, applies them in batches, loads the final state into a new peer, and catches up a peer that has half of the updates.

## What a port implements

The CRDT in the language itself; the upstream sources are readable in `node_modules/yjs/src` and `node_modules/lib0`:

- **Store.** `Item`, `GC`, `ID`, `StructStore` (per-client struct arrays, `findIndexSS` with its pivot guess, `getItemCleanStart`/`End`, `replaceStruct`), `splitItem`, `Item.integrate` with the full conflict resolution, `Item.delete`, `mergeWith`, `keep`/`countable`/`deleted` flags.
- **Contents.** `ContentString` (with the surrogate check on a split), `ContentAny`, `ContentDeleted`, `ContentType`.
- **Types.** `YText` (insert and delete without attributes), `YMap`, `YArray`, nested maps as list items, and the **search markers** of `AbstractType`, which decide how positions are found.
- **Transactions.** Nested `transact`, before and after state, the delete set with its sort and merge, garbage collection (`gc: true`), merging of adjacent structs, and the `update` event, which encodes the transaction even when the listener ignores it.
- **Encoding.** Update format V1 through lib0's variable-length encoders (`writeAny` for ints, float32, float64, booleans, strings, arrays, objects), `encodeStateVector`, `encodeStateAsUpdate` with and without a target state vector, `applyUpdate` with `readClientsStructRefs`, `integrateStructs` and the delete-set reader.

Out of scope, because this program never reaches it: pending structs from out-of-order updates (assert that none are missing), formatting and embeds, XML types, subdocuments, undo, snapshots, relative positions, observers of types, and update format V2. `Doc` picks a random client id and guid; the program sets the client id, and a port may use a constant guid.

## Representation

- Struct clocks and lengths are integers below 2^31. Lengths count UTF-16 units; the program types ASCII only. `seed` and `salt` are 32-bit signed integers (`-2147483648..=2147483647`), wrapped modulo 2^32 into Mulberry32's 32-bit state.
- Items form a doubly linked list of shared mutable objects, also referenced from the store arrays and the map entries. Use the language's normal shared mutable references.
- `ContentAny` values are undefined, null, booleans, numbers, strings, arrays and string-keyed objects, in a variant type. Object keys keep insertion order.
- Encoders write into a growing byte buffer as lib0 does; updates are byte arrays.
- `store.clients` and `_map` are hash maps in insertion order where upstream iterates them; `writeClientsStructs` sorts clients in descending order.

## Output

The number, total size and hash of the broadcast updates; per peer the text length and hash, map and list sizes, struct count, size and hash of the full update and hash of the state vector (with `detail` also the text, the sorted map entries and the list); and for the late peer the size and hash of the missing update and the hash of its final state. Byte-equal updates prove that every struct was created, split, merged and collected as in Yjs.

## Elm · persistent data

Items and shared types live in two persistent `Array` stores linked by index. Writes copy paths and merged records can remain allocated for the lifetime of the document. `Dict` iterates by key, and the wire format still writes clients in descending order. Listeners return an outbox to the driver. They cannot start a new transaction in this workload.

Updates and state vectors are `elm/bytes` buffers. The encoder starts with a 100-byte chunk budget, doubles it on growth and joins encoded chunks. Strings and floats stay within a single chunk. The package materializes exact-size buffers from queued instructions, so allocation and chunk boundaries differ from mutable lib0 buffers. The V1 tags, variable-length integer groups and byte order are unchanged.
