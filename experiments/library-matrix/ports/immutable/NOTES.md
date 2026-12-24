# Immutable.js 5.2.1 `Map` and `List`: port notes

Every port has the node classes, thresholds (8 / 16 / 8), swap-pop removal, `packNodes`,
`expandNodes`, `createNodes` and `setListBounds` of the original, and is generic over the key.

| Port | Representation | Deviations and why | Standard library in the hot path |
| --- | --- | --- | --- |
| Rust | `enum Node<K>` and `enum VNode` behind `Rc`, `Key` trait, `String` keys | No owner ids: a node is edited in place when its only handle is the session's. Every operation starts from a second handle on the root, so an ordinary update always copies its path. | `Rc`, `Vec`; `HashMap` for the collision index |
| ReScript | Variants with inline records, functor over the key; list slots are unboxed (`undefined`, int or node) | None beyond the common ones | JS arrays; JS `Map` for the index |
| Melange | Same OCaml core as js_of_ocaml, functor over the key; JS arrays that grow in place | Constant constructors instead of options | JS arrays; `Hashtbl` for the index |
| js_of_ocaml | Same OCaml core; fixed-length arrays, a small growable vector for entries | An array that changes length in a session is copied | `Array`; `Hashtbl` for the index |
| Scala.js | Classes, `given KeyType[K]` | None beyond the common ones | `js.Array`; `mutable.HashMap` for the index |
| Dart | Sealed classes; keys are `Object` with a type switch in `hash`, as in the original | Type parameters would add run-time checks | `List`; `Map` for the index |
| Kotlin | Classes, `KeyType<K>` strategy | An `Array` that changes length in a session is copied | `Array`, `ArrayList`; `HashMap` for the index |
| Elm · persistent data | Custom tries with `Array` slots and collision entries | Persistent edits in sessions. The list is folded. No error above 2^30 values. | `Array` and a secondary `Dict` for the collision index |
| GopherJS | One generic `node[K]` struct with a kind; leaves are `[]int32` (`Int32Array`) | `withMutations` is a begin/end pair. Interface and func-value calls would compile to resumable functions. | Slices; `map` for the index |

## Common to all ports

- **Collision index.** Since 5.2 a collision node of 16 or more entries lazily gets an index by a
  secondary hash. Upstream draws the hash base at random per process;
  the ports use its fallback, `0x9e37`. The base cannot change a result.
- **Dropped generality.** Values are int32, so there is no `undefined` branch in the list. `update`
  is one `get` and one `set` without the key-path array. The cached `__hash` field and the early exit
  of `forEach` are gone. Nothing in the program uses them.
- **Unused leaf slots** hold 0 instead of `undefined` in the typed ports. Nothing reads them.
- **Shared entries.** Upstream, the value node left by a collision node shares its entry with the
  older version, and a later session can change it there. Ports with mutable entries do the same;
  Rust copies a shared entry. The program does not observe the difference.
- **`popCount`** is the original's bit arithmetic everywhere, not a host intrinsic.

## Reading the times

- **Elm** runs the 32 operations of a session as persistent edits. Changed paths are copied
  without mutable owner ids. The first read of a large collision bucket returns an indexed map.
  Subsequent reads and updates use the index until that bucket changes. Building it copies the path
  to the bucket, and a saved version may build it independently. The secondary `Dict` stores
  candidate positions only. Persistent writes never build a disposable index, so there is no
  transient insert path that can update the index in place.
- Rust also counts references: a copied node increments every child, and dropped versions are freed
  eagerly instead of by the garbage collector.
- GopherJS fills every new slice with zero values before the copy.
- Rust, Dart, GopherJS and Elm check array indices. The OCaml ports use unchecked reads where the
  original has no check either; ReScript and Scala.js read JS arrays directly.
- js_of_ocaml and Kotlin copy an array where JS grows it in place, in sessions only.
- The timed cases use text keys only; int and colliding keys are checked but not timed.
