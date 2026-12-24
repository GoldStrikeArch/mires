# rbush ports

All nine ports implement `rbush` 4.0.1 and `quickselect` 3.0.0 function by function, with the seeded
driver of `libraries/rbush/reference.mjs` in the port's language. `_build`, `multiSelect` (explicit
stack), `quickselect` (with its sampling step), `_chooseSubtree`, the split functions, `remove`'s
`path` / `indexes` / `goingUp` walk and `_condense` keep the original's order of work, so the tree and
the result order are the same node for node.

| Language | Item, node, "node or item" | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `Rc<Item>` shared by the driver and the leaves, found with `Rc::ptr_eq`. Nodes in a `Vec<Node>` arena with a free list; `enum Children { Items(Vec<Rc<Item>>), Nodes(Vec<NodeId>) }`. The box is a nested struct. | Paths are lists of node ids. `split` takes the children out of the node while it sorts them. `search` and `all` return `&Item`. | `slice::sort_by`, `Vec`, `f64::ln/exp/sqrt/powf`; bounds-checked indexing |
| ReScript | Records with the box fields first; `:>` passes either as a box at no cost. `Items(array<item>) \| Nodes(array<node>)`. | One extra variant object per node. `insert` for an item and for a node are two functions over a shared rest. | JS `Array` (`push`, `pop`, `splice`, `slice`, `indexOf`, native `sort`), `Math.*`; unchecked reads |
| Melange | `'a rect`: the box fields and a payload, which is an item's id or a node's `Leaf \| Branch`. | As ReScript; the height lives in `Branch`, a leaf's is 1. | JS `Array` through typed externals, native `sort`, `Js.Math`; uncurried (`[@u]`) comparators; unchecked reads |
| js_of_ocaml | The Melange port's types and code. | As Melange. `Vec` is a hand-written array and length. | `Array.stable_sort` on a copy, `Array.blit/sub`; unchecked reads |
| Scala.js | `class Box`, `Item extends Box`, `Node extends Box`; children are `js.Array[Box]`, cast where the leaf flag decides (unchecked in production mode). | None. | `js.Array` with native `sort` and `splice`; `math.*`; a hand-written `indexOf`, as the binding's goes through `==` |
| Dart | Classes as in Scala.js; `List<Box>`. The casts are checked at `-O2`. | None. | `List`; a hand-written insertion sort (`List.sort` is not stable), `indexOf` by `identical`, and `<`/`>` in place of the generic `min` and `max`; `Math.imul` through interop |
| Kotlin/JS | Classes as in Scala.js; `ArrayList<Box>`, checked casts. | The bulk load permutes an `Array<Box>`. | `ArrayList` (range-checked), `sortWith` (native sort behind a comparator object), `subList`, `minOf`/`maxOf` (`Math.min`/`max`) |
| Elm · persistent data | Records; `Items (List Item) \| Nodes (List Node)`. | See below. | `List.sortBy` (native sort), `Array` for the bulk load and the live items |
| GopherJS | `*Item` and `*Node` with flat box fields; a node has an `items` and a `nodes` slice, one of them nil. | The comparator is an axis parameter. `calcBBox` builds a temporary `Box`. An insertion copies the item's box once. Item and node versions of the sort and of some box functions are written out. | Slices with bounds checks, `append`, `copy`, `math.*`; hand-written insertion sorts |

## Forced deviations

- **Elm** has no mutation. The bulk load permutes a persistent `Array`, so each swap copies two
  root-to-leaf paths of 32-way nodes (O(log n) instead of O(1)), which works against Elm. Inserts and
  removes rebuild the nodes on their path. Children are lists in the original's order, and a path is a
  list of frames with the siblings on either side, which stands for `path` and `indexes`. Elm has no
  reference equality, so `remove` compares the unique ids. `elm/core` has no `exp`; the sampling step
  uses `e ^ x`, which differs from `Math.exp` in the last few bits. Its value only reaches the result
  through two `floor`s: over every n from 601 to 200,000 and 12 million random (m, k) pairs, no floor
  differed. Float comparisons are written as `a - b < 0`, because `a < b` between two variables calls
  `_Utils_cmp`.
- **GopherJS** compiles every caller of a func value into a resumable state machine, so quickselect
  and the sorts take an axis and call one static comparison. The others call a comparator passed as an
  argument, as the original does; Rust's is a generic parameter, which is compiled in.
- **Rust** cannot hold two mutable paths into an owned tree, hence the arena. Removed nodes go to the
  free list, where the original leaves them to the garbage collector.

## What favours or hurts a language

- Bounds or range checks run in Rust, Dart, Kotlin and GopherJS, and in Elm's `Array.get`. The others
  read JS arrays unchecked, as the original does.
- Mires represents an `Rc<T>` as a base-and-offset pair, so reading an item's coordinate takes several
  more loads than in the ports whose reference is the object itself, and cloning an `Rc` updates a
  count. The bulk load clones every item twice (`data.slice()` and the leaf's `slice`).
- Rust's generic comparator is compiled into two copies of `quickselect`; in the other ports the
  comparator stays a call, unless the engine inlines it.
- Native `Array.prototype.sort` serves ReScript, Melange, Scala.js, Kotlin and Elm; Rust and
  js_of_ocaml sort in compiled code; Dart and GopherJS use insertion sort, which suits lists of at most
  `maxEntries + 1` children.
