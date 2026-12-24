# d3-force ports

All nine ports implement the forces, the simulation and the random source of `d3-force` 3.0.1, and
`add`, `addAll`, `cover`, `visit` and `visitAfter` of `d3-quadtree` 3.0.1, with the seeded driver of
`libraries/d3-force/reference.mjs` in the port's language. The quadtree is rebuilt from allocated leaf
and internal nodes on every tick and every collide iteration. Coincident points form a `next` chain,
traversals use an explicit stack in the original's push order, and the forces run in insertion order
through a list or map of closures or objects. Every floating-point expression keeps the original's
order.

| Language | Simulation node, tree node | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `Vec<Node>` owned by the simulation and lent to `Force::apply`. `enum Quad { Leaf, Internal }` with `Option<Box<Quad>>` links; the forces' annotations are `Cell<f64>` fields. | A leaf holds its node's index, not a reference. `visit` takes a generic closure, which is compiled in. | `Vec` as stack, `f64::sqrt`; bounds-checked indexing |
| ReScript | Mutable records; `Leaf \| Internal` variants with inline records, children in a 4-element JS array of options. | None. | JS arrays as stacks, `Float64Array`, `Math.sqrt`; unchecked reads |
| Melange | Mutable records; one flat tree record with optional `children`, `data` and `next`. | None. | `Js.Array.push/pop`, uncurried (`[@u]`) callbacks, `sqrt`; unchecked reads |
| js_of_ocaml | A node is an index and an all-float record; `Empty \| Leaf \| Internal` constructors. | The float record is there because a float field of a mixed record is a boxed number. The stack is a linked list of frames. | `Array.unsafe_get/set`, `sqrt` |
| Scala.js | Classes; one `Quad` class with nullable `children`, `data`, `next`. | `visit` is `@inline`. | `js.Array` for children and stacks, `Array[Double]`, `Math.sqrt`; unchecked reads (production mode) |
| Dart | Classes; one `Quad` class with nullable fields. | One closure per force call serves all nodes, through a captured variable. | `List` as stack, `Float64List`, `sqrt`; `-O2` keeps null and range checks |
| Kotlin/JS | Classes; one `Quad` class with nullable fields. | `visit` and `visitAfter` are `inline fun`. The leaf part of collide is a separate function. | `ArrayList` as stack (range-checked), `DoubleArray`, `sqrt` |
| Elm · persistent data | Immutable records in an `Array`; `Empty \| Leaf \| Internal` with four child fields. | See below. | `Array.get/set/map`, `List`, `sqrt` |
| GopherJS | Pointers to structs; `children *[4]*Quad`. | See below. | Slices with bounds checks, `math.Sqrt` |

## Deviations in every port

- Fixed positions (`fx`, `fy`), the phyllotaxis placement of nodes without coordinates, the timer,
  events, `find` and the setters are left out. The driver cannot reach them. The original does test
  `node.fx == null` twice per node and tick, a small amount of work that the ports do not do.
- Strengths, distances and radii are constants, so `initialize` fills the per-node and per-link arrays
  directly, where the original calls a constant function for each element.

## Forced deviations

- **Elm** has no mutation, which works against it in every force:
  - `add` copies the path from the root to the new leaf by a recursion as deep as the tree, where the
    original writes one child slot.
  - `visitAfter` returns a second, annotated tree, where the original writes fields on the nodes.
  - Link and collide write a node with `Array.set`, which copies a root-to-leaf path of 32-way arrays
    and allocates the record. Many-body, x, y, center and the integration build new records for all
    nodes.
  - `visit` threads a state through the callback, which returns `Skip state` or `Descend state`. The
    velocity of the node being visited travels in that state and is written back after the visit.
  - The random source is a threaded seed. The stack is a linked list.
  - Float comparisons in the hot paths are written `a - b < 0`, because `a < b` between two variables
    calls `_Utils_cmp`. `Array.get` and `Array.set` make two such calls themselves.
- **GopherJS** compiles every caller of a func value into a resumable state machine. `visit` and
  `visitAfter` are therefore loops written out in the forces over shared `start`, `descend` and `after`
  helpers, and the coordinate accessors of `quadtree(nodes, x, y)` are one flag. The stack keeps its
  own length, because `append` and reslicing allocate a slice header.
- **Rust** cannot store references to nodes in the tree and also change the nodes, hence the indices.

## What favours or hurts a language

- Mires stores `Vec<Node>` as one typed array per field. No other port has flat node storage; this is
  the compiler's choice, and the source has an ordinary vector of structs.
- A `Box<Quad>` in Mires is a pointer object, a one-element array and the node, so a tree node costs
  three allocations (four with the children array) and each step down the tree takes two extra loads.
  Dropping the tree also walks all of it, although nothing in it has an observable destructor. The
  others leave the tree to the garbage collector. Both work against Rust.
- The visitor is compiled into the traversal in Rust, Scala.js, Kotlin and, by hand, GopherJS. In the
  others it is a call through a closure, as in the original, unless the engine inlines it.
- Bounds or range checks run in Rust, Dart, Kotlin and GopherJS, and in Elm's `Array`. The others read
  arrays unchecked, as the original does.
- The original's nodes are plain objects from the caller that gain `index`, `vx` and `vy` later; the
  ports declare all fields at once, so their objects have one shape from the start.
