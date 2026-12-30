# Excalidraw ports

The ports implement what `libraries/excalidraw/program.mjs` reaches in `@excalidraw/element`, `@excalidraw/math`
and `@excalidraw/common` 0.18.0-f0063e113, function by function, next to a port of the program itself. They keep
upstream's order of work: the outline of every shape rebuilt for each version, bounds by rotating the end
points of curves, Newton steps for the distance to a curve, a fresh copy of all visible elements at pointer
down in the mutable ports, four collections rebuilt at every `replaceAll`, and all indices checked each time.

Elm retains just the selected originals, sharing immutable element data. The
[`js-selected` control](../../tools/lib/matched.mjs) copies only those elements when a drag
or transform starts. This isolates the number of elements captured. It still pays for
copies of mutable point and group arrays.

| Language | Elements | Cached bounds and outlines |
| --- | --- | --- |
| Rust | `Rc<Element>`; geometry, index and version are `Cell`s and `RefCell`s | fields of the element |
| ReScript | records with mutable fields | `WeakMap` |
| Melange | records with mutable fields | `WeakMap` |
| js_of_ocaml | Melange's source; only `host.ml`, `platform.ml`, `weak_map.ml` and the entry differ | `WeakMap` |
| Scala.js | case class with `var` geometry, `ArraySeq` | `WeakMap` |
| Dart | class with mutable geometry | `Expando` |
| Kotlin/JS | data class with `var` geometry | `WeakMap` |
| GopherJS | `*Element` | field of the element |
| Elm · persistent data, JS host | immutable records | bounds are fields of the record; outlines are not cached |

## Data structures

Every port has the same kind of structure in the same place as npm:

- **Maps that keep the order of insertion:** elements by id (all, and the visible ones), the originals of a
  gesture, the elements that a z-order move takes along, snapshots, the added, removed and updated deltas, the
  new indices, and the selected groups. They are the native `Map`, `LinkedHashMap` or the language's ordered
  map. OCaml, Go and Elm have none, so there it is a small module: positions by key, next to an array.
- **Sets or maps without an order that shows:** the selected ids.
- **Arrays:** elements in their z-order, points, group ids, the positions in a gap between indices, runs of
  neighbors, and the history stacks.
- **Kept although slow:** `moveToEnd` searches an array of positions once for each element, `positionOf` and
  the hit test scan all elements, and the map of visible elements is built although only bindings read it.

## Common to all ports

- An update is a record of optional fields. npm passes an object and loops over its keys. This applies to
  `mutateElement`, `newElementWith` and both sides of a delta. Copies of elements name their fields, while npm's
  `deepCopyElement` walks any object. The common restricted control uses a typed copy.
- Values are compared by value. npm compares identity, then the entries of flat objects and arrays.
- The random numbers for seeds and nonces are drawn in npm's order, also where the result is thrown away:
  `applyTo` makes a temporary scene, which draws one for its own nonce.
- Kinds, handles, directions, roundness and stroke styles are types with fixed cases.
- What only bindings, text or frames need is left out, as in `restricted.mjs`.

## Rust map iteration

The z-order and history paths take a snapshot of the handles in a JavaScript-style
insertion-ordered map. [`map_values`](rust/src/element/mod.rs) reserves space for
the map length and clones each `Rc` once in iteration order. This preserves shared
identity and includes deleted elements when the input map does.

With [mires `0ea36594`](../../mires-bugs/port-regressions/README.md#collecting-cloned-values-from-an-insertion-ordered-map) in `release-speed`, `values().cloned().collect()` on this
string-keyed map can generate incompatible iterator representations. After the
first value the generated loop tries to read `next` from `undefined`. The explicit
loop keeps the same work in both scene reordering and history replay. A minimal
probe uses seed 3, two shapes, one reorder, `spread` and `marquee` both 400,
three moves and prefix `e`. Set weight 7 (zero-based) to 1 and all others to 0.
The [corpus](../../libraries/excalidraw/corpus.json) exercises both paths in
`reorder`, `reorder-groups` and `undo-redo`.

## Forced deviations

- **Rust.** std has no weak map, so the caches are fields of the element, and a copy starts with empty ones, as
  a new object does in npm. IDs use `String`. Maps are `mires::collections`, which keep the order of insertion.
- **GopherJS.** There is no weak map either; same solution. An update has pointers, and `nil` means "left out".
  Wrong order keys are errors, not exceptions. `0.010000000000000002` is written out, because Go adds constants
  exactly.
- **OCaml.** Strings are UTF-8 in js_of_ocaml and UTF-16 in Melange; the hash reads UTF-16 units through
  `platform.ml`, the one place besides the host and the weak map where the two differ.
- **Kotlin.** `equals` of a data class tells 0 from -0, which `===` in npm does not, so points and numbers
  are compared as numbers. `roundToInt` rounds half up, as `Math.round`.
- **Dart.** `round()` rounds half away from zero, so rounding goes through `Math.round`.
- **Elm** has neither references nor mutation:
  - A change makes a new record and puts it into both maps of the scene, with a copied path each. The others
    change one shared object.
  - Copying elements at pointer down or for a snapshot is free, since nothing can change them. npm spends much
    of its time there.
  - There is no weak map. Bounds are kept in the record: before a click for all elements, before a box
    selection too, and at pointer down for the selected ones. Outlines are computed at each use.
  - The scene holds the state of the package's random numbers and is passed through everything that draws one.
  - `Math.hypot` is missing, so `Number.elm` has the algorithm of V8. It gave the same result as V8 for 5
    million random pairs. **Another engine may round differently, so Elm's parity holds in V8 only.** The other
    ports call the platform's function.
  - Selected groups are a `Dict`, in the order of keys. Their order never shows.
  - `a && f x` is not a tail call. Written that way, the check of all indices overflowed
    the stack at 10,000 elements; the corpus is too small to show that.
