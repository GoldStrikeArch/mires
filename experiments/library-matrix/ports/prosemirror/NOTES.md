# ProseMirror ports

The ports implement the part of `prosemirror-model` 1.26.0 and `prosemirror-transform` 1.13.1 that
`libraries/prosemirror/program.mjs` reaches, function by function, next to a port of the program itself.
They keep upstream's order of work: the NFA built edge by edge and its subset construction, the depth-first
`fillBefore` with its `seen` list, the breadth-first `computeWrapping`, the scan of children from the start
for every position, `addNode` joining text one node at a time, the two passes of the `Fitter` with its
frontier, `Mapping` going through mirrors, and a new copy of the child list for every changed node.

| Language | Document | Caches |
| --- | --- | --- |
| Rust | `Node(Rc<NodeData>)`, `Fragment` with `Rc<Vec<Node>>`; the body is an `enum` of text and content; steps are an `enum`. | Resolved positions in a field of the node; wrappings in the automaton's state |
| Kotlin/JS | Classes with `List` children; `Step` is a sealed class. | `WeakMap` by document; list in `ContentMatch` |
| Scala.js | Classes with `ArraySeq` children; steps are case classes of a sealed trait. | As Kotlin |
| Dart | Classes with `List` children, records for pairs and triples, sealed steps. | `Expando` by document; list in `ContentMatch` |
| Melange | Records and variants, `node array` children. | `WeakMap` by document; `Dynarray` in the state |
| js_of_ocaml | Melange's source; only `text.ml`, `weak_map.ml`, `host.ml` and the entry differ. | As Melange |
| ReScript | Records and variants, `array` children; attributes are the JS objects themselves, typed `dict<JSON.t>`. | `WeakMap` by document; array in the state |
| GopherJS | `*Node` with slices; functions return `(value, error)`. | Fields of the node and of the state |
| Elm · persistent data, JS host | Immutable records; children are an `Array Node`; steps are a custom type. | None possible |

Rust computes `is_text` and `is_block` once per type, shares the default attributes
of text nodes and maps a position without the deletion flags when only the position
is requested. Child and mark lists use `Rc<Vec<T>>`.

## Data structures

Every port has the same kind of structure in the same place as npm:

- **Maps by name:** the attributes of nodes and marks, the attributes that a type declares, the node and mark
  types of a schema, the automata by expression, the states of the subset construction by their joined numbers
  (`"4,2,1"`), the types that `computeWrapping` has seen, and the step decoders by ID.
- **Arrays:** children, marks, excluded and allowed marks, groups, the edges and the wrapping cache of a state
  (searched from the start), tokens with a position, step map ranges, the maps and mirrors of a `Mapping`, the
  steps and documents of a `Transform`, the ancestors of a resolved position, the frontier of the `Fitter`,
  the targets of `replaceRange`, and the log and both histories of an author with the latest entry last. The
  breadth-first searches take the first element off an array, as `shift` does.

The order of attributes shows in the JSON and in the hash. Go, OCaml and Elm have no map that keeps the order
of insertion, so there a map comes with an array of its names. Rust uses `mires::collections::HashMap`, which
is a JS `Map`.

Lists remain in OCaml and Elm for literals of JSON fields, for what `split` and `join` take, and in Elm for
ranges of numbers to loop over.

## Common to all ports

- The [restricted control](../../libraries/prosemirror/CONTRACT.md#out-of-scope)
  omits the same unused compatibility call, visitor argument and string intern lookup.
- Representations that JavaScript lacks better words for became types. `ResolvedPos.path`, a flat array of
  node, index and offset triples, is an array of records. The `found` object that `findIndex` shares between
  calls is a returned pair. The recovery value of a `MapResult`, two numbers packed in one, is a record. The
  bits of `delInfo` are flags or booleans. Step map ranges are records of three numbers.
- `replaceRange` marks targets with negative depths, and `Fitter` uses -1 for "nothing open". The first is a
  type with two cases, the second an option where the language makes that natural.
- Attribute values are null, booleans, integers and strings. The program has no others.
- Incomplete content expressions and those with astral characters give other error texts than npm, which
  the contract excludes.
- One function finds the range of a step map for `map` and `mapResult` in ReScript and Elm, where upstream has
  one function with a parameter.

## Forced deviations

- **Rust.**
  - Node types refer to automata and back, so types and states live in `Vec`s of the schema and refer to
    each other by typed ids. A node holds an `Rc` of the schema to read its type.
  - Resolved positions are cached in a field of the document's node, as std has no weak map. A cached position
    leaves out the document, which would otherwise own itself.
  - Strings are UTF-8 while positions count UTF-16 units. A text knows both lengths; a cut in text that is not
    ASCII walks to the offset.
  - Errors are `Result`s. There is no exception to catch.
- **OCaml (Melange, js_of_ocaml).** The two share one pure core. Text is a JS string in both, since `string`
  is UTF-8 in js_of_ocaml. An empty array literal is a new object in JS, so nodes without marks share one.
- **ReScript.** Warning 30 is off: it reports that mutually recursive types share a field name, and nodes,
  marks and types all have `attrs`, `spec` or `name`.
- **GopherJS.** There is no weak map, so the cache of resolved positions is a field of the node. Text is a Go
  string with its count of UTF-16 units; a cut in text that is not ASCII walks to the offset.
- **Elm** has neither references nor mutation:
  - Types and automaton states refer to each other by number, and the schema is passed to what needs it.
  - There is no cache for resolved positions and none for wrappings; both are computed at every call.
    Upstream's cache holds the last 12 positions of a document.
  - Equality is `==`, which compares structure but returns at once for the same object, as `eq` does.
  - An `Array` is a tree with 32 children per node. `replaceChild` copies one path of it.
  - An array can be empty for the type checker, so the innermost ancestor of a position and the innermost open
    node of the frontier are fields of their own, beside the array of those around them.
  - `nodesBetween` is a fold. `Transform`, the author, the random generators and the running hash are
    values that are passed on, so commands that draw random content are generators.
  - `StepMap.map` is the position that `mapResult` returns, so it also makes the flags, which upstream skips.
  - The JS host in `elm/js` only sends the input and returns the answer.

## Traps

- **OCaml:** mutual tail calls through a closure are not turned into a loop in JS. The comparison of two
  documents overflowed the stack that way.
- **js_of_ocaml** prints `Error: Unresolved internal primitive: %int_mul` in the build log and exits with 0. The
  message comes from measuring the runtime's share, not from the port.
- **ReScript:** an optional field that is set to `None` is an own property with the value `undefined`.
- **npm:** closing the frontier can leave a level without a match, which nothing reads afterwards. The message
  of `checkContent` is cut after 50 units and can end in half a surrogate pair. `replaceNewlines` replaces the two
  characters of a CR LF one at a time, and `clearIncompatible` both as one. `restored[1]` of the output can be
  false.

## Costs to distinguish

- **Text.** Strings are the engine's own in all ports but Rust and Go. Those convert the result: every
  document and message leaves through one conversion.
- **Many small objects.** An edit allocates a path of nodes, child lists, resolved positions and step maps.
  Reference counts (Rust), curried calls and structural `==` (Elm), and range-checked slices (Go) all sit in
  that path.
- **Lists of 20,000 blocks** (`big-document`) are copied and scanned from the start for each step. Upstream
  does it with `Array.slice` and an indexed loop. This case shows the price of one child access.

js_of_ocaml uses `Hashtbl.Make (String)` (`string_table.ml`) for tables by text, like its other ports here; Melange uses the generic `Hashtbl`.
