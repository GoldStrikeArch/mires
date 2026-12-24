# react-flow ports

## ReScript, Melange, js_of_ocaml, Elm

The first three are written in their language throughout: every `@xyflow/system` function, the stores, the hooks, the components and the driver. In the Elm port the components, subscriptions, DOM access and clicks are JavaScript.

| Language | Nodes, edges, lookups | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| ReScript | Records with optional fields; an internal node is a record spread of the user node plus `measured` and `internals`; JS `Map`/`Set` | One typed identity external, used only inside that spread. Host-element props are own small records, to keep the attribute order. | JS arrays, `Map`, `Set`; `@rescript/react` |
| Melange | Records; an internal node lists all 21 fields; JS `Map`/`Set` through externals | Every optional field is present in each record, as `undefined` when unset. A changed node is a copy of the whole record. | JS arrays, `Map`, `Set`; `[@u]` callbacks, so that React sees the function itself |
| js_of_ocaml | OCaml records (blocks); own insertion-ordered hash table, string set, growable array and listener list | The standard library has no insertion-ordered map, and none of its containers can be changed while it is walked, which the listener sets need. Records and OCaml strings pass through component props as they are; only host elements get JS strings. | Own `Table`, `Vec`, `Listeners`; every component, callback, snapshot and effect goes through `Js.wrap_callback` |
| Elm + JavaScript React | Records in lists; a lookup is a `Dict` plus the elements in order; connections are a `Dict` of `Dict`s | See below. | `Dict`, `Set`, `List`, `Json.Encode`/`Decode`, one pair of ports |

Common to these ports:

- `adoptUserNodes` has no `defaults` option, which the application never passes. The scan for `parentId` is kept, but a nested node raises an error; the parent bookkeeping is not ported.
- `applyTo` makes one copy per change. The original copies a changed element once and then assigns to it, and it also copies an element that it then removes. An element has two changes in one batch only when the driver picks the same node twice for `label`.
- In ReScript, Melange and js_of_ocaml `getSelectionChanges` is one function per element and two walks (lookup and array). `setState` takes the whole next state instead of a partial one, and `changeTypes` is a mutable record.

### Render counts

Subscriptions, inline `subscribe` closures, new snapshot functions per render and memo boundaries are the original's. `NodeWrapper`, `EdgeWrapper`, `BezierEdge`, `Handle`, `NodeRenderer`, `EdgeRenderer` and `GraphView` are memoised with React's default comparison; `DefaultNode`, `Viewport`, `StoreUpdater`, `ReactFlow` and `App` are not.

Temporary instrumented copies of the reference and of each built port, outside the ports, counted four things in each `flushSync`: calls of each component, host elements reconciled, store subscriptions, and snapshot checks. All four ports equal the reference in every flush.

| Case | `one` | `small` | `drag` | `selection` | `growing` | `culling` | `culling-far` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Flushes | 27 | 28 | 33 | 13 | 15 | 23 | 23 |
| Component calls, reference and each port | 142 | 201 | 305 | 130 | 221 | 384 | 203 |

### Elm

Elm owns the stores' nodes, edges, lookups and viewport, every system function, the application's two arrays with their change sets, and the driver's random choices, drag positions and hash. `js/index.js` holds the components, copied from the reference, the zustand-like stores that notify React, the publish/subscribe maps, and the clicks. So this port measures Elm's data and geometry code plus the port crossings; the React half is JavaScript.

- **Identity.** Elm cannot compare references. Each node and edge has a `revision`, the number of the change set that made it, and `adoptUserNodes` and `updateConnectionLookup` compare that. Each internal node and each edge also keeps the JSON value that it was encoded to when it was made. Elm sends the values of changed elements only, and the host keeps them in a map for the snapshots, so an unchanged element stays the same JS object for React.
- **Node dimensions.** Every `NodeWrapper` render asks Elm for `getNodeDimensions` and `nodeHasDimensions` in one request. Adoption computes its own dimensions for placement as upstream does.
- **Persistent maps:** `adoptUserNodes` needs no copy of the previous lookup and `updateConnectionLookup` no clone of a connection map, but every insertion rebuilds a path of the tree.
- **Lists:** picking a random node of the application walks the list; the original indexes an array.

A crossing is one request and its answer, which arrives before `send` returns. Each runs the message decoder and `update`:

| Step (average) | `small`, 4 nodes, 3 ticks | `culling`, 100 nodes, only visible ones, 3 ticks | `bench-medium`, 500 nodes, 8 ticks |
| --- | --- | --- | --- |
| mount | 26 | 83 | 1,728 |
| drag | 39 | 52.5 | 102.5 |
| select | 13 | 13 | 14.75 |
| edge | 15 | | 15 |
| pan | 6 | 21 | 11 |
| zoom | 4 | 59.5 | 4 |
| label | 14 | | 25 |
| add | 29 | 15 | 29 |
| remove | 14 | | 14 |

The table counts calls to `ask` up to and including each `row` message in the base corpus, averaged by action. Chrome and Firefox agree. Each rendered node adds one request for its dimensions. Mounting an edge adds two (`edgeGeometry` and `bezierPath`). A drag tick also asks Elm to move items, update positions, apply changes, set nodes and read node ids. An output row samples one node and one edge when present.

### What favours or hurts a language

- js_of_ocaml pays a wrapper call for each callback that React makes, and converts strings with a scan where a host element needs one. Its hash table hashes every string key in OCaml code, where the other ports use the engine's `Map`.
- Melange and js_of_ocaml build full records for each changed node (21 fields), where the original's spread copies only the fields that are set, about seven.
- Elm's `Dict` compares strings along a tree path for each lookup, and Elm's cost for a visible edge or a selector is mostly the crossing, not the arithmetic.

### Chrome and Firefox

The reference's own output differs between the two browsers, so the harness reports it as not stable across environments. The cause is the browsers' text for a style: `translate(0px, 0px)` in Chrome is `translate(0px)` in Firefox. Each port is compared with the reference in the same browser.

## Rust, Scala.js, Kotlin, Dart, GopherJS

All five are written in their language throughout: every `@xyflow/system` function, the stores, the hooks, the components and the driver.

| Language | Nodes, edges, lookups | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `Rc` records; own insertion-ordered map (a `HashMap` plus a `Vec` with tombstones) in `Rc<RefCell<_>>` | Each record also holds an empty JS object that stands for it in snapshots and dependency lists, because an `Rc` has no JS identity: every clone is a new object. A hook reads the record itself from the store after the subscription. | `HashMap`, `Vec`, `String`; `mires-react`, with `useSyncExternalStore` and `useCallback` bound directly |
| Scala.js | Final classes; `js.Array`; JS `Map` and `Set` through own facades | Element props are `js.Dynamic.literal`. | JS arrays, `Map`, `Set` |
| Kotlin | Classes; `linkedStringMapOf`, `linkedStringSetOf`; Kotlin lists | `useStore` is inlined with its selector. A lambda that captures nothing is one shared function in Kotlin, so React would have seen the same selector in every render. Own linked listener list. | Kotlin's string map, `ArrayList` |
| Dart | Final classes; `Map`, `Set`, `List` | Records pass through React as the Dart objects themselves. Several props factories instead of one, because dart2js writes object literals in the order of the declaration and `innerHTML` shows the attribute order. Own linked listener list. | `LinkedHashMap`, `List`; js_interop literals |
| GopherJS | Struct pointers and a Go map with linked entries in insertion order | `js.MakeWrapper` preserves snapshot identity until a record changes. Slice wrappers give lists identity. Components read tagged fields on plain JS props. | Go maps, checked slices, JS callbacks and `js.Object` writes |

Common to these ports:

- `initialWidth`, `initialHeight`, `origin` and `extent` of a node and `data` of an edge are not ported; the corpus never sets them. Every other optional field is read with its default for each element.
- The scan for `parentId` is kept, but a nested node raises an error; the parent bookkeeping is not ported.
- An internal node is a full copy of all user fields, set or not. The original's spread copies only the fields that are set.
- The store's actions are methods on one object that holds the stores, where the original keeps functions in the options store. `setState` takes the whole next state, and listeners get no arguments.
- `-0` is printed as `0`, as JavaScript does. Rust and Dart add `0.0` for this.

### Render counts

Temporary instrumented copies of the reference and of each built port counted, in each `flushSync`, the calls of each component, store subscriptions, snapshot checks, updates of a store instance and forced renders, elements created, host elements reconciled, and prop comparisons. The cases were `one`, `small`, `drag`, `selection`, `growing`, `culling`, `culling-far` and `salted`, in Chrome.

- **Scala.js, Kotlin, Dart, GopherJS** equal the reference in every count of every flush.
- **Rust** equals the reference in component calls, subscriptions, snapshot checks, instance updates and forced renders of every flush, so the component totals of the table above hold for it as well. It creates fewer elements through the JSX runtime (it writes element literals), React never compares props for it, and React reconciles fewer host elements (18 fewer over all of `small`, 30 fewer over `drag`): Mires keeps static host elements and unchanged lists of children.

### The memo boundary in Rust

`mires-react` has no `memo`. The caller keeps the element of a child, and React skips an element that it has already seen.

- `NodeRenderer` and `EdgeRenderer` get a cache of elements per key from the linker, which compares each prop by value. `GraphView`, `Viewport`'s two children and the two `Handle`s of a node are kept the same way in their callers.
- `BezierEdge` gets no such cache from Mires, although its caller is compiled with one. `EdgeWrapper` uses `use_memo` with all twelve primitive edge props and calls the hook even for missing endpoints. This is the work of `memo`, in the caller.
- `no_memo` is set where the original has no `memo` around the children (`App`, `NodeWrapper`) and on components whose content it would otherwise cache (`Handle`, `BezierEdge`, `Viewport`, `StoreUpdater`). `render = "react"` keeps every component a React component.
- The linker's list cache depends on how the closure is written. With the two class strings borrowed as `&str`, the lists had no cache and every node rendered again when one was added; with owned `String`s they have it. The output was right in both cases, so only the counts showed it. **After a change to this port or to Mires, compare the counts again.**

`mires_react::use_sync_external_store` makes a new subscribe function in each render, so React would subscribe again each time, and it compares snapshots with `PartialEq`. A typed `Context` boxes its value again when its provider renders. The port binds the React hooks directly and uses contexts of JS values.

### What favours or hurts a language

- Rust pays for reference counts on every clone, for a `{ptr, offset}` pair around each `Rc`, for `Option` fields that are objects, for the marker object per record, and for the `FinalizationRegistry` entries of JS functions whose closure owns something to drop. It gains from the cached host elements.
- GopherJS converts strings at the React and DOM boundaries and copies all fields on a node clone. Published nodes and edges each have one snapshot wrapper. Subscriptions keep JS listener functions and invoke them directly.
- dart2js compiles the whole program and removes fields that are never set, with the branches that read them. That is the compiler's own work; the source reads every optional field.
- Scala.js is closest to the original's facilities: the same `Map`, `Set` and arrays.
