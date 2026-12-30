# Preact ports: deviations

Every port follows `libraries/preact/restricted/`, function by function: the same diff, the same order of DOM calls, the same queue. Where a language cannot say the same thing, the difference is listed here.

## All ports

- The container's `_children` field is a value of the port (a root object, or in Elm a node number).
- What Preact keeps in several fields of an element (`l`, `_listeners`, `_attached`, `_refCleanup`) is one typed record in one field. ReScript keeps Preact's fields. In Elm it is in the model.
- Attributes are an ordered list or map instead of an object. The order of the DOM calls stays that of the props.
- A component's type carries its props type, so a fragment is a component of its own instead of a function that returns `props.children`.
- Where the options are set only once, the comparison with the previous `debounceRendering` and `requestAnimationFrame` is gone (ReScript keeps it).
- Hook state is unchecked in Preact. ReScript and OCaml use typed slots, Rust `Any`, Dart, Kotlin, Scala and Go a checked or unchecked cast in one place, Elm a union.

## Keys

Preact finds a moved row with a linear search that compares keys. ReScript compares raw JavaScript values. The other ports use a key type or checked array access. This work can dominate `rows-10k-shuffle`. Use `tree-7k` and `bench-large` to exercise more of the renderer.

## Rust

- An error is a `Result`, through renders, effects, cleanups and lifecycle methods. mires can catch panics only with `panic=unwind`, and idiomatic Rust does not throw.
- `_children` is empty where Preact has null. After an error an empty new list falls back to the old children, as null does in Preact.
- The DOM state sits in a `HostBox` on the element.
- `component.rs` sorts the render queue in a contiguous `Vec`.
- `Shared<T>` compares by pointer: Preact's "did it change" is object identity.
- Suffixes such as `Capture` and `xlink:` are matched by hand instead of with a regular expression. So they are in OCaml, Go and Elm.

## Melange and jsoo

- They share the renderer, the hooks and the app: fifteen files are byte-identical. `host.ml`, `page.ml` and the entry are written for each, with `[@mel.*]` externals or `Js_of_ocaml` types.
- Subscribers and context are maps from the standard library, ordered by id, and children are empty instead of null, as in Rust.
- `Printf`, `Str` and `Fun.protect` are avoided; they pull in the formatting runtime.

## Kotlin, Scala.js, Dart

- Assigning a property that may throw goes through `Reflect.set` or a `try` around a typed setter.
- Dart: props are records, which have no identity, so "same props" compares the element that carries them. `List.sort` is not stable, so equal depths compare their position.
- Kotlin: the scheduler is installed explicitly. An `object` initialises on first use, which was after the first mount.

## GopherJS

- An error is a returned `error`.
- Funcs, slices and maps cannot be compared in Go, so handlers, styles, orders and tables are pointers.

## Elm (hybrid)

Elm runs the renderer, the hooks, the app, the store and the random numbers, on immutable data. `js/dom.js` applies DOM operations and forwards events; `js/index.js` clicks and reads the DOM as the driver does.

- Each request returns a list of DOM operations, applied after Elm has finished. The order is Preact's, and nothing in this app reads the DOM in between.
- Elm cannot ask the DOM, so it keeps the parent and sibling links of the nodes it made. This is work that Preact does not do.
- Three decisions need the live DOM and are taken by the host: whether a property exists, and whether `value` and `checked` already have the new value.
- Mutable vnodes and instances are entries of an array, referred to by number. Old vnodes are deleted where Preact drops them.
- Handlers, effects, cleanups and refs are data (`Update`, `Step`), not functions, because Elm functions have no effects and cannot be compared.
- Object identity is a number per vnode. A row is compared by value: a row that is edited to the same label does not render again, which changes no DOM operation.
- `useReducer` takes an `isSame` function in place of `Object.is`.
- The check for comment nodes in `insert` is gone; the port makes none.

js_of_ocaml uses `Hashtbl.Make (String)` (`string_table.ml`) for tables by text, like its other ports here; Melange uses the generic `Hashtbl`.
