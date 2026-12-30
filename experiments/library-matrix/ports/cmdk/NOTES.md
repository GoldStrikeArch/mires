# cmdk ports

Elm reads item IDs before sorting. The [`js-ids` control](../../tools/lib/matched.mjs)
does the same work in the restricted component and retains the stable sort order.
Run `node tools/check-restricted.mjs chrome cmdk --matched` to compare the
control with npm. Rust reads the IDs in its comparator, so its sort may perform a
different number of DOM calls.

## Common to the ports

- Maps, sets and the memo table keyed by the text `from,at` are where cmdk has them (see "Data structures" in the contract). Nothing is cached that cmdk computes again: the valid items are queried on every use, twice for `End`, and the sort reads the `id` of both items in every comparison (once per item in Elm).
- The store and the context are one record in one context, except in Elm.
- The scheduled callbacks are a map from a task to a function. Upstream's keys 1 to 7 are an enumeration where the language has one. A list that may grow while it is walked is an index loop or a queue, because most collections forbid changing a map during iteration; a task set again after its turn is lost, as upstream.
- `value` is a string or absent everywhere, never an empty string that stands for absent.
- The score of a removed item is 0 where upstream computes with `NaN`. It only reaches the order of the groups, which upstream never applies (see "Traps" in the contract).
- cmdk throws in two states, found with random inputs and described in the contract. In the first all nine ports go on. In the second ReScript, Melange and js_of_ocaml overflow the stack as cmdk does; the others give the score 0. No case and no timed input gets there.

## Rust

- The search text is replaced as a unit. `Box<str>` stores the current text and
  each subscription reads an owned snapshot. Cloning a `String` in the selector
  exposed a [compiler conversion bug](../../mires-bugs/port-regressions/README.md#returning-a-string-snapshot-through-a-callback)
  on non-ASCII input.

- Texts are `Vec<u16>` in the scorer, because places count UTF-16 units.
- `src/react.rs` and `src/state.rs` bind `useSyncExternalStore` and `useState` directly. The context is a `JsContext<JsValue>`. This port measures its own subscriptions and state bindings alongside the mires-react components.
- The listeners are in a `BTreeMap` by number, not a set: a JavaScript function has no `Hash`. React subscribes each one once, so the behaviour is the same.
- `HashSet` and `HashMap` do not keep the insertion order. It decides only the order of groups with equal scores, which is never applied.
- Attributes such as `cmdk-item` and pointer events come from a spread; `rsx!` does not take them (finding 1).

## ReScript, Melange, js_of_ocaml

- ReScript uses JavaScript's `Map` and `Set` and binds React directly.
- Melange and js_of_ocaml share the same logic: scorer, menu, components, catalogue, application and driver. Each platform has its own `React`, `Page`, `Elements`, `Text`, `Words`, `Table`, `Id_set`, `Listeners`, `Tasks`, `Order` and `Random` with the same signatures. Neither arm is a second, independent port.
- Melange's tables are JavaScript's `Map` and `Set`; js_of_ocaml's are `Hashtbl`. The listeners of js_of_ocaml are in a JavaScript `Set`, because OCaml cannot hash a function.
- js_of_ocaml cannot return an option as a store snapshot: `Some x` is a new block each time and React would never settle. Those snapshots are `undefined` or the value.

## Scala.js, Dart, Kotlin

- Scala.js compiles to ES2015, whose regular expressions know no `\p{…}`, and Java's `\s` is ASCII. The white space of JavaScript is spelled out.
- Dart's `List.sort` is not stable, so ties are broken by the place in the list.
- Dart wraps React's listeners in Dart functions. In dart2js, JavaScript functions can all hash to zero, so using them as set keys can concentrate all listeners in one bucket.
- An effect without a cleanup returns `undefined` in Dart and Kotlin. React takes `null` for a function and calls it.
- `dynamic` in Kotlin and `%identity` in the OCaml ports occur only in the bindings to React and the DOM.

## GopherJS

- A struct that is copied is a new value to React, so components share pointers, and text snapshots are plain strings.
- The listeners are in a JavaScript `Set`: Go functions cannot be compared or hashed.
- JavaScript's `toLowerCase` is called for the text, because Go's gives one letter for `İ` and knows no final sigma.
- **No `regexp`, and callbacks are methods instead of function values.** Calling a function value makes GopherJS compile the caller as a resumable function. Rollup, which the harness uses for packaging, drops the outer label of a resumable function that contains another one, and the bundle fails with `Undefined label 's'`. GopherJS's own output is valid. Importing Go's `regexp` is enough to trigger it.

## Elm + JavaScript React

A hybrid. Elm owns the state, the scheduled work, the item, group and text tables, the scorer, filtering, the order, the next selection, the keys, the catalogue and the driver's choices and hash. The host has the components with their hooks, listens to and queries the DOM, moves nodes, and counts label renders and value changes.

- An action of the menu is data (`Page.Action`): commands that the host performs in order, and questions about the DOM. The rest of the action waits for the answer. The host only walks the DOM.
- React reads snapshots while it renders, so the host keeps a copy: the search, the selected value and id, the count, and **a set of the shown ids instead of the scores**. Elm sends the shown ids after each filtering. This is the only structure that differs from upstream.
- The `id` of an item is read once per sort, not in every comparison, since it crosses the boundary. The scores are looked up in every comparison.
- `Dict` and `Set` are balanced trees ordered by key. The order of the tasks is kept in a list next to their `Dict`.
- Elm has one menu, so the page can have one `CommandRoot` at a time.
- **`String.any` never returns for a string that begins with the second half of a surrogate pair** (elm/core 1.0.5): its index passes 0 and counts down for ever. The scorer looks at single units and met it at the space after 😀. `isGap` and `isSpace` test the unit as a string instead.

## Costs to distinguish

Each item reads a store snapshot twice per change and holds two listeners. ReScript,
Melange and Kotlin can pass their own functions and strings directly to React.
Rust and Go convert the DOM strings to UTF-8. js_of_ocaml uses byte strings for
the tables that need them. Melange dispatches curried closures through `Curry._N`.
