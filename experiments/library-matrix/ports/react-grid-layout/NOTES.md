# react-grid-layout ports

Elm requests the node origin for north and west resize handles, including corners.
The [`js-active` control](../../tools/lib/matched.mjs) uses the Rust port's listener
lifetime on unmount. Run
`node tools/check-restricted.mjs chrome react-grid-layout --matched` to compare
the control with npm. The `bom-id` case exercises the js_of_ocaml string boundary
and DOM reads.

## Comparing implementations

- The published component includes features excluded from the ports. Report it alongside `restricted.mjs`, which uses the same feature set and `jsx` calls as the ports.
- Rust uses its own React bindings and disables automatic component memoization with `no_memo`.
- Melange invokes the curried axis accessors, binary search predicate and index visitors through `Curry._N`.
- Dart uses the matrix's `-O2` setting, which keeps runtime checks on closure arguments.

## Common to the ports

- `GridLayout` gets the authored layout and its bounded form as a pair. Upstream finds the first from the second in a `WeakMap`.
- Upstream tolerates holes in layout arrays. Typed arrays have none, so those tests are gone.
- `DraggableCore` and `Resizable` are class components upstream. Except where noted, the ports write them as function components with one mutable record per instance, which sees the latest props as `this` does.
- A handler that returns `false` cancels a drag upstream. No handler of the application returns anything, so the handlers have no result.
- Upstream compares items with a loop over their keys (`shallowEqual`). The typed ports name every field instead. Handles and constraints are compared by reference, except in Elm; limits by reference or, in Rust, ReScript, Melange, js_of_ocaml and Elm, by value.
- **The animation-frame step of the edge scroller is ported but no case runs it.** The cases start and cancel it; its result would depend on frame times. A separate test ran one frame after each mouse event in a small scrolling host: 60 random inputs, about 810 scroll writes per browser, left-to-right and right-to-left. All nine ports wrote the same values and gave the same output as `restricted.mjs` in Chrome and Firefox.

Items are mutable objects shared between layouts in every port except Elm, because compaction writes to the items of its input and the application can see it (see the contract).

## Rust

- `Rc<LayoutItem>` with `Cell` fields. Maps by identity use `Rc::as_ptr` as the key.
- `src/state.rs` lets React compare values in `useState`. `src/react.rs` binds `memo` with a comparator, `Children` and `cloneElement`.
- Resize handles are shared as `Rc<Vec<Handle>>`.
- The layouts that a drag owns are in a map with strong references for the length of the drag, where upstream has a `WeakSet`.
- `Style` keeps its properties in order, as an object literal does.

## ReScript, Melange, js_of_ocaml

- ReScript uses mutable record fields and JavaScript's `Map` and `WeakSet`.
- Melange and js_of_ocaml share a common core, grid components and driver. Each platform has its own `React`, `Elements`, `Page`, `Identity`, `Vec`, `Table`, `Num`, `Text`, `Random` and entry modules with the same signatures. Neither arm is a second, independent port.
- js_of_ocaml passes component props as one OCaml record in `{ value }`. OCaml has no hash table by physical identity that survives moving objects, so `Identity` binds JavaScript's `Map` and `WeakSet`.

## Scala.js, Dart, Kotlin

- Scala.js: props are object literals behind a trait. `asProp` puts a Scala value into one. Maps by identity are JavaScript's `Map`.
- Dart: props are Dart objects in a JavaScript box. `List.sort` is not stable, so both sorts break ties by the place in the list. Maps by identity are `Map.identity()`, ownership is an `Expando`.
- Kotlin: layout items are ordinary classes, so `HashMap` compares them by identity. Props are external interfaces.

## GopherJS

- Go functions cannot be compared, so a handler that upstream keeps with `useCallback` is a `callback`: a record of the function with an `identity`, which `memo` and dependency lists compare.
- Go structs are not JavaScript objects that React can compare, so layouts and records in state carry an `identity`, one JavaScript object each.
- The set of layouts a drag owns is a map with strong references for the length of the drag, not a `WeakSet`.
- The blockers of a static item are pointers, as npm sorts references. GopherJS copies a struct at every read, swap and insertion.
- `GridItem` is a struct with methods instead of one function with nested closures. Rollup, which the harness uses for packaging, dropped the outer label of a resumable function that contains resumable closures, and the bundle failed with `Undefined label 's'`. GopherJS's own output is valid.

## Elm + JavaScript React

A hybrid. Elm owns the layouts, the layout core, the constraints, the arithmetic of drags and resizes, all styles, the refs of the grid, which presses start a drag, how far the edge scroller scrolls, and the driver's random choices and hash. The host has the components with their state and effects, listens to and reads the DOM, scrolls, and counts tile renders and layout changes. It asks Elm through one pair of ports. The host still finds the element under a press and the containers that can scroll, and ignores a key pressed with a modifier.

- **Identity.** Elm cannot compare references. The host knows a layout by its number; each item records the layout and slot where it was first stored, and a copy has no such origin.
- **Shared mutation.** `Compaction.compact` also returns the items that it pushed in its input, and `Layouts.disturb` moves them in every stored layout that shares them.
- **Memory.** Layouts are released explicitly when neither the last render nor a ref holds them.
- The indexes hold slots instead of items. Maps are `Dict`, a balanced tree, because Elm has no hash map. The next power of two is found by doubling, because `logBase 2` is not exact.
- Limits, handles and constraints of an item are compared with `==`: by structure, not by reference.
- The configuration is one complete record that Elm owns, so there is nothing to merge or to memoise. Upstream memoises three merges with the defaults.
- The rules of a move are read from the compactor each time. Upstream has a `useCallback` for them, which changes only when the compactor does.
- A live resize asks Elm twice, because the height of the container may only be read after painting.

## Work that changes the comparison

- Resize looks up the item, copies it and replaces it in a new array. After compaction it searches again, even when the handle does not move the item.
- A blocked resize collects every collision. After a move, compare every field of the copy with the original.
- Static items must be processed in layout order. Sorting those items earlier changes the result of compaction.
- Fixed-height grids preserve the order of properties in the style attribute. A `NaN` in the generated program must not reset the running hash.
- ReScript, Scala.js and Kotlin use the engine's `Map` for identity lookups. Elm uses persistent arrays and structural comparison. Rust uses reference-counted items.
