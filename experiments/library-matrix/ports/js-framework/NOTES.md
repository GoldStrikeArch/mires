# js-framework ports

All nine ports have the four components of `libraries/js-framework/reference.mjs` (`Main`, `Row`, `Button`, `Jumbotron`) and its generator, word lists, `buildData`, reducer and click driver, and render through the same bundled React. Each rendered row makes two click closures. Eight ports are written in their language throughout; in the Elm port the components and the driver are JavaScript.

| Language | Rows, state, actions | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `Rc<RowData>` in `Rc<Vec<_>>`; `enum Action` | `mires-react` components. No hand-written `memo`: see below. | `use_reducer`, `Vec`, `String`; bounds-checked indexing |
| ReScript | Records in `array`; variant actions | `@rescript/react`. `span` and `button` props are small typed records, because the binding's DOM props emit `aria-hidden` and `type` in another order. | JS arrays, `React.memoCustomCompareProps` |
| Melange | Records in `array`; variant actions | Own React externals; component props are records. | `Array`, uncurried (`[@u]`) reducer, comparator and `dispatch` |
| js_of_ocaml | OCaml records in OCaml arrays; variant actions | Own React bindings through `Js.Unsafe`. Records pass through props as they are; a label becomes a JS string when its row renders. | `Array`; components, comparator, reducer and handlers go through `Js.wrap_callback` |
| Scala.js | `final class Row` in `js.Array`; `enum Action` | Own React facade. Elements use `js.Dynamic.literal`, because `new js.Object { val … }` writes the fields twice. | `js.Array` with native `slice` and `concat` |
| Dart | Classes in `List`; sealed action classes | Rows, state and actions cross as `ExternalDartReference`, which is the object itself under dart2js. `Clear` builds a new state: a `const` one would make React skip a repeated `Clear`. | `List`, js_interop object literals |
| Kotlin/JS | Classes in `Array`; sealed action classes | Own React externals; props are filled field by field. | `Array`; the compiler's lazy-initialisation check at the top of each component and the reducer |
| Elm + JavaScript React | Records in a persistent `Array`; a `Msg` type | See below. | `Array`, `Json.Encode`, ports |
| GopherJS | Slice of `*rowData` and a tagged action struct | `js.MakeWrapper` carries Go props, state and actions. The comparator receives the original pointers and compares row identity. | Checked slices, `js.Object` writes and string conversion |

## The memo boundary

- **ReScript, Melange, js_of_ocaml, Scala.js, Dart, Kotlin, GopherJS** call `React.memo` with the original's comparison: `selected`, and the identity of the language's own row object. No port converts a row into a new JS object for a render.
- **Elm** has no identity to compare. Each row record also holds its encoded JSON value, made once when the row is made. Sending that value again passes the same JS object, so the host's `memo` compares identity as the original does; the host does no diffing.
- **Rust** gets the boundary from Mires. The linker gives `Main` a cache of row elements by key, checked against `selected`, `dispatch` and the item, and React skips an element it has already seen. The item check compares the contents of the `Rc` (counts, id, label), not its address. The outcome is the same here because a replaced row always has a new label. `Jumbotron`'s element is cached in the same way.

How it was checked: temporary copies of each built bundle and of the reference, outside the ports, counted component calls and the host elements React processed after each of 18 clicks on 100 rows, and at mount. Updating renders 10 rows, selecting 1 and then 2, swapping, removing and clearing none; `Jumbotron` renders only at mount. Eight ports match the reference in every count. Rust matches in every component call and processes one element fewer per action: the static `preloadicon` span, which Mires caches. The ports contain no counters.

## Elm

Elm owns the state, both generators, the reducer and the row values. `js/index.js` holds the components, copied from the reference, and the driver. So the React half of this port is JavaScript, and its timings measure Elm's store plus the port crossing. Every action sends an array of all rows to the host, and `select` and `remove` steps make one more round trip to draw the row to click.

`Array.set` copies a path of the tree instead of the whole array, `REMOVE` is one `Array.filter`, and `UPDATE` is an `Array.indexedMap`.

## What favours or hurts a language

- For an unchanged row, Rust checks a cache entry and reuses the element. The others build a new element and props, and React then runs the comparison. This favours Rust in select, swap, remove and update; in create it pays for a map entry, a slot array and a key string per row.
- `render = "react"` keeps Rust's components as React components; by default Mires compiles a component without hooks into its caller. `no_memo` on `Row`, `Button` and `Jumbotron` turns off caching inside them, which would otherwise skip cells that the original rebuilds.
- js_of_ocaml's callback wrappers and GopherJS's string conversions add work to every rendered row, and both are the languages' normal boundary cost.
- Rounding: ReScript, Melange, Scala.js and Elm call `Math.round`; GopherJS uses `math.Floor(x + 0.5)`, because `math.Round` is slow there; Rust, Dart, js_of_ocaml and Kotlin use their own rounding function. All agree with `Math.round` on the generator's non-negative values.
