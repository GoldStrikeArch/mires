# tanstack-virtual ports

All nine ports have the `Virtualizer`, the `useVirtualizer` hook, the `List` component and the seeded user of `libraries/tanstack-virtual/reference.mjs`, and render through the same bundled React. Eight are written in their language throughout. In the Elm port the hook, the component and everything that touches the DOM are JavaScript.

| Language | Measurements and items | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `Vec<f64>`, `Vec<usize>` keys, `Vec<Option<Rc<VirtualItem>>>` | The instance is an `Rc` of `Cell` and `RefCell` fields. No borrow lasts while `onChange`, the predicate or `getScrollElement` runs. Each build moves the buffers out of the previous one. Components and hooks from `mires-react`. | `HashMap`, `Vec`, `format!`; bounds checks |
| ReScript | `Float64Array`; one array of keys or items (`@unboxed` variant) | Own bindings for the scroll element and the observer | JS `Map`, `Set`, arrays |
| Melange | `Float64Array`; separate arrays for keys and items | A key-or-item variant would box every key | `Js.Map`, `Js.Set`, `Array` |
| js_of_ocaml | `Float64Array` through `Typed_array`; separate arrays for keys and items | As Melange. Listeners go through `Js.wrap_callback`. | `Hashtbl` functor with int keys, `Dynarray`, `List.sort_uniq` |
| Scala.js | `Array[Double]`; one array of `Int \| VirtualItem` | Optional numbers are `js.UndefOr` | `mutable.HashMap`, `ArrayBuffer`, `js.Array` |
| Dart | `Float64List`; one `List<Object>` of keys or items | The instance crosses React as an `ExternalDartReference` | `Map`, `List`, `Set` |
| Kotlin/JS | `DoubleArray`; one `Array<Any?>` of keys or items | None of note | `HashMap`, `ArrayList`, `HashSet` |
| Elm + JavaScript React | Persistent `Array Float`; `Array` of a `Key \| Item` type | See below | `Dict`, `Set`, `Array`, `List`, `Json`, ports |
| GopherJS | `[]float64`, `[]int` keys, `[]*VirtualItem` | Each render supplies a fresh `estimateSize` closure. The default extractors are methods. React holds `js.MakeWrapper` handles to the virtualizer and props. | `map`, checked slices, `slices.Sort` |

## Deviations in all ports

- Dependency lists are records built per call and compared field by field, where the original builds and walks an array.
- An accessor replaces the `Proxy` over the items, and one record per build replaces the record plus its proxy.
- `scrollTop` is read once where the original's `typeof` test reads it twice.
- The iOS gesture code is one `isTouching` flag behind the same three touch listeners. The observer that upstream creates lazily for `measureElement` is absent.
- Scroll compensation and direct DOM updates raise an error. The program reaches neither.

## Counts

Temporary copies of the reference and of all nine ports, outside the ports, logged each render, options merge, rebuild, range, index list, item list, built item, `onChange` call, effect and row, and each DOM read, write, listener and timer. In Chrome the complete event sequences are equal to the reference's in the six small cases, `bench-small` and `bench-medium`; in Firefox in the six small cases. So all nine ports have these counts:

| Case | `List` renders | Rows built | `onChange` sync / not | Full / partial / shift | Ranges computed | Events compared |
| --- | --- | --- | --- | --- | --- | --- |
| mount | 2 | 16 | 0 / 1 | 1 / 0 / 0 | 1 | 70 |
| short | 26 | 551 | 24 / 1 | 1 / 0 / 0 | 26 | 1,119 |
| actions | 64 | 409 | 58 / 14 | 2 / 0 / 3 | 67 | 1,860 |
| growing | 147 | 1,349 | 128 / 47 | 5 / 0 / 13 | 162 | 4,501 |
| tall | 71 | 3,964 | 69 / 1 | 1 / 0 / 0 | 76 | 5,614 |
| salted | 76 | 1,343 | 59 / 37 | 5 / 0 / 11 | 85 | 3,269 |
| bench-small | 238 | 5,160 | 202 / 90 | 9 / 0 / 26 | 256 | 10,922 |
| bench-medium | 825 | 18,181 | 750 / 199 | 21 / 0 / 53 | 899 | 37,630 |

- The rebuild from `pendingMin` is implemented everywhere, but this program never reaches it, so no check has run it.
- For Elm the log starts after its start-up message. Elm merges the options twice more before that, because its model always holds a virtualizer.
- `bench-large` was compared by output only.

## Elm

Elm owns the options, measurements, range, items, size cache and scroll state, and the user's random choices and hash. `js/index.js` holds the hook, the component with its rows and style objects, the scroll element with its listeners, observer and timer, and the loop that carries out the user's steps. So the timings of this port measure Elm's virtualizer plus the port crossings, with a JavaScript React half.

- **Crossings.** Each render makes one round trip that sets the options and returns the total size and the items as JSON, and each commit one more for `_willUpdate`. Every scroll event, resize, look at the items and step also makes one. `bench-medium` makes 3,928 round trips for 825 renders.
- **Memos.** Elm cannot compare identity, so each memo result has a number and the dependencies hold the numbers.
- **Buffers.** A rebuild makes a new `Array` through a list, and a shift copies the rows from the first resized one on, where the others write in place. `Dict` is a balanced tree.

## What favours or hurts a language

- **GopherJS** compiles calls through function values into resumable state machines. This affects the measurement path through `estimateSize`, notifications through `onChange` and the scroll effect through `getScrollElement`. The default key and range extractors use direct method calls.
- Two GopherJS shapes are workarounds. Methods replace nested closures because Rollup drops a label that GopherJS emits twice. The hash avoids `math.Trunc`, which is wrong beyond the int32 range.
- **Rust** uses `no_memo` and `render = "react"`, so rows are rebuilt on each render as in the reference. Its default extractors are function pointers. Reading the instance costs `RefCell` borrows and `Rc` clones that the others do not have. `flushSync` gets a new closure per call, because `dispatch` takes an action.
- **Rust, Melange, js_of_ocaml and GopherJS** fill two arrays in a full rebuild, for keys and items, where the original fills one.
- **js_of_ocaml** wraps every callback given to React or the DOM.
- **Bounds checks** run in Rust, Dart, Kotlin and GopherJS, and in Elm's `Array`.
- Much of a step is React, layout and the DOM, which are the same for all ports.
