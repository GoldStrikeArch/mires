# Preact renderer

[Port notes](../../ports/preact/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

Each language ports Preact 11.3.0 itself and renders real DOM with it. No React, and no Preact in any port. The npm arm is the published `preact` and `preact/hooks`, bundled together so that both share one `options` object.

## Program

`run(input)` mounts one app into a fresh `<div>`, plays `repeat` rounds of `script` and unmounts it. `app.mjs` is the driver, `components.mjs` the components, `store.mjs` the table's reducer. Every port contains the same three.

- **Table:** the js-framework-benchmark row, keyed by id. `Row` is a class with `shouldComponentUpdate`, the table state a `useReducer`. Commands: `create`, `append`, `update`, `edit`, `shuffle`, `swap`, `insert`, `drop`, `reverse`, `clear`, plus `select` and `remove` on a random row.
- **Tree:** recursive function components with `useContext`, `useState`, `useReducer`, `useRef`, `useMemo`, `useCallback`, `useLayoutEffect`, `useEffect` and an object style.
- **Form:** a class with state updaters, `setState` and `forceUpdate` callbacks, `componentDidMount`, `componentDidUpdate`, `componentWillUnmount`, controlled inputs, a style that alternates between a string and an object, a handler that comes and goes, and an SVG element.
- **Groups:** keyed fragments of zero to three nodes, a component without DOM, a callback ref with and one without a cleanup.
- **Stats:** an array with keys, text, holes and an unkeyed nested list whose element types change.
- **Boundaries:** three class boundaries (`getDerivedStateFromError`, `componentDidCatch`) around components that throw during render, in a layout effect and in a passive effect.

Commands are clicks on real buttons, rows and links; `type` sets the field's value and dispatches a bubbling `input` event; the checkbox fires `change`. `render` renders the root again with new props, `remount` renders `null` first.

**Synchronous rendering.** As `act` in `preact/test-utils` does it: `options.debounceRendering` and `options.requestAnimationFrame` hand the flushes to the driver, which runs them after the event has been dispatched, until none is left. Updates of one event are batched and sorted by depth as in production. No timer runs.

**Randomness.** Row data, permutations and samples come from mulberry32 seeded with `seed + salt`, the choice of clicked nodes from one seeded with `seed`. `bench-variant.mjs` changes `salt` only.

## Output

After the mount and after every step: `[rows, kept, selected rows, journal length, text of the first, middle and last row]`. `kept` proves keyed reuse: up to eight rows are sampled before the step, and those whose DOM node is still connected and still shows the same id are counted. Then a hash of the final `innerHTML`, and `[nodes left after unmounting, journal length, journal hash]`. The journal records every effect, cleanup, lifecycle call, ref and caught error in order.

With `detail`, every step also reports the full `innerHTML` and the DOM mutations a `MutationObserver` saw, in order, and the output ends with the whole journal. A port that inserts, moves, removes or rewrites one node more, less or in another order than Preact fails.

## Scope

Ported function by function: `create-element.js` (`createElement`, `createVNode`, `Fragment`), `component.js`, `diff/children.js` (skew, matching, longest increasing subsequence, `insert` with `moveBefore`), `diff/index.js`, `diff/props.js`, `diff/catch-error.js`, `create-context.js`, `render.js`, `options.js`, and in `hooks`: the option hooks, `useState`, `useReducer`, `useEffect`, `useLayoutEffect`, `useMemo`, `useCallback`, `useRef`, `useContext`, `flushUnmountCleanups`, `flushAfterPaintEffects`, `afterPaint`.

Not ported, because the app never reaches it: hydration and Suspense, reuse of existing DOM, portals, `contextType` and `Consumer`, `getDerivedStateFromProps`, `getSnapshotBeforeUpdate` and the legacy lifecycles, `cloneElement`, `toChildArray`, `dangerouslySetInnerHTML`, `is`, `defaultValue`/`defaultChecked`, `<template>`, `<textarea>`, `<progress>`, MathML, the other hooks, the timer-based schedulers. Preact still tests flags and properties for these on every vnode. `restricted.mjs` runs the same app on the npm source with only those branches removed (`restricted/`), as a second JavaScript control. The checks of `insert` that read the DOM (`parentNode`, comment nodes) stay in both.

Attributes are an ordered dictionary or association list from name to value, as Preact's props object is. Each port copies or partitions the caller's attributes once in `createElement`, as Preact does. Component props are the language's own records and are not copied. Deviations: `ports/preact/NOTES.md`.
