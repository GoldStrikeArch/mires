# TanStack Virtual

The library is `@tanstack/react-virtual` 3.15.4 with its core, `@tanstack/virtual-core` 3.22.2. `reference.mjs` renders the "variable row height" list of the documentation with `useVirtualizer` and drives it as a user would: it sets the scroll element's real `scrollTop`, dispatches real `scroll` events, resizes rows with `resizeItem`, scrolls to `getOffsetForIndex`, clicks "Load more", and calls `measure`.

## What a port implements

The `Virtualizer`, the `useVirtualizer` hook, the `List` component and the driver, in the language itself. The scope is what this program reaches with one lane, vertical scrolling, `anchorTo: 'start'`, default keys (the row index), the default range extractor and the default element observers:

- **Options.** `setOptions` runs on every render and builds a fresh options record from the defaults and the caller's options. `getScrollElement`, `estimateSize` and `onChange` are new closures on every render.
- **Memo chain.** `getMeasurementOptions`, `getMeasurements`, `calculateRange`, `getVirtualIndexes`, `getVirtualItems` and `maybeNotify` each compare their dependency list with the previous one by identity, as `memo` does (a list built per call), and return the previous result when it is unchanged. `getVirtualIndexes` updates the dependencies of `maybeNotify`.
- **Measurements.** One flat buffer of doubles (`start, size, ...`) reused across builds, a key per row, the size cache in a hash map from key to size, and lazily built `VirtualItem` objects whose indices are recorded in `built`. JavaScript hides the lazy read behind a `Proxy`; a port uses an accessor function. Keep all three paths: the full rebuild, the rebuild from `pendingMin`, and the shift of the built offsets by the pending resizes.
- **Range.** The binary search and forward walk over the flat buffer, with the offset clamped to `listEnd + trailing - outerSize`.
- **resizeItem.** The checks, `callbackItem` for the custom predicate (the program always answers `false`, so scroll compensation is out of scope), `pendingMin`, the version counter, the pending list, and `notify(false)` per call.
- **Scroll element.** On mount: read `clientWidth`/`clientHeight`, create and attach a `ResizeObserver`, add passive `scroll`, `touchstart` and `touchend` listeners, `scrollTo` the initial offset, read the scroll range. On each scroll event: read `scrollTop`, restart the 150 ms `isScrolling` timer, read the scroll range (`scrollHeight - clientHeight`), update `trailing`, ignore an event at an unchanged offset, adopt the target of an own write within 1.5 px, set direction, offset and `isScrolling`, then `maybeNotify`. On unmount: remove everything and clear the timer.
- **Hook.** A `useReducer` counter for re-rendering, the refs, the `Virtualizer` held in `useState`, three layout effects (mount/cleanup, `_willUpdate`, direct styles, the last two on every render), and `flushSync` around the re-render when `notify` is synchronous.
- **React.** Every port bundles the same production React 19.3.1. Rows are not memoised in the reference, so no port memoises them.

Out of scope, because this program never reaches it: lanes, horizontal and right-to-left lists, window scrolling, `measureElement`, scroll commands (`scrollToIndex` and its reconcile loop), end anchoring, held corrections, iOS and WebKit workarounds, and direct DOM updates. The reference still evaluates the few conditions that guard them.

## Numbers

Offsets are doubles. Firefox rounds very tall elements, so `scrollTop` there may be fractional or differ by a pixel; pass it through unchanged. Hashes use 32-bit wrap-around arithmetic: `mix(h, v) = (imul(h, 31) + v) | 0`, where a fractional `v` is added before the truncation.

## Output

Per step with `detail`, otherwise every 50 steps: the action number, row count, first and last rendered index, total size, the virtualizer's offset, the element's `scrollTop` and the running hash of every rendered item; with `detail`, also the container's `innerHTML`. The last entry is the number of rendered items and the hash.

## Elm + JavaScript React

Elm owns the virtualizer, measurements, cache, scroll state, random choices and hash. Versions track dependency identity. Rebuilding and shifting measurements allocate persistent arrays, and sizes use a `Dict`. JavaScript runs the hook, list and row rendering, observers, timer, DOM operations and step loop. Report the combined cost, including the port exchanges at renders, commits and user actions.
