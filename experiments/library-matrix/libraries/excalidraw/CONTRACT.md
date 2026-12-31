# Excalidraw contract

[Port notes](../../ports/excalidraw/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

The scene logic of the Excalidraw editor without a canvas: `@excalidraw/element`, `@excalidraw/math` and
`@excalidraw/common`, all 0.18.0-f0063e113, from their published production builds. `prepare.mjs` links them
into `upstream.mjs`; `program.mjs` runs the program on it, and every port contains the same program next to
its port of the library.

The matrix pins all three packages. Its postinstall step generates `upstream.mjs`
and `upstream-restricted.mjs`. Rebuild them with
`node tools/prepare-references.mjs --library excalidraw` from the matrix directory.

## Input

| Field | Meaning |
| --- | --- |
| `seed` | int32 excluding `0` and `-2147483648` (upstream `@excalidraw/element` treats `0` as falsy and falls back to `Math.random()`); seeds the program's generator (mulberry32) and the package's own for seeds and nonces |
| `shapes` | elements in the scene before the first action |
| `steps` | number of actions |
| `spread` | side of the square that elements are placed in |
| `marquee` | largest side of a box selection |
| `moves` | pointer moves in one drag, resize or rotation |
| `prefix` | start of the element ids |
| `weights` | 13 weights of the actions, in the order of `ACTIONS` in `program.mjs` |
| `detail` | return the elements and the selected ids too |

## Program

1. Create rectangles, diamonds, ellipses, open and closed lines, arrows and pencil strokes, some of them
   rotated or rounded, and put them in a `Scene`. It gives them their fractional indices.
2. Pick an action by weight, as often as `steps` says:
   - **click**: hit test every element at a point near one of them, with a threshold of 10, and select the
     top hit with its group, or add it to the selection;
   - **marquee**: select what is completely in a box, with its groups;
   - **drag** (sometimes on a grid), **resize** by one of eight handles and **rotate**: the elements are
     copied at pointer down, and each move goes from these copies to the scene. One element and several take
     different paths in the package. The modifiers keep the ratio, resize from the center and snap angles;
   - **group**, **ungroup**, **reorder** (one step or to the end, both ways), **create** (mostly right below
     the selection, which makes indices longer), **restyle** (color, stroke width or roundness), **remove**;
   - **undo** and **redo**.
3. After every action except click and marquee, take a snapshot of the scene and store the element delta.

Grouping, removing and restyling are actions of the application and are not in the package. `editor.mjs` follows
the source of the application. The same holds for the history: the package exports `StoreSnapshot`,
`StoreDelta` and `ElementsDelta`, and `history.mjs` has the two stacks of the application's `history.ts`.

## Output

`counts` and `hashes` (for each action, how many elements it hit or changed, and a hash of their ids, geometry
and versions), `hash` (all elements in order, with indices, nonces, style, groups and points), `visible`,
`bounds` of the visible elements, and `history` (entries to undo and to redo). With `detail`, also `elements`
and `selection`. Key order is significant.

Coordinates are doubles and are compared exactly. The hashes take `floor(value * 256)` in 32 bits, and strings
by UTF-16 unit.

## Changes to the published build

Both JavaScript arms have two, because Node cannot answer these host reads:

- `getUpdatedTimestamp` returns 1, as it does under the package's own test flag. The timestamp is not in the
  output.
- A check that only runs with `window.DEBUG_FRACTIONAL_INDICES` is empty. In Node it would throw on `window`
  and leave a timer of one minute behind.

`restricted.mjs` runs the same program on the package without the work on arrow bindings and bound text. The
scenes have none, so the results are equal, but the package copies and walks maps before it finds that out, and
no port has bindings. Removed are the bodies of `updateBoundElements`, `ElementsDelta.resolveConflicts` and
`redrawTextBoundingBoxes`, and two maps in the index functions that only elbow arrows read. `deepCopyElement` is
replaced by a copy of the known fields, as in the mutable ports. Report the full and restricted
controls side by side. For Elm the additional `js-selected` control captures only the selected
elements at gesture start. It still copies each selected element because the JS scene is mutable.

`prepare.mjs` makes each change by replacing a text that must occur exactly once, so another version of the
package fails instead of running unpatched.

## Out of scope

- Drawing, the DOM, React, and the cache of drawn shapes, which only a renderer fills. Rough.js is in scope as
  far as the package uses it for geometry: it generates the curves that bounds and hit tests of lines and
  arrows are computed from, with its random numbers.
- Text and its measuring, images, frames, embedded pages, elbow arrows, bindings, bound text, cropping and
  locked elements.
- Lines with fewer than two points, the hatched fill, and editing inside of a group.
- The deltas of the application state (selection, view), the scheduling of `Store`, and scene callbacks.
- Branches of `ElementsDelta.applyTo` for elements that are missing from the scene. The scene keeps its deleted
  elements, so none is.

## Sizes

`bench-small`, `bench-medium` and `bench-large` have 60, 240 and 700 elements. `big-scene` has 20,000 elements
and 160 actions; `reorder-group` has 3,000 elements and 500 actions, mostly selecting, grouping and moving
through the z-order.
