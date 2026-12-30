# React Grid Layout

[Port notes](../../ports/react-grid-layout/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

The reference is the published `GridLayout` of react-grid-layout 3.1.0, with its own react-draggable 5.0.0 and react-resizable 5.0.0, mounted in a dashboard and driven by real mouse and keyboard events. Nothing in the package is replaced: `reference.mjs` passes the package to `program.mjs`, which holds the application, the user and the output.

`restricted.mjs` is a second JavaScript control. It runs the same program on the published layout core and a copy of the published React layer (`restricted/`) without the features below. The copy creates each `GridItem` and each resize handle with `jsx`, as all ports and current compilers do; the published bundle calls `createElement`, which copies the props once more. It gives the same output as the reference on every case. **The ports implement `restricted.mjs`**, so the ratio to it is the like-for-like one; the ratio to the reference also includes the features left out.

## What a port implements

- **Layout core** (`dist/chunk-UV44HGRF.mjs`, `dist/chunk-UACNJJSA.mjs`): `collides`, `getFirstCollision`, `getAllCollisions`, `normalizeLayoutGeometry`, the two axes and their sort orders, `DragCollisionIndex`, `createHorizontalDragBase`, `resolveHorizontalDrag`, `moveWithoutMutation`, `DragResolver`, `bottom`, `getStatics`, `cloneLayoutItem`, `cloneLayout`, `withLayoutItem`, `advanceRows`, `correctStatic`, `correctBounds`, the position and size maths, `resizeItemInDirection`, the three position strategies, `boundLayoutInput`, `indexable`, `LaneIndex`, the classic compactors with their collision and wrapping steps, and `getCompactor` with overlap and collision prevention. `GridLayout` compacts vertically when it gets no compactor.
- **Constraints:** `gridBounds`, `minMaxSize`, `containerBounds`, `snapToGrid`, `aspectRatio`, applied from the grid and then from the item.
- **React layer:** `GridLayout`, `GridItem` with its memo keys, the synchronisation of a layout with the children (`data-grid` with geometry and size limits), the edge scroller, `DraggableCore`, `Resizable`, keyboard resizing, the placeholder. The same hooks with the same dependencies, the same uses of `React.Children` and `cloneElement`, one component per component.
- **Application and driver:** everything in `program.mjs`.

Left out, and present in the reference only: transfer between grids, dropping from outside, touch gestures (each `DraggableCore` registers one touch listener and passes one touch handler), text-selection styles (the application turns them off through the package's own options), `handle` and `cancel` selectors, `onLayoutChange` breakpoints, the responsive grid and `react-grid-layout/extras`.

## Traps

- **Compaction moves the items of its input.** `resolveCollision` writes to items of the sorted input that are not compacted yet, and a layout shares unchanged items with the one it was made from. The application's own layout can change this way, callbacks can show it, and `onResize` therefore reads the moved item before it compacts. A port needs shared mutable items, or the same effect.
- The compactor checks the static items in the order of the layout, not in sorted order: an item that hits two of them goes below the first.
- Items are found by identity (`indexOf`, `Map` with item keys, `===` between slots), layouts are compared by identity first and then field by field.
- Coordinates are doubles: `Infinity` means "at the bottom", authored geometry can be fractional, infinite or not a number, and pixel values use `Math.round`, which rounds halves up.
- `calcStyle` is wrapped by the application to count its calls: once per item render, per painted pointer move and per repaint after a paint. The count is in the output, so an extra or missing item render is a mismatch.
- Updates from passive effects wait for the scheduler. The driver flushes them by updating a small component in the same root, twice, after each action.

## The application

`Dashboard` holds tiles, layout, column count, width and compactor in state, passes the layout to `GridLayout` and takes the new one from `onLayoutChange`, and memoises its children, as the package's documentation advises. The package's stylesheet is not loaded, because its transitions would make measured positions depend on time; the grid gets `position: relative` through its `style`.

Two generators run side by side: `seed` chooses the actions, `seed + salt` the geometry, titles and colours of tiles. Actions: `drag`, `resize`, `key`, `add` (with an authored item, with `data-grid`, or with neither), `remove`, `rename`, `static`, `load`, `cols`, `width`, `compactor`.

## Output

After each action: its name, tile count, layout length, number of children, height of the grid, renders of the tile content, `calcStyle` calls, `onLayoutChange` calls, gesture callbacks, and a running hash. The hash covers the arguments of every gesture callback, the styles of the dragged tile and of the grid's last child after every pointer move, the whole layout, and the style of every `stride`-th child. With `detail`, also the container's `innerHTML`. The hash reads a grid unit that is infinite or not a number as zero, so that it does not erase what was hashed before. An invalid `snapToGrid` step returns the package's error message.

Chrome and Firefox write the same transform differently, so ports are compared within one browser.

## Elm + JavaScript React

Elm owns the layout core, the constraints, the React layer's decisions and the application's data; the host owns React, the DOM and the events. Label it a hybrid.

## Stress

`stress-tiles` uses 2,000 tiles and 800 pointer moves. Item comparison, sorting and
placeholder lookup visit the layout on each move. `stress-moves` exercises 10,000
pointer moves on 200 tiles. `stress-edits` mixes edits and compaction on 1,000 tiles.
The `js-active` control limits listener removal on unmount to active drags, as
the Rust port does.
