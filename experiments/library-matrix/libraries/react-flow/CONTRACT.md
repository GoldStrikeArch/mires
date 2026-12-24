# React Flow (core)

React Flow is 16,000 lines, much of it pointer handling and optional panels. This contract covers its rendering core. In the reference, `reference.mjs`, all computation comes from the published `@xyflow/system` 1.0.2 and the React layer follows `@xyflow/react` 13.1.0 file by file (each section names its source). Both sides of the comparison therefore do the same work; the numbers describe this core, not the whole package.

## What a port implements

Everything in `reference.mjs` and the `@xyflow/system` functions it imports (readable in `node_modules/@xyflow/system/src` and in the bundle), in the language itself:

- **Stores.** The five vanilla stores (state replaced on every `setState`, listeners in insertion order), the per-id subscription maps, and the actions `setNodes`, `setEdges`, `updateNodePositions`, `addSelectedNodes`, `addSelectedEdges`.
- **System.** `adoptUserNodes` (with the identity check that keeps unchanged internal nodes, `parseHandles`, `calculateZ`, the updated-id set; flat graphs only), `updateConnectionLookup` with its cloned connection maps, `getNodesInside`, `isEdgeVisible`, `getEdgePosition`, `getElevatedEdgeZIndex`, `getBezierPath`, `getSelectionChanges`, and `NodeChangeset`/`EdgeChangeset` with `applyTo` for `position`, `select`, `data`, `add` and `remove`.
- **Components.** `StoreUpdater`, `GraphView`, `Viewport` (writes its transform to the DOM directly, as upstream does), `EdgeRenderer`, `EdgeWrapper`, `BezierEdge`, `NodeRenderer`, `NodeWrapper`, `DefaultNode`, `Handle`, the three contexts, `ReactFlow`, and the controlled `App`.
- **Hooks.** The same hooks per component: `useSyncExternalStore` for every store, node, edge and handle subscription (inline `subscribe` closures resubscribe on each render, as upstream), `useMemo` for the edge geometry, effects and refs.
- **Memo boundaries.** `NodeWrapper`, `EdgeWrapper`, `BezierEdge`, `Handle`, `NodeRenderer`, `EdgeRenderer` and `GraphView` are memoised on their props; `DefaultNode`, `Viewport`, `ReactFlow` and `App` are not. After dragging one node, only that node and its edges render.
- **Driver.** Click events are real DOM events; dragging calls `updateNodePositions` as React Flow's drag handler does on each pointer move; panning sets the transform as its zoom handler does.

Out of scope in the reference and in every port: d3 drag and zoom, connection dragging, keyboard and selection boxes, measuring with `ResizeObserver` (nodes have explicit sizes and handles), sub-flows, labels, markers, custom node types, mini map, controls and background.

## Representation

- Nodes, edges and internal nodes are the language's own immutable records, compared by reference identity. Optional fields (`selected`, `dragging`, `draggable`, `zIndex`) are absent until a change sets them.
- Lookups are insertion-ordered maps with string keys. `adoptUserNodes` clears and refills the same map.
- Coordinates are doubles, printed as JavaScript prints numbers in transforms and paths.
- Pass records to React as props without converting them to new JavaScript objects on each render.

## Output

After each step: the action, node and lookup sizes, edge and connection-lookup sizes, rendered nodes and edges, the viewport transform, and a hash of the transform of one rendered node and the path of one rendered edge; with `detail`, also the container's `innerHTML`. Chrome and Firefox write the same style differently (`translate(0px, 0px)` and `translate(0px)`), so the reference's output differs between browsers; ports are compared within one browser.

## Elm + JavaScript React

Elm owns the data, change sets, geometry, random choices and output hash. Versions preserve node and edge identity across persistent lookups. The host reuses unchanged encoded objects and owns React components, subscriptions, store notifications and DOM events. Each `NodeWrapper` render requests `getNodeDimensions` and `nodeHasDimensions` from Elm. Report the combined cost, including synchronous queries and change messages.
