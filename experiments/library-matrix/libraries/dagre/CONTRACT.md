# dagre

The library is `@dagrejs/dagre` 3.1.5 with `@dagrejs/graphlib`. `reference.mjs` builds seeded flow charts (long edges, back edges, parallel edges, self loops, edge labels, four directions) and lays them out with the default algorithms.

## What a port implements

The whole pipeline of `layout()` for flat graphs, in the language itself. The upstream modules are readable in `node_modules/@dagrejs/dagre/dist/dagre.js` and `node_modules/@dagrejs/graphlib/dist/graphlib.js`:

- **Graph.** The directed and undirected multigraph with its maps: nodes, `in`, `out`, `preds`, `sucs`, edge objects, edge labels, and the compound `parent`/`children` maps that the layout graph always has. Edge ids are strings joined with `\x01`; an undirected graph orders its end points by string comparison.
- **Layout.** `buildLayoutGraph`, `makeSpaceForEdgeLabels`, `removeSelfEdges`, the depth-first `acyclic`, `nestingGraph` on a flat graph, `asNonCompoundGraph`, the **network simplex** ranker (`simplify`, `longestPath`, `feasibleTree`, `initLowLimValues`, `initCutValues`, leave/enter/exchange), edge label proxies, `removeEmptyRanks`, `normalizeRanks`, `normalize`, **ordering** (`initOrder`, `buildLayerGraph`, `barycenter`, `resolveConflicts`, `sort`, `sortSubgraph`, `crossCount`, the bias and best-so-far loop), `insertSelfEdges`, the coordinate system, **Brandes-Köpf** positions (both conflict types, four alignments, `balance`), and the undo steps through `updateInputGraph`.
- **Snapshot.** `runLayout` keeps a deep copy of all node labels for a later dynamic layout. The program passes `useDynamic: false`, so it is never read, but upstream always makes it; a port makes a deep copy of the node map too and keeps it with the graph.

Out of scope, because this program never reaches it: clusters (`setParent` by the caller, border segments, subgraph constraints), the greedy, tight-tree and longest-path options, custom orders, and dynamic layout.

## Representation

- Graphlib keys everything by string id. A port does the same: string-keyed maps, no interning of node ids to integers.
- Iteration order is insertion order, and a key that is deleted and added again moves to the end. Use a map with these semantics and removal in constant (amortised) time.
- Labels are mutable records shared by reference between the layout graph and the graphs derived from it (`simplify`, `asNonCompoundGraph`, the layer graphs). Whether a label has a field (`rank`, `x`) matters in several places.
- Generated names (`_d`, `rev`, `_root`, `_se`, `_ep`) use one counter for the module.
- Coordinates are doubles; keep the order of operations. `Array.prototype.sort` is stable.

## Output

Per graph: node and edge counts, number of edge points, width, height, the sums of the point coordinates and a hash; with `detail`, also every node (`id, x, y, rank, order`) and edge (`v, w, name`, label position, points). `mix` truncates `imul(h, 31) + v` to 32 bits, and `v` may be fractional.

## Elm · persistent data

Graph keys remain strings. A shared label is a record in a persistent `Array`, and each graph holds its index. Each update passes the new store to the next layout step. Where traversal order matters, two `Dict` trees track key and insertion order. Updates copy paths and cost logarithmic time. The snapshot is still built.
