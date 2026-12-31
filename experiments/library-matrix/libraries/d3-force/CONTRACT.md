# d3-force 3.0.1

The workload is the seeded program in `reference.mjs`: random nodes and links, a simulation with the many-body, link, collide, x, y and center forces that the parameters select, and a fixed number of ticks. The output is `alpha` and every node's x, y, vx and vy as exact doubles.

## What a port implements

`simulation.js` (`tick`, `lcg.js` as the jiggle source), `manyBody.js` (Barnes–Hut), `link.js`, `collide.js`, `x.js`, `y.js`, `center.js`, `jiggle.js`, and the parts of `d3-quadtree` 3.0.1 they use: `addAll`, `cover`, `add` with chains of coincident points, `visit` and `visitAfter`.

- The quadtree is rebuilt on every tick (and on every collide iteration), as in the original, with four-child internal nodes and linked leaves.
- `visit` and `visitAfter` use explicit stacks and push the quadrants in d3's order. Force sums are floating-point, so any other order changes the last bits and fails.
- Forces are applied in insertion order: charge, link, collide, x, y, center.
- Per-node strengths, radii, distances, biases and degree counts are computed once at initialisation, as in the original.
- Nodes are allocated records. A port may use a struct with named fields; it may not batch the arithmetic, reorder it, or keep a tree across ticks.

## Domain

Initial positions come from the generator, so the phyllotaxis placement (and its engine-specific `cos` and `sin`) is not reached. `alphaDecay` is a parameter, so `Math.pow` is not reached either. Only `+ - * /`, `Math.sqrt` and `Math.floor` on finite doubles remain, and results are bit-exact in every engine. Node counts are non-negative. `seed` is any 32-bit signed integer (`-2147483648..=2147483647`), converted to Mulberry32's 32-bit unsigned state with two's-complement wrapping (`seed | 0` / `seed >>> 0`).

## Elm · persistent data

Each tick uses the same force order and builds the required quadtrees anew. Elm replaces records and array paths when a force changes a node. Insertion copies a quadtree path, and `visitAfter` builds an annotated tree. A visit carries the current node’s velocity and random seed through the traversal and writes back the velocity when it ends. Include those allocations in the comparison.
