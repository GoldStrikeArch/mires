# alien-signals 3.2.1

The workload is the seeded program in `reference.mjs`: a layered graph of computeds over `width` signals, effect scopes that watch the last layer, and steps that write signals in batches and singly. Some computeds change their dependencies with their value, some rarely change their result, every fourth effect owns a nested effect, every effect has a cleanup, and `churn` disposes and recreates whole scopes.

## What a port implements

`src/system.ts` and the parts of `src/index.ts` behind `signal`, `computed`, `effect`, `effectScope`, `startBatch` and `endBatch`: the doubly linked dependency lists (`link`, `unlink` with version checks and link reuse), `propagate`, `checkDirty` and `shallowPropagate` with their explicit stacks, the flag bits, the effect queue with its reversal of inserted parents in `notify`, `updateComputed`, `updateSignal`, `run`, `flush`, `purgeDeps`, `runCleanup`, the `HasChildEffect` disposal path and `unwatched`.

- Nodes and links are linked, mutable records. Languages without shared mutation use the closest structure they have (indices into arenas in Rust, for example) and keep the same algorithm and visiting order.
- Getters and effects are real closures created by the program and called through the node, as in the original.
- `trigger`, `isSignal` and its siblings, `getActiveSub`, `setActiveSub` and `getBatchDepth` are outside the workload.
- Exceptions thrown by user callbacks are outside the domain.

## Output

`[sink, computes, runs, cleanups]` after each step when `detail` is set, then the totals with a hash of the last layer. `computes`, `runs` and `cleanups` count callback calls, so a port that re-evaluates more or less than alien-signals fails. Values are int32 and wrap.

## Domain

`salt` is at most 2^27 so that `16 * salt` stays below 2^31. The largest graph is 150 layers deep; a first read recurses through the getters, as in the original.

## Elm · persistent data

The runtime passes through every getter and effect. Nodes and links keep the same adjacency lists in two persistent `Array` stores. A write copies a record and an array path. Reused slots carry generations in the queue and disposal handles so an old handle cannot act on a new effect. Queue entries hold ids and can remain in unused slots. Callback counts and traversal order still apply.
