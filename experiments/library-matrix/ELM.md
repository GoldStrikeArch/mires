# Reading the Elm results

The ten workloads below use an Elm worker with a JavaScript host. The [builder](languages/elm/build.mjs) makes outgoing port delivery synchronous. Elapsed time includes messages, conversions and host work. Code size includes the bundled host. Use the labels below when quoting a result.

## Elm · persistent data

Elm runs the workload and the driver. The host passes the input and returns the answer. Persistent structures change allocations, memory retention and sometimes the complexity of an operation. These results compare implementations of a workload. They cannot isolate code generation.

| Workload | What changes the comparison |
| --- | --- |
| [alien-signals](libraries/alien-signals/CONTRACT.md) | Each link or node write copies a record and an array path. Callbacks return the next runtime. |
| [d3-force](libraries/d3-force/CONTRACT.md) | Updates rebuild quadtree paths and records. A postorder visit constructs an annotated tree. |
| [dagre](libraries/dagre/CONTRACT.md) | Shared labels use array indices. String lookups and ordered writes use balanced trees. |
| [Immutable.js](libraries/immutable/CONTRACT.md) | Every edit in a batch is persistent. Elm cannot exercise transient ownership. Reads can build and retain a secondary collision index. |
| [RBush](libraries/rbush/CONTRACT.md) | A bulk-load swap copies two array paths. Leaf removal uses the unique id as identity. |
| [TanStack Table](libraries/tanstack-table/CONTRACT.md) | Row caches share one persistent store. A stable merge sort passes updates between comparisons. |
| [Yjs](libraries/yjs/CONTRACT.md) | Document edits copy paths and can retain old items. V1 updates use real byte buffers built from staged encoder instructions. |

## Elm + JavaScript React

The following results include React components and event handling written in JavaScript. Keep this label visible in comparisons of React implementations.

| Workload | Elm | JavaScript host |
| --- | --- | --- |
| [js-framework](libraries/js-framework/CONTRACT.md) | Generator, reducer, row state and stable encoded values | Components, hooks, clicks and DOM reads |
| [React Flow](libraries/react-flow/CONTRACT.md) | Data, geometry, change sets, driver choices and hash | Components, subscriptions, notifications and DOM events |
| [TanStack Virtual](libraries/tanstack-virtual/CONTRACT.md) | Virtualizer, measurements, scroll state, driver choices and hash | Hook, list rendering, scroll events, observer, timer and step loop |

A timing ratio that includes these three workloads describes the combined Elm and JavaScript applications. Their costs include the synchronous queries needed to render or update a view.
