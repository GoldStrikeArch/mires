# React pilot

The smallest React program that uses every path the React ports need: `createRoot`, `flushSync`, a function component with state and an effect, a ref, a memoised keyed child, an inline style and real click events. It proves the builders and is the template for the React libraries.

Every port bundles the same production React 19.3.1 (`tools/prepare-references.mjs`). `Item` re-renders only when `id`, `active` or `select` changes, and `select` is stable. Text children are the same nodes as in the reference: `item ` and the id are two children.
