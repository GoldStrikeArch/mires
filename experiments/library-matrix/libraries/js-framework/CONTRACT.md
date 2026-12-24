# js-framework-benchmark, keyed React

The application is the keyed `react-hooks` entry of [js-framework-benchmark](https://github.com/krausest/js-framework-benchmark): a table of rows with create, append, update, swap, select, remove and clear, a `useReducer` store, a memoised `Row` and a memoised `Jumbotron`. `reference.mjs` is that file with its JSX written as `jsx` calls, a seeded generator in place of `Math.random`, and the row count as a parameter. The driver mounts it in a fresh `div`, clicks its real buttons and links inside `flushSync`, reads a few cells after each step, and unmounts.

## What a port implements

Everything in `reference.mjs`: the generator, the word lists, `buildData`, the reducer with its array copies, the four components, and the driver.

- **React.** Every port bundles the same production React 19.3.1. Languages with maintained bindings use them (`mires-react`, `@rescript/react`); the others call `createElement` or `jsx` through their interop.
- **Memo boundary.** After an action, only rows whose `item` identity or `selected` flag changed rebuild their elements, and `Jumbotron` never re-renders. Use `memo` with the same comparison, or the binding's equivalent that gives the same boundary.
- **State.** Rows are records with an integer id and a string label in the language's own types. Unchanged rows keep their identity through every action, and each action builds a new array as the reference does.
- **Elements.** The same tags, attributes, attribute order, text nodes and event handlers (one closure per link per rendered row). No event delegation, no `innerHTML`, no direct DOM updates.

## Output

After each step: row count, `textContent` of the first, middle and last row, and the number of selected rows; with `detail`, also the container's `innerHTML` after mounting and after each step.

## Elm + JavaScript React

Elm owns both generators, the row records, the state and the reducer. A persistent array can share paths across updates. The host receives the complete row array on each action, preserving the encoded object of each unchanged row for `React.memo`. JavaScript runs the four components, React hooks, click driver and DOM reads. Report the combined cost, including synchronous port messages.
