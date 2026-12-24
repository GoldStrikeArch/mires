# alien-signals 3.2.1 ports

Every port has the same split: `system` (nodes, links, `notify`, `link`, `propagate`, `shallowPropagate`, `isValidLink`), `signals` (everything that can call user code: `unlink`, `checkDirty`, `updateComputed`, `run`, `flush`, the disposers and the public API) and the seeded program.

| Language | Nodes and links | `propagate` / `checkDirty` stacks | Module state | `finally` |
| --- | --- | --- | --- | --- |
| Rust | structs in two slot arenas with free lists, typed `NonZeroU32` ids; node data in an enum; boxed closures | two buffers kept in the runtime | `Runtime` value per run, passed to callbacks as `&mut` | none, panics abort |
| ReScript | one mutable record per node with a `kind`, one per link; absent = `undefined` | `list` cells | module record, reset at the start of `run` | `switch … \| exception`, rethrow |
| Melange | as ReScript; stored closures are uncurried (`[@u]`) | `list` cells | as ReScript | `match … with exception`, re-raise |
| js_of_ocaml | as ReScript, but links are a `Nil \| Link of {…}` variant and "no subscriber" is a sentinel node, since `Some x` allocates | `list` cells | as ReScript | as Melange |
| Scala.js | a sealed class with four subclasses, a `Link` class, `null` for absent; `js.Function0` callbacks | `Stack` cells | fields of a `Signals` instance per run (an `object` adds an accessor call to each use) | `try/finally` |
| Dart | as Scala.js, nullable references | `Stack` cells | top-level variables, reset | `try/finally` |
| Kotlin | as Scala.js, nullable references | `Stack` cells | top-level variables, reset | `try/finally` |
| Elm · persistent data | immutable records in two `Array`s, `-1` for absent, slots reused | `List Int` | `Runtime` value threaded through every function and callback | none, no exceptions |
| GopherJS | one struct per node with a `kind`, one per link, pointers | `stack` cells | package variables, reset | none: `defer` is slow in GopherJS |

## Differences from the original, in all ports

- Values are 32-bit ints instead of `any`, and getters do not receive the previous value (the program ignores it).
- npm's one bound function that reads or writes depending on `arguments` is a read function and a write function. This avoids the rest parameter that npm pays for on each read.
- `'getter' in node` is a test of a kind field, an enum tag or a class.
- The walk that disposes child effects is written twice in npm and is one function here.
- `queued` slots are cleared as in npm, except in Rust and Elm, where the queue holds numbers.
- In ReScript, Melange, js_of_ocaml and Scala.js the labelled loops of `propagate` and `checkDirty` are loops with flags or one self-recursive function. The order of visits is the same.

## Rust and Elm

- Freed node slots are reused, so queue entries and dispose handles carry a generation. npm relies on the cleared flags of the dead object.
- `dispose` unlinks a node from its parent without reporting it unwatched. npm does report it and disposes the node a second time, with no effect.
- `subs` is read after `update`, not before, because a freed link slot may have been reused. In this workload both reads give the same link.
- Signals and computeds live until the runtime is dropped. Effects and scopes are freed on disposal.

## What favours or hurts a language

- **Rust, for:** a read goes through a `Copy` handle (`Signal`, `Computed`, or an enum of the two) and a `match`, where every other port calls a closure, like npm's bound function. That is how Rust signal libraries look, but it saves one indirect call per read. The user's getters and effects are still boxed closures called through the node. The reused stack buffers also save the cell allocations of the other ports.
- **Rust, against:** each hop is an id, a bounds check and an array load instead of a field load, and a callback is moved out of its node and back for every call.
- **Scala.js:** callbacks are `js.Function0`, not `() => Int`, which would wrap each closure in an object with one shared `apply`.
- **Dart:** `-O2` checks the type of every int a closure returns. The changed-value test uses `identical` (JS `===`), and `| 0` is a small arithmetic helper, because `!=` and `toSigned` became dynamic calls there.
- **GopherJS, against:** every function that may call a func value is compiled into a resumable form: all reads, `checkDirty`, `unlink`, `run`. `system.go` keeps the other functions out of it. Nothing in idiomatic Go avoids this for user callbacks.
- **Elm, against:** each field write copies a record and an array path, and each callback returns a tuple. It does the same steps with far more work per step.
