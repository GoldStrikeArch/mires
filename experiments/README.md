# Public comparisons

The [library matrix](library-matrix/README.md) covers 33 npm libraries, an offline application
(Explorer), two pilots (including React) and a runtime floor. [FingerprintJS](fingerprintjs-compare/README.md)
has separate browser, package and kernel checks. Both use Rust through Mires, ReScript,
Melange, js_of_ocaml, Scala.js, Dart, Kotlin/JS, Elm and GopherJS.

## Large workloads

For application-sized inputs, use [the stress suite](library-matrix/README.md#large-workloads).
It compares Mires with stock and bundled npm over pinned Zed revisions, checks the other
ports on the same data, and measures MiniSearch indexing independently of retained-index
search. Run the diff diagnostic before attributing an advantage to compiler output.

## Try three Rust ports

From the repository root, with the pinned Rust toolchain and Node installed, run

```sh
unset CARGO_INCREMENTAL
npm ci
bash scripts/build.sh --locked
npm ci --prefix experiments/library-matrix
cd experiments/library-matrix
libs=minisearch,diff,lz-string
node tools/build.mjs --library "$libs" --language rust
node tools/qualify.mjs check --library "$libs" --language rust --environments node
node tools/qualify.mjs bench --library "$libs" --language rust --environments node
node tools/sizes.mjs --library "$libs" --language rust
npm run matrix
```

Read the generated `build/library-matrix/report/MATRIX.md` at the repository root.
The checked-in reports are historical snapshots. Keep the raw receipts, including failed
runs, when comparing revisions. Use an idle machine and repeat with different seeds.

## Full matrix

Set up the [other toolchains](COMPARATORS.md), build the [FingerprintJS ports](fingerprintjs-compare/README.md)
first to prepare the shared tools, and install the matrix dependencies as above. In
`experiments/library-matrix` run

```sh
npm run build
npm run node:check
npm run chrome:check
npm run audit
npm run selftest
npm run node:bench -- --language rust
npm run sizes
npm run matrix
```

Explorer pins its five component source inventories in `components.manifest.json` and records exact local compiler/artifact hashes in a generated build lock under `build/library-matrix/locks/`. Rebuilding with a new compiler requires only rebuilding Explorer; if component sources or the composite linker have changed, inspect the differences and refresh the manifest with `node tools/lock-components.mjs --library explorer --language rust` (pass `--frozen` to freeze exact toolchain/artifact digests in `components.frozen.lock.json`) and rebuild `node tools/build.mjs --library explorer --language rust`. Substitute the affected language.

The audit checks build and parity receipts, artifact hashes and 28 supplemental suites
per language. Use `npm run audit -- --jobs 3` to run independent verifiers concurrently.
The audit, timing and reporting commands require one toolchain per
language across the selected builds. Rebuild that language together after changing
compilers. For browser-only tasks the Node run checks the runtime guard. Parity
requires a browser where both implementations can perform the operation.
`chrome:check` covers browser-only workloads and async host APIs. The React pilot
supports Chrome and Firefox. `node:bench` selects every timed workload that supports
Node. Drop the language filter to time all nine languages.

See the [controlled comparison](library-matrix/README.md#controlled-comparison-of-the-ten-library-workloads)
for the ten new workloads, the [published Rust crate comparison](library-matrix/crates/README.md)
for separate native results and the [compiler regression tests](library-matrix/mires-bugs/native-diff/README.md)
for native and Mires correctness checks.

## Interpreting a result

* Keep the upstream algorithm, data structures, setup, observable behavior and error paths
  where the language permits. Use ordinary language collections and idioms. Put specialized
  alternatives in separately named variants. For example, the default Rust LZ-String port
  uses a dictionary keyed by UTF-16 sequences. Its hand-built prefix table is preserved under
  [variants](library-matrix/variants/lz-string/rust-prefix) outside the matrix.
* Read each library's `CONTRACT.md` before comparing. MiniSearch includes indexing 400
  documents in the timed search task. Diff cost depends on edit count. uPlot exercises a
  subset of chart operations. The npm long build can use embedded Wasm. Elm ports include
  handwritten JavaScript, including operations in JMESPath. Both suites patch the Elm
  scheduler for synchronous calls. Treat those results as Elm with a custom JS host.
* Compare each task against both the installed npm package and the bundled, minified Node
  control. A ratio below one means lower median elapsed time. Check the duplicate-port
  A/A measurement and sample spread before interpreting a small difference. Cases and
  sampled output checks can expose shortcuts but cannot prove general equivalence or
  that every implementation is equally idiomatic.

## Other workloads

`npm run build:corpus` and `npm run test:corpus` exercise the [browser workloads](browser-workloads/README.md).

After the root setup, run the [React experiment](react-compiler-bench) from the repository root.

```sh
npm ci --prefix experiments/react-compiler-bench
npm --prefix experiments/react-compiler-bench run bench
node experiments/react-compiler-bench/profile.mjs
```

The production run compares the same JSX with and without React Compiler against Rust
with automatic optimization and an explicit memoization variant. It checks five builds,
including the size build, against plain React at server render, mount and after each
scripted click. Four builds are timed in balanced order. Use the shared React DOM server
renderer for component comparisons. The exported renderer measures each stack's own
server path. Client timings include synchronous React work in happy-dom and exclude
browser layout and paint. The profiler reads the recorded run and checks module hashes.
