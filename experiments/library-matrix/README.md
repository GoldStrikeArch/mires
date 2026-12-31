# Library × compiler matrix

The matrix compares defined API subsets of 33 JavaScript libraries across nine compiled languages. It checks exact output against each pinned npm release and measures production bundle size and time against that reference. A further workload, Explorer, links each language's own IndexedDB, search, Markdown, compression and chart ports into an offline application. The `pilot` program exercises the harness, `react-pilot` checks React in Chrome and Firefox, and `floor` measures each language's runtime overhead.

| Language id | Family | Production variant built here |
| --- | --- | --- |
| `rust` | Rust through mires (this repository) | `cargo-mires` release-speed, abort, inline runtime, Rollup and Terser (ECMAScript 2020) |
| `rescript` | ReScript 12.3.0 | ES module emit; Rollup + node-resolve over `@rescript/runtime`; common Terser |
| `melange` | Melange 7.0.1 (OCaml 5.3.0) | `melange.emit` es6 with the emitted stdlib; Rollup + node-resolve; common Terser |
| `jsoo` | js_of_ocaml 6.4.1 | whole program, `--opt=3 --effects=disabled --target-env=browser --no-extern-fs`; module facade; common Terser |
| `scalajs` | Scala 3.8.4, Scala.js 1.22.0 | `fullLinkJS` (`scala-cli --js-mode release`), ES modules; common Terser |
| `dart` | dart2js | `dart compile js -O2 --no-source-maps`; comparator facade; common Terser |
| `kotlin` | Kotlin/JS, Gradle plugin 2.4.10 | `compileProductionExecutableKotlinJs`, whole program, ES2015 ES module; Terser, 2 passes |
| `elm` | Elm 0.19.2 plus a JS host | `elm make --optimize`; comparator wrapper; compiler-aware Terser on the Elm module; Rollup over the host; common Terser |
| `gopherjs` | GopherJS 1.21.0 + Go 1.21.13 | `gopherjs build -m`; comparator facade; common Terser |

These are the production rows of [`experiments/COMPARATORS.md`](../COMPARATORS.md) ("Which output
to compare"), built with the same toolchain invocations as the comparator ports
(`experiments/fingerprintjs-<family>/tools/build.mjs`). "Common Terser" is the comparator ports'
pass: `{ format: { comments: false }, safari10: true, module: true }`.

See the [setup and review guide](../README.md). Run `npm run matrix` for a fresh report in
`build/library-matrix/report/`. The [checked-in matrix](MATRIX.md) is historical.

The browser workloads use real host APIs. In the Elm rows, Elm implements the library logic for `idb`, `ky`, `uplot`, `workbox` and `explorer`, while each port's `js/index.js` executes only the documented I/O primitives (IndexedDB events, Fetch, service-worker caches and the Canvas context). The source and bundle figures in the report include the JavaScript host. Each workload's `CONTRACT.md` describes its API coverage and additional verifiers. [IndexedDB](libraries/idb/CONTRACT.md) · [Ky](libraries/ky/CONTRACT.md) · [uPlot](libraries/uplot/CONTRACT.md) · [Workbox](libraries/workbox/CONTRACT.md) · [Explorer](libraries/explorer/CONTRACT.md)

## Parsers, document models and interactive applications

Each contract links to port notes with language-specific differences. All eight workloads
use the same nine compiler families as the rest of the matrix. The Rust ports use the
workspace compiler and, where needed, the workspace React and web crates.

| Contract | Program exercised | Check in |
| --- | --- | --- |
| [Acorn](libraries/acorn/CONTRACT.md) | Parse scripts and modules, report tokens, locations, trees and errors | Node |
| [Excalidraw](libraries/excalidraw/CONTRACT.md) | Select, drag, resize, reorder and undo edits to a scene | Node |
| [ProseMirror](libraries/prosemirror/CONTRACT.md) | Build documents, apply and invert steps, map selections and rebase edits | Node |
| [xterm.js](libraries/xterm/CONTRACT.md) | Write terminal sequences, resize and reflow a headless screen | Node |
| [Zod](libraries/zod/CONTRACT.md) | Build schemas, validate records and report values and issues | Node |
| [cmdk](libraries/cmdk/CONTRACT.md) | Search and update a React command palette | Chrome and Firefox |
| [Preact](libraries/preact/CONTRACT.md) | Render trees, dispatch events and reconcile updates | Chrome and Firefox |
| [React Grid Layout](libraries/react-grid-layout/CONTRACT.md) | Drag, resize and reflow a responsive grid | Chrome and Firefox |

After the [toolchain setup](#builders-and-toolchain-setup), run `npm ci` here to prepare the
pinned npm references. This generates the Acorn corpus from its [case lists](libraries/acorn/corpus/make.mjs)
and installed bundles, and prepares the restricted adapters. See the [third-party notices](libraries/THIRD-PARTY-NOTICES.md).

```sh
libs=acorn,cmdk,excalidraw,preact,prosemirror,react-grid-layout,xterm,zod
node tools/build.mjs --library "$libs" --language all
node tools/qualify.mjs check --library acorn,excalidraw,prosemirror,xterm,zod --environments node
node tools/qualify.mjs check --library cmdk,preact,react-grid-layout --environments node,chrome,firefox
node libraries/zod/verify.mjs
```

Node checks the runtime guard for the three browser libraries. Their output must match the
reference in each browser. Keep the published npm adapter as the oracle. Each workload also
has a restricted JS control for work outside the shared scope. The optional `--matched`
controls isolate narrower choices in the Elm ports of cmdk, Excalidraw and Zod, and listener
cleanup in the Rust grid. These controls do not imply equal allocation or identical host APIs.

```sh
node tools/check-restricted.mjs node acorn,excalidraw,prosemirror,xterm,zod
node tools/check-restricted.mjs chrome cmdk,preact,react-grid-layout
node tools/check-restricted.mjs firefox cmdk,preact,react-grid-layout
node tools/check-restricted.mjs node --matched
node tools/check-restricted.mjs chrome --matched
node tools/check-restricted.mjs firefox --matched
```

Add `--stress` to the control checks to compare the large inputs. The optional
`tools/stress.mjs` runner uses the selected ports' parity receipts. Keep these measurements
separate from the Zed workloads below. For example, after checking the relevant ports, run

```sh
node tools/stress.mjs --library prosemirror --language rust --out ../../build/documents.json
node tools/stress.mjs --library cmdk --language elm --environment chrome --suite corpus --case bench-small --matched --out ../../build/palette.json
```

## Runtime regression gate

From the repository root on Linux or macOS with Node 24+ and Rustup, run on a quiet machine.

```sh
npm ci --ignore-scripts
npm ci --prefix experiments/library-matrix --ignore-scripts
npm run test:perf
npm run perf
npm run perf -- --full
```

The smaller run covers the standard diff, MiniSearch, LZ-String and JMESPath cases plus a generated 40k-line diff. The full gate uses its pinned set of 25 Node cases, the 18 [large workloads](#large-workloads), the ASCII and Unicode FingerprintJS hash kernels and the Leptos and Dioxus kernels. The last two check native Rust checksums before measuring JS. Browser startup and DOM rendering are outside the gate. The full run uses `ZED_REPO` or a sibling `zed` checkout. If neither exists it fetches the pinned history from upstream into an ignored bare repository.

[GitHub Actions](../../.github/workflows/runtime-perf.yml) runs the full suite on pull requests and pushes to main. Manual runs can select either suite. Raw samples, checksums, build hashes, attempts and summaries are in `build/runtime-perf/runs/` and the CI artifact. Read the current/baseline ratio as elapsed time, so 1.20 means 20% slower. The JS ratios provide context. Framework kernels have no npm control.

[The runner](../../scripts/runtime-perf.sh) builds a fixed Git revision in a separate cached clone and rebuilds the working tree. Both use release-speed. The reference commit must exist locally. Advance its SHA in a reviewed change only after comparing the new floor against the old one. Review any change in library bindings or case coverage. Avoid other builds in this checkout while timing.

Each case runs two instances of each build in balanced order for 24 samples after six warmups. Standard cases use the matrix protocol with rotating inputs. Large cases isolate each instance in a separate process and check every iteration's output. Preflight checks verify that both library bindings and Rust benchmark sources match the pinned baseline before building; compiler-only attribution refuses modified port sources unless `--allow-port-diff` (`MIRES_PERF_ALLOW_PORT_DIFF=1`) is passed for an end-to-end revision comparison. A correctness or build failure stops the run. A candidate is flagged when its median paired slowdown exceeds 15%, the lower quartile exceeds 5% and all four cross-build median slowdowns exceed 10%. A duplicate median ratio outside 0.85–1.18 on either build invalidates the attempt. Each case runs up to five attempts (with retries increasing batching from 15 ms / 1 iteration to 60 ms / 2 iterations); a clean attempt passes, two flagged attempts fail as a regression, and cases whose attempts were all A/A-noisy are deferred once at the end of the suite for up to two further attempts before failing as inconclusive. All attempts and raw timings remain in the receipt artifact. Inspect the raw evidence before rerunning a noisy job.

Enable the repository hooks with `bash scripts/fast-gate.sh --install-hooks`. Relevant commits run fast tests of the staged measurement and decision code. Opt in to the full, potentially multi-minute timing run before branch pushes with `git config mires.perfOnPush true`. This requires a clean checkout of the branch being pushed. Disable that local option with `git config --unset mires.perfOnPush`.

## Large workloads

Use a local Git checkout containing the full first-parent history of
[the pinned Zed commit](https://github.com/GoldStrikeArch/zed/tree/7279c76ef71d45504d7cfea00ee054f852ca0fbf).
The default is a sibling directory named `zed`. Override it with `ZED_REPO`. The suite
reads committed objects without checking out files or executing code from Zed. A separate
checkout is unnecessary if the objects already exist locally.

After [root setup](../README.md), run from this directory with other CPU-heavy work paused.

```sh
unset CARGO_INCREMENTAL
libs=diff,minisearch,jmespath,d3-hierarchy,lz-string,marked,fflate
node tools/build.mjs --library "$libs" --language rust
node tools/qualify.mjs check --library "$libs" --language rust --environments node
npm run stress
npm run stress:diff
npm run stress:report
```

Each run creates a directory under `build/library-stress/runs` at the repository root.
The diagnostic and report commands default to the most recent directory. Supply the
directory name after `--` to select a particular run. For a partial run, use
`npm run stress -- --cases index-20k,exact-20k,prefix-20k,fuzzy-20k`, then run
`npm run stress:report`. The diff diagnostic requires all three real diff cases.

* **Workloads.** Git revisions supply 21k–52k-line files, 5k or 20k commit subjects,
  commit metadata, the tree of tracked paths, a settings manual and source text. Queries
  are scripted. The two generated diffs place the same number of replacements in one block
  or across a file. They vary each round. The real tasks replay fixed snapshots.
* **Scope.** Import, Git reads, input preparation and validation stay outside the timer.
  Construction inserts the same documents one at a time and gets checked with additional
  lookups after timing. Searches reuse a live index, return full public hits, and time four
  batches of eight queries, reporting milliseconds per batch. JMESPath parses expressions
  and evaluates them in each call. LZ-String accepts a JS string and returns complete
  Base64 text. Both adapters use the same port sources as the corpus builds.
* **Controls.** Four independent Node processes take turns in balanced order. One runs
  npm, one runs bundled/minified npm and two run the same Mires artifact. Compare exact
  output hashes on every call, including the first and six warmups. The report uses 20
  measured rounds by default and withholds speed comparisons for fewer than 16 or
  a duplicate-port median ratio outside 0.85–1.18. The screening thresholds describe
  consistency on this machine. They do not establish statistical significance.
* **Diff diagnostic.** jsdiff uses negative array keys for some diagonals. The Rust port
  offsets indices and uses an arena for backpointers. An in-memory Rollup transform applies
  just the index offset and preallocation to a hash-checked jsdiff version, without editing
  the installation. It retains jsdiff's linked components. Measure it in both a shared
  process and isolated processes. A change of direction warrants investigating data
  representation and garbage collection before making compiler claims.
* **JMESPath sort diagnostic.** Elm evaluates each sort key once. Use the
  [separate matrix and JS control](libraries/jmespath/CONTRACT.md#elm-sort-control)
  to compare the same key schedule alongside npm. The standard search case has no sort.
* **Cross-language checks.** With the [other builders](../COMPARATORS.md) installed,
  build the same libraries with `--language all`, then run `npm run stress:check`.
  This compares the common operation-script interface across all nine families and writes
  `build/library-stress/cross-check.json`. MiniSearch uses one 20k-document script containing
  all 24 queries. The common LZ-String interface exchanges UTF-16 arrays. These checks
  establish output parity on the fixtures only. Timing uses the direct interfaces above.

## Commands

Run from this directory (`npm --prefix experiments/library-matrix run <script>` works from the root).

```sh
node tools/build.mjs --library pilot --language all      # 9 builds, one receipt each
node tools/check.mjs --library pilot                     # exact parity: node, chrome, firefox, safari
node tools/bench.mjs --library pilot                     # timing: node, chrome, firefox (safari)
node tools/sizes.mjs                                     # static sizes, LOC, runtime floors
node tools/matrix.mjs                                    # MATRIX.md + matrix-results.json

npm run pilot                                            # all five for the pilot (and the floor)
npm run all                                              # all five for every library
node tools/selftest.mjs                                  # the harness's own logic, no toolchains (Chrome and Firefox for the realm test)
```

| Tool | Options |
| --- | --- |
| `build.mjs` | `--library <ids\|all>` `--language <ids\|all>` (both required), `--clean` (delete the port's work directory first, so no Dune `_build`, Gradle project, `.scala-build`, `elm-stuff` or staged copy carries over; global caches such as `~/.gradle`, `~/.elm` and `GOCACHE` stay), `--timeout 1200` (seconds per port) |
| `check.mjs` | `--library` (required), `--language`, `--environments node,chrome,firefox,safari` (default: Node plus the library's list), `--readable` (also check `dist/index.js`), `--call-timeout 30` (seconds a call may run without progress before the cell is `hang`) |
| `bench.mjs` | `--library` (required), `--language`, `--environments`, `--design triplet\|pairs`, `--samples 24`, `--warmups 2`, `--min-sample-ms 20`, `--seed 1`, `--call-timeout 30`, `--aa-range 0.85,1.18` (an A/A p50 outside it refuses the cell) |
| `sizes.mjs` (partial run) | `--library` / `--language` update those rows of the shared `sizes.json` and keep every other library's rows |
| `selftest.mjs` | `--receipts <dir>` (its scratch modules go to `<dir>/selftest`; the directory must be inside the repository, whose files the browser test serves) |
| `sizes.mjs` | `--library`, `--language` |
| `matrix.mjs` | `--output <dir>` (default: this directory) |
| all | `--matrix <registry>` (default `matrix.json`), `--receipts <dir>` (default `build/library-matrix`; the build work directories go to `<dir>/work`) |

An invalid option is a usage error (exit 2) before any work. `build.mjs`, `check.mjs` and
`bench.mjs` exit 1 when any cell failed; `sizes.mjs` and `matrix.mjs` exit 1 and write nothing when
any port's `dist/` is stale.

## Layout

```text
matrix.json                 registry: environments, languages, libraries, ports
libraries/<id>/             one library: CONTRACT.md, reference.mjs (adapter), corpus.json
                            (stand-ins also hold package/, the module standing in for npm)
languages/common.mjs        shared builder helpers: staging, Rollup, Terser, shape gate, dist/ writer
languages/opam.mjs          the local OCaml switch (Melange and js_of_ocaml)
languages/<language>/       build.mjs, plus shared templates (kotlin/gradle-template, gopherjs/go.sum)
ports/<library>/<language>/ one port: port.json and sources; dist/ is build output (git-ignored)
tools/                      build, check, bench, sizes, matrix, selftest, and the per-cell entry points
tools/lib/                  registry and receipts (Node), canonical forms, check runner and timing
                            protocol (browser-safe), browser driving and its page-realm bootstrap
MATRIX.md, matrix-results.json   generated report

build/library-matrix/       (repository build/, git-ignored)
  builds/<library>--<port>.json            build receipts
  logs/, attempts/<key>/<ns>/              build logs; the previous receipt and log of every rebuild
  previous-dist/<library>/<port>/          the dist/ moved aside by the last build
  checks/<library>--<port>--<env>.json     parity receipts (one per cell), <library>.summary.json
  bench/<library>/<key>--<env>--<case>--<design>.json   timing receipts (one per cell), <library>.summary.json
  sizes.json                               size receipt
  work/<library>/<port>/                   toolchain work directories (caches, staged sources)
```

## Port convention

Every port builds to **`dist/index.min.js`**, the production artifact, and **`dist/index.js`**, the
same compile before the final minifier pass (readable where the toolchain allows; for some families
the compiler output itself is already compact). Both are **ES modules with no imports** (static or
dynamic) and a **named export `run(input)`**. The builder also writes `dist/meta.json`
(toolchain, settings, attribution; written without timestamps, so a rebuild can be
byte-identical; see "Reproducibility").

- `input` is one corpus case's JSON-compatible value.
- The result is a value of the library's canonical form, or a Promise of one when the library is
  declared async: a string, a `Uint8Array`, or JSON (see "Checker").
- **No cross-call memoisation.** A port must not cache, memoise or precompute anything across
  calls that the reference does not (a module-level map keyed by the input, a counter, a lazily
  built table the reference rebuilds per call). Black-box checks cannot see a correct content cache,
  so this is a rule, backed by the bench-variant hook ("Timing") and the `module state` lint
  ("Sizes"), whose every flagged line needs a reason in the port's review.
- **Self-contained at run time.** A port loads no module, reads no file, touches no network and
  creates no global beyond its family's documented runtime globals: the runtime guard ("Checker")
  fails a port that does, unless the library declares `runtimeGuard.network: "allowed"`
  (host-API libraries such as Ky). The same holds for reference adapters: an adapter reads no file
  at run time (its data belongs in the corpus or in a module it imports).
- **Fail fast.** Surface failures through exceptions or the Rust panic runtime. A watchdog
  records a stalled cell as `hang`.
- **The boundary is part of the port.** Each port converts the JS input to its own types and the
  result back, idiomatically, and pays that cost inside `run`, timed with everything else. The
  harness does no conversion. Each `port.json` says, in `boundary`, what its port does. The pilot's
  boundaries:

| Language | Input | Output |
| --- | --- | --- |
| Rust | `JsValue`; `Reflect.get` binding; `read::<&str>()` (host string as Rust UTF-8), `read::<usize>()` | `JsValue::erase(string.as_str())` |
| ReScript | a record type, which is the JS object itself (no conversion) | the JS string |
| Melange | `< text : string; top : int > Js.t` read with `##` (no conversion) | the JS string |
| js_of_ocaml | class type; `Js.to_string` (UTF-16 to an OCaml UTF-8 string) | `Js.string` |
| Scala.js | `@js.native` facade trait (no conversion) | the JS string |
| Dart | `dart:js_interop` extension type (`String`, `int`) | `.toJS` |
| Kotlin/JS | `external interface` (no conversion) | the JS string |
| Elm | the JS host sends the input through a port; `Json.Decode` | a port message the host returns |
| GopherJS | `*js.Object`; `.Get(...).String()` (UTF-16 to Go UTF-8), `.Int()` | Go string to JS string |

Allowed techniques are the comparator contract's ("Allowed techniques" in
[`experiments/fingerprintjs-compare/CONTRACT.md`](../fingerprintjs-compare/CONTRACT.md)):
idiomatic code in the target language; no product JavaScript; Elm is the exception, with a JS host
under `js/` and the "mostly JS" label when the host is over half of the bundle; compiler emit
untouched, plus loading-only packaging. The packaging rules per family:

- **Native ES module output, used as emitted:** ReScript, Melange (Rollup bundles the emitted
  stdlib modules), Scala.js (`@JSExportTopLevel("run")`), Kotlin/JS (`@JsExport`), Rust (a facade
  re-exports the program's `#[js_export] fn matrix_run` as `run`; a three-letter export could
  collide with a minified local, which mires warns about).
- **Classic scripts, wrapped by a generated facade:** js_of_ocaml (`Js.export "run"`; the facade binds
  `module` so `jsoo_exports` is a fresh object, nothing is written to `globalThis`), GopherJS
  (`js.Module.Get("exports").Set("run", ...)`; the comparator facade binds `window` and `module`; the
  emit ships untouched with GopherJS's documented import side effects), Dart (`main()` publishes
  `run` on `globalThis.__matrixExports`; the comparator facade binds `self` and undefines
  `window`/`document`/`navigator`/`screen`/`location`, reads the object once and deletes the global).
- **Elm:** the port's JS host (`js/index.js`) imports the compiled program as `elm-program` and
  exports `run`. The comparator wrapper makes one change to the emit, inherited from
  `experiments/fingerprintjs-elm/tools/wrap-elm.mjs`: the outgoing-port manager's
  `_Process_sleep(0)` becomes `_Scheduler_succeed(null)`, so a response reaches the host
  synchronously on every call (Elm otherwise sleeps one timer tick after each dispatch).

Ports never re-implement the build: a port is sources plus `port.json`. Builders generate the
project files (`rescript.json`, `dune-project` and `dune`, `project.scala`, `pubspec.yaml`, the Gradle
project from `languages/kotlin/gradle-template`, `elm.json`, `go.mod`) in the work directory, next to
a fresh copy of the port's sources, so a deleted source can never survive in a toolchain's input
tree and no toolchain writes into the port.

### `port.json`

| Field | Languages | Meaning |
| --- | --- | --- |
| `schema`, `library`, `language` | all | `1`, the library id, the language id (must match the builder) |
| `boundary` | all | one sentence: how input and result cross the boundary |
| `entry` | rust, rescript, melange, jsoo, dart | entry source (defaults `src/lib.rs`, `src/Index.res`, `src/index.ml`, `src/main.ml`, `src/main.dart`) |
| `crateName` | rust | crate name (default `matrix_<library>`) |
| `main`, `host`, `elmJson` | elm | `src/Main.elm`, `js/index.js`, and an `elm.json` replacing the default (elm/core 1.0.5, elm/json 1.1.3) |
| `package`, `require`, `goSum` | gopherjs | package path (default `./src`), extra module requirements, extra `go.sum` lines file |
| `dependencies` | scalajs, dart, kotlin | `using dep` coordinates, a pub dependency map, Gradle coordinates |
| `libraries`, `rescript` | melange/jsoo, rescript | extra Dune libraries; extra `rescript.json` fields |

## Registry: `matrix.json`

- **`environments`**: `node`, and `chrome`, `firefox`, `safari` with their WebDriver name.
- **`languages.<id>`**: `label`, `builder`, `production` (the variant, in words), `sources`
  (extensions), `hostJs` (directories allowed to hold handwritten JS: Elm's `js`), `runtimeGlobals`
  (the globals the family's runtime documents creating: GopherJS `fs` and the Mires symbols
  listed in `matrix.json`, written `@@<description>`). The comment
  syntax, inline-JS markers, eval idioms and module-state patterns per language live in
  `tools/lib/source-stats.mjs`.
- **`libraries.<id>`**: `label`; `npm` (`package`, exact `version`, `entry` inside the package,
  optional `modules: "harness"` when installed under this directory) or, for a stand-in, `package`
  with `standIn`; `reference` (the adapter); `contract`; `corpus`; `output` (`form`: `string`,
  `bytes` or `json`; `async`); `normalisation` (`null`, or `{ name, description, module }`);
  `environments` (where parity must hold); `bench` (`cases`, `baseIterations`, optional `variant`,
  fixed call counts by case in `iterations` and an optional `restricted` control, or `null`); `runtimeGuard` (optional; `{ "network": "allowed" }` lifts the network guard); `role:
  "floor"` for the floor library.
- **`ports.<library>`**: language ids (the port lives in `ports/<library>/<language>/`), or
  `{ id, language, dir }` for a port elsewhere (used by the negative controls).

## Adding a library

1. **Pin the package.** The three libraries already in the root `package.json` (minisearch 7.2.0,
   fflate 0.8.3, marked 18.1.1) resolve from the root `node_modules`. Do not add root dependencies:
   add any other package to this directory's `package.json` `devDependencies` with an exact version,
   install it here (`npm install --prefix experiments/library-matrix`), and set `npm.modules:
   "harness"`.
2. **Write the adapter** `libraries/<id>/reference.mjs`: `export function run(input)`, importing the
   package's published ESM entry **by relative path** (no bare specifiers, no import map; the
   browsers load it from the same repository-relative URLs). It maps the corpus input onto the
   package API and adds no behaviour. The tools check that the installed version equals the pin
   and that the adapter imports the entry.
3. **Write `libraries/<id>/CONTRACT.md`** from this template:

   ```markdown
   # Library contract: `<id>`
   | Field | Value |
   | --- | --- |
   | Package | `<name>@<version>`, entry `<path>` |
   | Reference adapter | `reference.mjs`: what `run(input)` calls |
   | API subset | the exported functions and options the ports implement, and what they leave out |
   | Input | the JSON shape of a corpus input |
   | Output form | `string` / `bytes` / `json` (key order significant), sync or async |
   | Normalisation | none, or the precise named rule and why it is unavoidable |
   | Parity environments | node, or the browsers a host-API library needs |
   | Corpus | `corpus.json`, N cases |
   | Bench cases | case ids, baseIterations, and the bench variant (or why there is none) |
   | Caching | what the package itself caches across calls (ports may cache only that) |
   | Files | none: neither the adapter nor a port reads files at run time |

   ## Behaviour       the subset, precisely enough to port without reading the package source
   ## Parity domain    inputs the contract excludes, and why (e.g. exact float ties)
   ## Corpus           one line per case: what it exercises
   ```
4. **Write `corpus.json`**: `{ "schema": 1, "library": "<id>", "cases": [{ "id", "note", "input" }] }`.
   Include empty inputs, non-ASCII and astral text, boundary values, and the inputs the bench uses.
5. **Declare a bench variant** where the library allows one: `libraries/<id>/bench-variant.mjs`
   exporting `variant(input, k)` (k >= 1), a distinct input per k that (a) changes content
   throughout, leaving no large sub-input (prefix, suffix, document, field) unchanged across k, so
   no cache on a part of the input can hit, (b) keeps the work per call equivalent, (c) is
   deterministic and inside the parity domain; register it as `bench.variant`. The pilot's rotates
   the words by k and replaces a k-chosen word with a nonce. Every timed call then gets its own variant, and every verified output is
   checked against the reference on the same variant (see `libraries/pilot/bench-variant.mjs`).
   Without one, a port that caches by input content would time a cache hit.
6. **Register it** in `matrix.json` (`libraries` and `ports`), then build, check, bench, size.

## Adding a port

1. Create `ports/<library>/<language>/port.json` and the sources (layout per language as in the
   pilot: `src/` for all; Elm also `js/index.js`).
2. Add the language id to `ports.<library>` in `matrix.json`.
3. `node tools/build.mjs --library <id> --language <language>`, then `check.mjs`, then the rest.
4. Exact parity in every environment the library names is the bar. A port that builds but fails
   parity stays in the matrix with its failure.

## Builders and toolchain setup

Each `languages/<language>/build.mjs` compiles one port with the family's production settings and
packages the ESM; its header comment states every setting and where it comes from. Toolchains are
the comparator ones, set up by the existing scripts (`experiments/COMPARATORS.md`, "Install and
reproduce"); the builders never install or upgrade one.

| Language | Needs | Set up by |
| --- | --- | --- |
| rust | compiler binaries at `target/release`, rustup's pinned nightly | unset `CARGO_INCREMENTAL` and run `bash scripts/build.sh --locked` before building ports |
| rescript, elm | root `node_modules` (`rescript` 12.3.0, `elm` 0.19.2; Elm packages in `~/.elm`) | `npm ci` at the root; `ELM_BIN` overrides Elm |
| melange, jsoo | opam root `.toolchains/opam`, switch `mires-comparators`; `DUNE_JOBS=4` | `npm run setup:comparators:ocaml` (`MIRES_OPAM_ROOT`, `MIRES_OPAM_SWITCH` override) |
| scalajs | `scala-cli` on PATH (the Coursier bin directory is put first), Java; Maven Central (`COURSIER_REPOSITORIES`) | `brew install scala-cli` |
| dart | `dart` on PATH, SDK `^3.13.0` | an installed Dart SDK; `DART` overrides |
| kotlin | Gradle 9.4.1 at `experiments/fingerprintjs-kotlin/build/toolchains/gradle-9.4.1` (downloaded and SHA-256-verified by that comparator's build), Java; Maven Central | `node experiments/fingerprintjs-kotlin/tools/build.mjs` once; `GRADLE_BIN` overrides |
| gopherjs | GopherJS 1.21.0 and Go 1.21.13 under `.toolchains/go`, `GOCACHE` there | `npm run setup:comparators:go` (`MIRES_GO_ROOT` overrides) |
| browsers | Chrome, Firefox; drivers via Selenium Manager (`~/.cache/selenium`) | selenium-webdriver 4.41 in the root `node_modules`; Safari needs `safaridriver --enable` (admin) |

The Kotlin Toolchain lane (`KOTLIN_BIN`) is the comparator's readable/proxy variant and is not
built here: the production row is the Gradle lane. The Kotlin builder instantiates one shared Gradle
project (`languages/kotlin/gradle-template`) per port under `build/library-matrix/work/`, with
`kotlin.srcDir` pointing at the staged sources; no port carries a Gradle project.

## Build receipts

`tools/build.mjs` follows `experiments/tools/run-comparator-builds.py`: it hashes the port's build
inputs (the port minus `dist/`, its builder directory, `languages/common.mjs`,
`languages/opam.mjs`, the root `package.json` and `package-lock.json`) before and after the build,
moves the old `dist/` to `previous-dist/` so it can never pass for fresh output, runs the builder
in its own process group with a timeout (`exitCode` 124 and `timedOut: true` when it expires),
records every artifact's bytes and SHA-256, re-runs the module shape gate (no imports, `run`
exported), and keeps the previous receipt and log under `attempts/`. `built` requires a zero exit,
`dist/index.min.js`, a passing shape gate, unchanged inputs and `meta.json`. When the previous
receipt had the same inputs, `reproducibility.identical` says whether every artifact is
byte-identical. The Rust builder's `build-info.json` records the compiler binary
hashes and invocation arguments.

React builds also bind the matrix npm manifests, reference preparation script and generated
React modules, plus the React bindings for ReScript where applicable. Rust builds bind the
facade, proc macros and declared workspace crates. Before reusing a Rust receipt the harness
checks the local backend, linker and CLI against the recorded digests. Rebuild the compiler
before comparing revisions.

**Reproducibility.** `identical` compares one rebuild with the previous receipt; it is evidence,
not a guarantee, and MATRIX.md's "reproduced" means exactly that. Kotlin/JS needed a setting: with
the comparator's settings, clean Kotlin builds differed run to run (the supertype order in
`initMetadataForClass(...)` comes from identity-hashed sets; 3 distinct pilot outputs in 4 clean
builds, 2 in 3 for the FingerprintJS sources). The shared Gradle template runs the compiler in
process with a constant identity hash (`-XX:+UnlockExperimentalVMOptions -XX:hashCode=2`, a JVM
setting, no compiler flag or emit change), after which 8/8 clean pilot builds and 4/4 FingerprintJS
builds were byte-identical. The Rust `meta.json` hashes the artifact input graph, which holds
absolute paths: Rust builds reproduce in place, not across checkout locations. After any rebuild
that changes an artifact, its check and timing receipts are stale and must be re-run.

**Freshness.** Every consumer (checker, timing, sizes, report) first proves that the port's `dist/`
is the output of its current receipt: the receipt says built, every recorded artifact still has its
digest, `dist/` holds nothing unrecorded, and the build inputs still match `sourceAfter`. Otherwise
the port is `stale` (or `not-built` / `build-failed` when there is no successful receipt): the
checker and the timing tool refuse to run it and exit 1, and for a stale port `sizes.mjs` and
`matrix.mjs` refuse to write anything. The per-cell receipts are authoritative;
`<library>.summary.json` describes the last invocation only.

**Bindings.** Every check and timing receipt records what it was measured under, and is current
only while all of it still holds; otherwise it is `stale` everywhere: the timing tool will not gate
on it, and the report shows `stale` and counts nothing from it.

- **The library binding** (`tools/lib/registry.mjs` `libraryBinding`): the corpus digest; the
  reference identity, which is the adapter and every module it reaches through static imports,
  re-exports and literal dynamic `import()`s (a computed `import()` is an error, since it cannot be
  bound), the npm version and entry digest, and the digest of the whole package directory (the
  installed npm package, or the stand-in's directory, following symbolic links to their content and
  recording each link), so a file in the package read at run time is bound too; the
  normalisation module and its module graph; the output form; the bench-variant module and its
  graph.
- **The harness code**, by content: `harness.sha256` over `tools/lib/canonical.mjs`,
  `check-runner.mjs`, `tools/check.mjs`, `tools/check-cell.mjs`, `browser.mjs`, `page.mjs`,
  `cells.mjs` and `registry.mjs` for check receipts, and over `canonical.mjs`, `protocol.mjs`,
  `tools/bench.mjs`, `tools/bench-cell.mjs`, `browser.mjs`, `page.mjs`, `cells.mjs` and
  `registry.mjs` for bench receipts (`HARNESS_CODE` in `registry.mjs`).
  The protocol version strings are kept for people; any edit to these files makes their receipts
  stale. Build receipts record `harness` for `tools/build.mjs` and the Node version.
- **The environment's major version.** A Node receipt is current only under the same Node major as
  the tool reading it. The timing tool gates only on a check receipt from the same major version of
  the browser it is timing in, and the report shows a browser's timing as `stale` when it was
  measured in another major version than that environment's parity. Minor and patch updates do not
  invalidate receipts; every receipt records the full version.

The sizes receipt binds the JS reference row the same way. A partial `sizes.mjs` run updates only
its rows and libraries; every row carries `measuredAt`, and the report checks each row against the
current artifact, so a library is never dropped from the report by a partial run.

## Checker

One cell is one port in one environment: a fresh Node process (`tools/check-cell.mjs`) or a fresh
page load in a WebDriver session, running `tools/lib/check-runner.mjs`. The reference adapter is
imported and run on every case first, then the port, so nothing the port does at import time can
reach the reference.

For a browser-only task the Node receipt is `guard-only`. Matching exceptions when
browser APIs are unavailable give no evidence of browser parity. A timed case must
produce a reference output in the measured environment. If selecting browsers
explicitly, run the Node check too before timing.

**Page realm.** In a browser, the page itself loads the code. WebDriver inserts the same-origin
bootstrap `tools/lib/page.mjs` as a `<script type="module">` and waits for its result, and the
bootstrap imports the runner, which imports the reference and the port. So all of them run in the
page's realm (`globalThis === window`), as on any web page, never in the realm of the WebDriver
script. In Firefox that realm is Marionette's sandbox: a module imported from it has its own
`Error`, `Object` and `Uint8Array`, so host errors (`fetch`, `URL`, `Cache.put`) fail
`instanceof Error`, IndexedDB values and `structuredClone` results are objects of another realm, and
`TextEncoder` output is a cross-compartment `Uint8Array`, an order of magnitude slower to index.
The cell's request and its result cross WebDriver as JSON text preserving `-0` (WebDriver argument
objects lose their key order); the bootstrap removes the request and its per-load token from the DOM
before importing the runner, and both the bootstrap and the WebDriver listener capture the reporting
builtins beforehand, so later code cannot read the token from the DOM or break reporting by patching
them. `tools/selftest.mjs` checks the realm, `-0` transport and builtin-patching controls in Chrome
and Firefox.

Each case runs as a **call sequence on one input object**, identically on both sides: `first` (a
fresh `structuredClone` of the case input), `repeat` (the same object again), and `rewritten` (the
same object with its contents replaced in place by the next case's input, when both are plain
objects or both arrays). Every step compares the canonical output **and the input's canonical JSON
after the call**. So a port that mutates its argument differently from the reference, or that caches
by input identity (it returns a stale result on `rewritten`), fails the case; a case's
`failedStep` says where.

Outputs are compared by **canonical text, exactly** (`tools/lib/canonical.mjs`):

- `string`: the value must be a string; its canonical text is `JSON.stringify(value)`, exact for
  every JS string (lone surrogates are escaped).
- `bytes`: the value must be a `Uint8Array`; the text is its hex.
- `json`: a strict serializer: plain objects with their key order (order is part of the output),
  arrays, strings, booleans, `null`, `undefined`, numbers with `-0`, `NaN` and the infinities kept
  apart, BigInts. Any other object is an error, never a silent conversion.

A library may declare one **named normalisation** (`normalisation: { name, description, module }`,
a browser-safe module exporting `apply(value)`), applied to both sides before canonicalisation and
recorded with its module digest in every receipt. The default is none. When the reference throws,
the port must throw too (`both-threw`; messages are recorded, not compared). Returning a value the
output form rejects (a `Map` for `json`) is not throwing: it fails the case, and a reference that
does it makes the case `reference-error`. Returning a Promise for a synchronous library, or the
reverse, fails the case.

**Runtime guard.** The module shape gate at build time is syntactic (no `import` declaration, no
`import()` expression), so the checker also watches the code while it runs.

- **Port phase** (the port's import and every call), everywhere: `fetch`, `XMLHttpRequest`,
  `WebSocket`, `EventSource` and `navigator.sendBeacon` record a violation and throw, unless the
  library declares `runtimeGuard.network: "allowed"`; and the own property names (and symbol
  descriptions) of `globalThis` are compared before and after: a new global outside the family's
  `runtimeGlobals` is a violation (host-internal symbols such as Node's `undici.*` are ignored).
- **Node, port phase:** a synchronous module resolve hook (`module.registerHooks`,
  `tools/check-cell.mjs`) refuses every module load other than the port artifact: an `import()`
  built in an eval string, a `data:` URL, a Node builtin, and a module the process already loaded
  (the reference's own package). `process.getBuiltinModule`, `process.binding`,
  `process._linkedBinding` and `process.dlopen` throw. A guard error the code leaves unhandled (an
  unawaited `import()`) is recorded, not fatal, so it ends as a named violation.
- **Node, reference phase:** the same hook refuses Node builtins and the same process functions
  throw, so the reference adapter cannot read files at run time (it is an `error` of the library
  contract when it tries).
- **Browsers:** the check and bench pages carry a Content-Security-Policy that allows scripts,
  connections, images, frames and workers only from the loopback origin, so a `data:` or `blob:`
  module or script is refused and reported (`CSP refused …`); and the loopback server charges every
  request to the page load that made it (the `/__load/<N>/` token in its path, or in its Referer;
  each load is closed out before the next starts), which must ask only for the files the cell needs.
- A violation fails the cell (`runtime guard: …`), and a violation seen in Node refuses the port's
  timing in every environment (`runtime-guard`).

What the guard cannot see: in a browser, an `import()` of a module the page already loaded makes no
request (the Node cell catches it); a request whose page sets `referrerpolicy="no-referrer"` and an
absolute path cannot be attributed, and is charged to the cell running at the time; WebAssembly
compiled from inline bytes is not guarded (it is counted as an eval reference); `eval`, `Function`
and `import.meta` themselves are allowed (some runtimes need them; they are counted); reads of
globals the reference set up and changes to existing globals' values are not tracked.

**Threat model.** The harness catches accidental divergence and the common shortcuts: identity and
content caches (under bench variants), input mutation, delegation to the reference, network and
module loading, file reads, hangs, panics, and stale or rebound receipts. It is **not a security
sandbox** against a deliberately adversarial port: a port written to evade it can, for example
cache on a part of the input a variant leaves unchanged, or compute inside WebAssembly. Source
review of every port, together with the lint columns (`module state`, `eval refs`, `embedded JS`,
`host JS`), is part of every port's acceptance, not an optional extra.

**Hangs.** The cell sends a heartbeat before every call (Node: synchronous stderr lines; browsers:
`navigator.sendBeacon` to the loopback server). A cell silent for `--call-timeout` seconds
(default 30) is stopped (the Node process is killed; the browser session is quit and reopened for
the next cell) and recorded as `hang`, naming the last call it started, instead of blocking until a
whole-cell timeout.

Environments are Node first, then the browsers the library lists. Browsers are driven as in
`experiments/browser-workloads/tools/run.mjs` (selenium-webdriver, Chrome `--headless=new`, Firefox
`-headless`, files served at repository-relative URLs from an explicit whitelist with
`cache-control: no-store`, no import map). SafariDriver needs “Allow Remote Automation”.
The optional local Safari runner below uses a regular tab instead.
`referenceStableAcrossEnvironments` in the summary says whether the reference itself produced the
same digests everywhere.

## Timing

### Controlled comparison of the ten library workloads

Build the compiler with `bash scripts/build.sh --locked` at the repository root and leave
`CARGO_INCREMENTAL` unset. Follow the toolchain setup above. Run from this directory on an
idle, plugged-in Mac with Chrome, Firefox and Safari installed.

```sh
MIRES_SAFARI_PAGE=1 caffeinate -dis node tools/run-comparison.mjs
```

The runner starts with the ten libraries listed in [comparison-matrix.mjs](tools/comparison-matrix.mjs).
It uses fresh existing builds where possible and rebuilds missing or changed ones. It puts receipts
in `build/library-matrix/controlled` at the repository root. The two extra Rust builds change only
HashMap imports in staged copies of Virtual and React Flow. [map-evidence.mjs](tools/map-evidence.mjs)
checks the source difference and exercises the emitted representations in Chrome outside the
timing run. An import change can leave the active storage identical. The report withholds
map ratios if the probe cannot establish distinct representations. It also checks whether
Dagre's standard ordered index already uses a native Map.
For Immutable it tests whether the secondary collision index is reached on any scheduled
input in Node, with a separate collision-heavy positive control. See `map-evidence.json`.
[ELM.md](ELM.md) describes the persistent implementations, scheduler and JavaScript React hosts.

Each engine has its own report. Node runs the seven compute workloads. Chrome, Firefox and Safari
also run the three React workloads. Open `RESULTS.md` in the controlled directory. To refresh the
reports from existing receipts, run `node tools/comparison-report.mjs ../../build/library-matrix/controlled`.
The report recomputes arm order balance, variant verification counts, challenge indices,
power and CPU eligibility, medians and ratios from each accepted record.
Restarting the runner resumes matching completed cells, including noise rejections. Use a new output
directory as the first argument for a new series.

For a shorter run on a Mac with at least seven logical CPUs, use a separate output directory.

```sh
MIRES_SAFARI_PAGE=1 caffeinate -dis node tools/run-comparison.mjs ../../build/library-matrix/concurrent --parallel
```

The [parallel runner](tools/run-parallel.mjs) uses one Node worker, two Chrome sessions,
three Firefox sessions and one visible Safari session. Each engine and workload has one
owner. After two warmups it measures a full balanced block of four rounds, or six for
Table and Virtual. The runner records this choice in `parallel-schedule.json` before starting.
It keeps the same call counts per round, verification and duplicate bounds. It requires AC
power and allows up to three logical cores of estimated outside activity. This excludes
the worker group, WindowServer and Safari services. Workers can contend for CPU, memory and
cooling. Use these results for broad comparisons, with less precision on close timings.
To resume the timing stage alone, use `MIRES_SAFARI_PAGE=1 node tools/run-parallel.mjs <directory>`.
Keep serial and parallel measurements in different directories.

Safari uses WebDriver by default. `MIRES_SAFARI_PAGE=1` selects a local Safari tab on macOS,
without changing browser preferences. Each cell runs in a fresh same-origin frame with the same
bootstrap as WebDriver. Keep the Safari benchmark tab visible and let it finish. Measurements
pause while the document is hidden. A cell hidden during measurement is rejected. Chrome and
Firefox run headless.

The serial run waits for AC power and at most 130% estimated outside CPU use (100% is one
logical CPU). It samples during a cell and rejects loss of AC or a time-weighted average above the
limit. Process accounting excludes descendants, WindowServer and, during headed Safari runs, Safari
and its WebKit services. This is an estimate. Other WebKit clients and short-lived jobs can escape
attribution. Receipts also retain system-wide busy time. A disturbed cell or failed duplicate control
gets at most two full fresh attempts independent of performance ratios. Prior attempts stay in
the receipt. The serial report requires 3 warmups and 12 measured rounds, shows paired quartiles and
compares common accepted sizes within each engine. It weights each represented library equally.
Noisy exclusions can change the mix of sizes.

### Protocol

[bench.mjs](tools/bench.mjs) uses [protocol.mjs](tools/lib/protocol.mjs) in Node and browsers.

1. Require a fresh build, a current Node runtime guard and a passing check for the same environment,
   artifact, harness, library binding and major engine version. Require the digest of the exact
   benchmark input in that engine. Floating-point and DOM serialization can vary across engines.
2. Prepare one verification plan per engine, library, case and arm count. A separate process or
   browser document runs the reference. The ten workloads have preregistered batch lengths, chosen
   to give shorter cases about 20 ms of baseline work per sample. Other workloads use an isolated
   reference calibration with `--min-sample-ms` and `baseIterations`. The measured reference never
   computes expected results.
3. In a fresh process or document for each timing cell, check the canonical input digest, import
   the arms in seeded random order and check each first output against the recorded reference.
   First calls and imports are separate from samples.
4. Every arm receives independent clones of identical inputs in identical call order. The variant
   index starts at one and advances once per call across warmups and samples. Clone batches are
   bounded to roughly 32 MB. A Williams design balances positions and adjacent pairs over full
   blocks. The default triplet design times the two port instances, source JS adapter and its
   Rollup/Terser bundle. Table and Virtual also include two instances of the restricted JS control.
   The 12-round comparison covers three four-arm blocks or two six-arm blocks. `--design pairs`
   runs the port/JS and duplicate port checks in separate realms.
5. After each round, check a shared crypto-seeded random output and the last output per arm.
   Deduplicate coincident picks. Verify the corresponding variant inputs against the plan. After
   timing, give each arm a distinct unseen variant and recheck the base output for determinism.
   These checks sample behavior. They cannot rule out a shared content cache, so retain the source
   review, mutation checks and global-state guard.
6. Reject incorrect output, stalled cells, and duplicate median ratios outside 0.85–1.18. The
   port and restricted JS duplicates each have their own gate. Receipts include per-call timings,
   median ratios, paired ratios, order, iteration counts, checks and machine load. With fewer than
   20 samples p95 is the maximum. A/A measures repeatability inside a shared realm. It cannot
   measure every source of bias.

The source adapter includes its own boundaries and any dynamic library features reached by the
workload. The additional JS controls in [Table](libraries/tanstack-table/restricted.mjs) and
[Virtual](libraries/tanstack-virtual/restricted.mjs) use the same feature subset and representations
as the typed ports. Run `node tools/check-restricted.mjs chrome` to compare the controls on the
corpus and three additional variants per case. The command also accepts `node`, `firefox` and
`safari`. Results describe the specific implementations and include language-boundary costs.

## Sizes

`tools/sizes.mjs` measures `dist/index.min.js` (and `index.js`) like
`experiments/tools/measure-comparators.mjs`: raw bytes, gzip level 9 with `mtime: 0` and Brotli
quality 11, both from Node zlib, each resource on its own. It also counts:

The source statistics come from `tools/lib/source-stats.mjs`, a small per-language lexer that
knows each language's comments (nested where the language nests them) and string literals
(triple-quoted, template and OCaml quoted strings included); it is a review aid, not a parser
(OCaml and Rust character literals holding a quote, and Rust raw strings, can confuse it):

- **target-language lines**: lines with code outside comments in the language's source extensions;
- **embedded-JS lines**: lines spanned by inline-JS constructs (`js!{…}`, `%raw`/`%%raw`,
  `[%mel.raw …]`/`[%%mel.raw …]`, `Js.Unsafe.js_expr`/`eval_string`, `[%js …]`, Kotlin
  `js( "…")`/`js("""…""")`, `js.eval(…)`, `new js.Function(…)`), each counted once over its
  whole bracket group or string literal however its lines break; markers in comments or strings do
  not count;
- **eval references**: code loaded from bytes or built URLs (`WebAssembly.instantiate`/`compile`/
  `Module`/`Instance`, `data:` and `blob:` URLs in strings, `URL.createObjectURL`, matched on the raw
  text), and occurrences of eval or `Function` idioms (`#[js(call = "eval")]`, an
  `external` bound to `eval`, `Js.Unsafe.global##.eval`, `js.Dynamic.global.eval`,
  `js.Global.Get("eval")`, `callMethod('eval')`, and `eval(`, `new Function(`, `import(` and
  `import.meta` in handwritten JS);
- **module state**: module-level mutable declarations (Rust `static mut`/cell statics/
  `thread_local!`, top-level `ref`/`Map.make`/`Hashtbl.create` in ReScript and OCaml, object-level
  `var`/mutable collections in Scala, top-level `var`/`final` in Dart, top-level `var` or mutable
  collections in Kotlin, package-level `var` in Go, top-level `let`/`var`/`new Map` in host JS). A
  lint for the no-memoisation rule: every flagged line needs a reason (the pilot's two are the Elm
  host's `app` and pending-`response` slots);
- **host-JS lines**: handwritten `.js` in the allow-listed host directory (Elm's `js/`), and any
  handwritten JS elsewhere in a port, flagged as outside the allow-list. The **"mostly JS"** label
  uses the comparator's rule (raw host-JS bytes over the minified artifact above one half);
  `mostlyJs.renderedShare`, the host's share of the unminified bundle, is kept beside it;
- the **runtime floor**: the production artifact of the same language's `floor` port (the identity
  program, `libraries/floor`), measured identically for all nine families. Each builder's
  `meta.json` additionally keeps the family's own attribution of the emit (mires shim bytes,
  `@rescript/runtime` and Melange stdlib modules, js_of_ocaml's `--no-runtime` difference, Elm's
  empty-worker runtime and the host share, GopherJS's prelude and `$packages` blocks);
- the **JS reference, for scale**: the adapter and its package modules bundled by Rollup with the
  common Terser pass.

**Static sizes, not a ranking.** They say nothing about speed, and a port's size reflects how it
was written as much as the compiler.

## Negative controls

Reproduce with temporary copies of a port, a temporary registry naming them
(`{ "id", "language", "dir" }` entries) and `--receipts <tmp>` (build work directories then go to
`<tmp>/work`), so the real receipts never change. Each of these must be refused or exposed:

| Control (a pilot port copy) | Result |
| --- | --- |
| wrong on one non-bench case (`ties`) | `check.mjs`: fail; `bench.mjs`: `parity-not-passed`; the report prints no ratio |
| returns its cached result when called again with the same input object | `check.mjs`: fail at the `rewritten` step; `bench.mjs`: `parity-not-passed` |
| caches by input content in a module-level map (passes every black-box check) | with the library's bench variant, timed honestly (no cache hit can occur); `module state` flags the map; without a variant it would time the cache (port/js 0.02), hence the no-memoisation rule |
| right for its first 100 calls, wrong after (passes the checker) | `bench.mjs`: `output-mismatch` from in-sample verification, no ratio |
| right for its first 200 calls, then never returns | `bench.mjs`: `hang` after `--call-timeout` |
| never returns on one case | `check.mjs`: `hang` after `--call-timeout` in Node and in each browser (the browser is closed from outside and the session reopened for the next port) |
| Rust port that panics on one case | the case fails fast (`rust panic at src/pilot.rs` thrown), not a hang |
| loads the reference package through `import()` in an indirect-eval string | Node `check.mjs`: fail (`runtime guard: module load …`); browsers cannot see it, but `bench.mjs` refuses the port everywhere (`runtime-guard`); `eval refs` counts it |
| caches the scan of the text before its last word (exact) | under the pilot's rotating variant no hit is possible (port/js 0.68 Node / 0.66 Chrome, its own single-pass algorithm); under the earlier append-only variant it timed 0.09 |
| keeps a content cache on `globalThis` (typed binding, no `%raw`) | `check.mjs`: fail (`new global __pilotCache`) everywhere. Matched inputs make this guard and source review particularly important |
| fires image, prefetch-link and iframe-fetch requests that land late | `check.mjs`: fail in Chrome and Firefox (`request /verify-…-probe`); the innocent port checked next passes (requests are charged to their own load) |
| imports a `data:` module through an indirect eval | `check.mjs`: fail in Node (`module load data:…`), Chrome and Firefox (`CSP refused script-src-elem data`) |
| calls `process.binding('fs')` in every call | `check.mjs`: fail in Node (`process.binding(fs)`); `bench.mjs`: refused in every environment (`runtime-guard`) |
| reference adapter reading a symlinked data file at run time | `check.mjs`: `error` in Node (the reference reached `process.getBuiltinModule(node:fs)`); the symlink's target content is in the binding, so a data change makes receipts stale |
| a library whose reference output depends on the engine (`Math.log`) | parity passes per environment (three different reference digests in Node, Chrome, Firefox); `bench.mjs` gates each environment on its own digest and times it |
| Unicode `toLowerCase` instead of ASCII folding | `check.mjs`: fail; `bench.mjs`: `parity-not-passed` |
| check receipt made before the corpus, the reference adapter, a module the reference loads with `import()`, or the output form changed | report: `stale`, nothing counted, no ratio; `bench.mjs`: `parity-not-passed` (stale) |
| check receipt from another Node major, or a browser major other than the one being timed | report: `stale`; `bench.mjs`: `parity-not-passed` (stale) |
| `dist/index.min.js` edited, a file added to `dist/`, or a source edited after the build | `check.mjs` and `bench.mjs`: `stale`, exit 1; `sizes.mjs` and `matrix.mjs`: exit 1, nothing written |
| a syntax error; a build past `--timeout` | build receipt `built: false` (exit 1; exit 124 with `timedOut`); consumers report `build-failed` |

Writing such controls: the ReScript builder refuses a direct `eval` (Rollup's EVAL warning fails the
build), and Terser removes a call to a side-effect-free infinite loop, so a hang control's loop
must write somewhere (to a float: an int32 counter wraps negative within seconds and ends the loop).
`tools/selftest.mjs` covers identity and content caches, argument mutation, hot-path divergence,
output-form loopholes, the network and eval-import guards, literal and computed dynamic imports,
source statistics on synthetic modules, `-0` cell transport, and the page realm and builtin-patching
controls of browser cells.

## Per-language notes for faithful ports

Found while writing the pilot; each one decides whether a library port reproduces JS behaviour.

- **Rust (mires).** Use ordinary Rust collections where their iteration semantics fit.
  JS insertion order may require an ordered map. Preserve lone surrogates as UTF-16 code
  units when a Rust string cannot represent them. Rust formatting rounds ties to even,
  while JS `toFixed` can round the same value differently.
- **ReScript.** `int` is a signed 32-bit type, but `*` compiles to `(a * b) | 0`, which loses bits
  once the exact product passes 2^53: 32-bit hashing needs `Math.Int.imul`. `Int.shiftRightUnsigned(x, 0)`
  is folded away (an `int` cannot hold the unsigned value), so unsigned output goes through a float.
  `Float.toFixed` is JS `toFixed`. Strings are JS strings (UTF-16); code points via `codePointAt`.
- **Melange.** JS strings, and `int` multiply emits `Math.imul`. Using any OCaml stdlib module
  (List, Hashtbl, Printf) imports emitted stdlib modules, so the builder emits the stdlib
  (`emit_stdlib true`, unlike the import-free comparator port) and bundles it: 19 KB of the
  pilot's 23 KB bundle before Terser is emitted stdlib, `List` alone 10 KB. `Js.Float.toFixed`, `Js.Map`, `Js.String.codePointAt` exist; there is no
  `padStart` binding.
- **js_of_ocaml.** Strings are OCaml byte strings: `Js.to_string` converts UTF-16 to UTF-8 (so ports
  work on UTF-8 bytes) and `Js.string` back. Native OCaml `int` is 63-bit but jsoo's is 32-bit: use
  `Int32` for portable 32-bit arithmetic. `Printf "%f"` uses JS `toFixed` up to 100 digits and
  below 1e21 (exact half-even beyond), and prints negative zero as `-0.000`, which `toFixed` does
  not. The runtime floor is 67 KB min (21 KB gzip).
- **Scala.js.** The pilot uses `JSNumberOps.toFixed` for JS decimal formatting,
  `getBytes(UTF_8)` and Scala collections. Int arithmetic is 32-bit (`Math.imul`), `%08x` prints
  the unsigned value, `sortBy` is stable; avoid `Long` (emulated). Strings are UTF-16.
- **Dart.** On the web an `int` is a JS number: `hash * 0x01000193` passes 2^53 and loses bits, so
  32-bit multiplies must be split (`(x << 24) + x * 403` for FNV). `List.sort` is not stable: add an
  explicit last key. `utf8.encode`, `runes` and `toStringAsFixed` (JS `toFixed`) behave as in JS.
  dart2js cannot emit ES modules (global-exports facade).
- **Kotlin/JS.** No fixed-decimal formatter in common Kotlin (`String.format` is JVM-only);
  the pilot calls `toFixed` through JS interop. Scaling before rounding can lose the
  distinction between an exact tie and the binary64 value just below it.
  `String.codePointAt` is JVM-only: code points are assembled from surrogate pairs. `UInt` gives
  32-bit unsigned arithmetic. `sortedWith` is stable; `LinkedHashMap` keeps insertion order. DCE is
  excellent (the floor is 46 bytes). The 2.4.10 IR compiler's output is reproducible only with a
  constant JVM identity hash (see "Reproducibility").
- **Elm.** No mutation, no typed arrays or `Uint8Array` across ports (bytes travel as JSON arrays of
  numbers or strings), no regex in `elm/core` (`elm/regex` is a JS `RegExp` wrapper), no
  fixed-decimal formatting and no hex printing in core; `Int` is a JS number, so 32-bit multiplies
  must be split and wrapped with `Bitwise.shiftRightZfBy 0`. `Dict` is ordered by key, not
  insertion: keep a first-occurrence index. All I/O and every host API goes through the JS host and
  ports, which are asynchronous in Elm (the wrapper's patch makes responses synchronous); a library
  needing browser APIs will be mostly JS host, and is labelled so above 50%.
- **GopherJS.** Strings are UTF-8; JS strings convert at the boundary (a lone high surrogate
  swallows the next code unit, a known GopherJS defect, `experiments/COMPARATORS.md`), so corpora must be
  well-formed UTF-16. `int` is 32-bit and `int64`/`uint64` are emulated (two 32-bit halves, slow).
  `strconv.FormatFloat` rounds ties to even (0.125 at two digits is `0.12`). A float converted to
  `int` or `int32` lowers to `x >> 0`, ECMAScript ToInt32 (wrapping modulo 2^32, NaN to 0), and
  GopherJS's `math.Trunc` is `Copysign(float64(int(x)), x)`, so it is wrong for |x| ≥ 2^31 (a
  comparator finding, met again in long). Truncate with `math.Floor` or `math.Ceil` by sign, which
  call JS `Math.floor`/`Math.ceil`, and reduce with `math.Mod` (JS `%`, exact) before converting to
  an integer.
  `sort.SliceStable` needs reflection (the pilot uses it), and `fmt` is large (the pilot uses `strconv` instead). `hash/fnv` is
  available. Goroutines map to GopherJS's scheduler; the comparator ports avoid them for host async.

  From the MiniSearch port (repros in `build/library-matrix/gopherjs-bugs/`):
  - GopherJS treats every call through a function value or interface method as possibly blocking,
    so the caller and all its callers become `$restore` state machines. This covers
    `sort.SliceStable`, `slices.SortStableFunc`, `sort.Interface` and closures; avoid them on hot
    paths.
  - Under `-m`, `&slice[i]` of a struct element is about 20× slower (`$indexPtr` runs an
    `Object.defineProperty` on every call).
  - `strconv` adds about 53 KB.
- **Everyone.** JS `<` on strings compares UTF-16 code units, while Rust, Go and jsoo (UTF-8 bytes)
  compare code points, which differs for astral against U+E000–U+FFFF characters; JS regex
  semantics (`\w`, `\s`, `u` and `v` flags, lookbehind, case-insensitive Unicode matching) exist
  natively only in the families that bind `RegExp` (ReScript, Melange, jsoo, Scala.js, Dart, Kotlin,
  GopherJS through `js`), while Rust needs a regex crate or a host binding and Elm has only
  `elm/regex`. Unicode case mapping (`toLowerCase`) depends on each runtime's Unicode tables; the
  pilot avoids it, and its negative control is exactly that bug.
