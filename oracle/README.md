# Differential tests

[Build Mires from source](../README.md#building-from-source) and run these commands from the repository root with `CARGO_INCREMENTAL` unset. The first run may download pinned sources and crate dependencies.

The [main runner](run-oracle.mjs) compares test outcomes in JavaScript and native Rust. Start with the fast tier. Use `--tier full` to expand coverage, `--only` and `--profiles` to isolate a failure, and `--compare-stdout` to check printed output across all selected suites.

```sh
node oracle/run-oracle.mjs --tier fast
node oracle/run-oracle.mjs --tier full --only coretests,alloctests --profiles release-speed --compare-stdout
```

Check `build/oracle/scorecard.md` for failures and `build/oracle/receipt.json` for the profiles, ignored tests and per-run results. Save the receipt before rerunning or use `--out-dir` to keep runs separate.

## Additional suites

Run the upstream UI and Miri cases, upstream crate tests, safe Rust stress tests and JavaScript interop tests separately. Each runner writes its own named receipt and scorecard under `build/oracle/`.

```sh
node oracle/run-rustc-ui-upstream.mjs --tier fast
node oracle/run-upstream-crates.mjs --tier fast
node oracle/run-adversarial-safe.mjs --engines node --polluted-proto
node oracle/run-js-ffi.mjs --tier fast --require-tsc
```

The last command uses TypeScript from the root npm install. For either of the last two suites, install Bun and Deno alongside Node.js and pass `--engines node,bun,deno --require-engines node,bun,deno` to require all three.

## Coverage and exclusions

Keep upstream assertions intact. Record exclusions and their reasons in the relevant manifest or skiplist. Remove exclusions when the cases pass.

- The [UI and Miri](rustc-ui-upstream/manifest.json) and [crate](upstream-crates/manifest.json) manifests select upstream cases.
- Check the skiplists for [core](coretests/skiplist.json), [alloc](alloctests/skiplist.json), [internal collections](alloc-internal/skiplist.json), [std](std-tests/skiplist.json) and [safe Rust](adversarial-safe/skiplist.json).
- Look up previously discovered failures in the [crate](crates/discovered-bugs.json) and [UI and Miri](rustc-ui-upstream/discovered-bugs.json) regression records.

## Benchmarks

Run `rustup target add wasm32-unknown-unknown` from the repository root, then `node oracle/run-bench.mjs`. The [benchmark runner](run-bench.mjs) checks output checksums and writes timing and size measurements to `build/oracle/bench-receipt.json` and `build/oracle/bench-scorecard.md`. Use `--help` to select workloads, engines and profiles.

Run `node scripts/perf-size-gate.mjs` to check bundle sizes against the [Brotli size baselines](../scripts/perf-size-gate.mjs).

For the [React browser comparison](react-workloads/), run the following from the repository root.

```sh
cd oracle/react-workloads
npm ci
npx playwright install chromium
npm run build
npm run smoke
npm run bench
```

The local `build/` reports distinguish time through React commit from time through forced layout. Neither includes browser paint. Use `npm run diagnose` to count renders and DOM mutations or `npm run paced` to check update deadlines.
