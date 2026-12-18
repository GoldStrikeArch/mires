# FingerprintJS compiler comparison

Use the public [FingerprintJS source](../fingerprintjs) and the implementations in
[ports.json](ports.json). The default runtime comparison uses idiomatic Rust and
eight other compiler families. Compact and hybrid Rust are separate experiments.

After the [root setup](../README.md) and [toolchain setup](../COMPARATORS.md), run
the following from this directory.

```sh
npm run build
npm run check
npm run measure
npm run summarize
npm run parity:feature
npm run kernel:production
npm run bench:production:smoke
```

`npm run check` applies the offline kernel and numeric seed cases to the minified
upstream module and all three Rust variants as well as checking the other comparators.
Fresh reports go under `results/`. Checked-in reports alongside this file are archival.
The [contract](CONTRACT.md) defines the shared scope. Read static checks, normalized
browser comparisons and extended API differences separately. The extended check can fail
on observable function names or arities even when visitor IDs agree. Only a complete
Chrome, Firefox and Safari run can qualify for the three-browser summary. Package formats
and the Rust packages' size budgets are additional checks.

The Node kernel measures MurmurHash3 over varying ASCII and Unicode inputs. It uses
minified modules and a duplicate port for the A/A noise check. Browser timing includes
module evaluation, load, immediate get and lazy visitor ID access in fresh pages,
with local bundle transfer excluded. A page module performs the measurements so that
both arms use native page objects in Firefox. The runner checks the exact bundles against the
normalized contract before timing, tolerates minified source function names in that gate,
and checks visitor ID and ordered component keys on every pair. Handwritten JS hosts,
especially Elm's, contribute to both size and time.

For a local macOS run without Safari Remote Automation, use the following
after `npm run check`. The loopback runner opens a Safari tab and uses
WebDriver for Chrome and Firefox. Each capture starts on a fresh page.

```sh
for browser in chrome firefox safari; do
  node tools/browser-parity.mjs --browser "$browser"
done
npm run parity:feature:summary
```

Add `--minified` to the runner and use `npm run parity:feature:summary -- --minified`
for the separate production ESM report. Both commands exit nonzero for any
observed difference, including a changed function name. The summary checks
the hashes of all distribution files and fails on missing browser coverage.

For all nine default ports on Chrome, run
`npm run bench:production -- --browsers chrome --scenarios idle` and then `npm run runtime:summary`.

Smoke runs exercise four pairs in idle Chrome and write to `results/smoke/`.
Summaries require at least 20 pairs per scenario and matching invocation, browser
versions, scenarios, runs and warmups across the selected ports. Each port records
the requested browsers before measurement so a partial run cannot reuse old results.

For timing, run `npm run bench:production`
and `npm run runtime:summary` after measuring the current artifacts. The defaults use
30 pairs per scenario in Chrome, Firefox and Safari under idle, CPU and DOM load.
Use `-- --ports rust-idiomatic,rust-compact,rust-hybrid --browsers chrome` on the
benchmark command for a focused comparison. Pass the same `--ports` to the summary.
