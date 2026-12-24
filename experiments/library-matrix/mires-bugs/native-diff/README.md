# Native comparison tests

These Rust tests exercise Mires's representation and loop optimizations. Each test runs natively and through Mires. Its result and printed output must match. CI does not run this suite.

Run from the repository root with the pinned Rust toolchain and Node. No npm install is needed.

    unset CARGO_INCREMENTAL
    bash scripts/build.sh --locked
    bash experiments/library-matrix/mires-bugs/native-diff/run.sh
    bash experiments/library-matrix/mires-bugs/native-diff/run.sh --open

Both commands default to `release-speed`, `release-size` and `dev`. Append profile names to select a subset or include `release-fast`. Three tests that intentionally overflow are compiled only in release profiles.

## Known failures

`--open` runs the ignored tests in [open_bugs.rs](tests/open_bugs.rs) and a separate [React component fixture](no-memo/src/lib.rs). It succeeds only if the following failures reproduce in the specified profiles and every other case passes. A build error, missing test, changed diagnostic or unexpected fix fails the check.

| Regression | Affected profiles |
| --- | --- |
| Thirteen capacity overflows abort instead of unwinding through destructors and `catch_unwind`. | All release profiles |
| `BTreeMap` with `[u8; 4]` keys fails when reading a chunk. The ordinary suite checks `HashMap` separately. | All release profiles |
| Sorting a `Vec<[u8; 4]>` changes key counts. The test checks both multiplicities and order. | `dev` |
| A `#[repr(C)]` struct and its nested field at offset zero compare as different addresses. | All profiles |
| A diverging `#[component(no_memo)]` returns the number zero. | `release-speed` |

The component fixture uses the public macro and inline JS runtime. A Node worker gets 10 seconds to load the module and 500 ms to observe each call. The plain loop must still be running at that point. Other controls check a null return, a panic and ordinary strings that resemble compiler markers.

When a Rust case is fixed, update the per-profile expectations in [check-open.mjs](check-open.mjs). Once it passes everywhere, move it into the ordinary suite and remove its entry. The component expectations live in [no-memo/check.mjs](no-memo/check.mjs).

Run the failure checker’s self-tests without a compiler from the repository root.

    node --test experiments/library-matrix/mires-bugs/native-diff/open-report.test.mjs
