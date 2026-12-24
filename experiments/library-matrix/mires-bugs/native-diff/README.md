# Native comparison tests

Each Rust test runs natively and through Mires. Its result and printed output must match. CI does not run this suite.

Run from the repository root with the pinned Rust toolchain and Node. No npm install is needed.

    unset CARGO_INCREMENTAL
    bash scripts/build.sh --locked
    bash experiments/library-matrix/mires-bugs/native-diff/run.sh

The default profiles are `release-speed`, `release-size` and `dev`. Append profile names to select a subset or include `release-fast`. Three tests that intentionally overflow are compiled only in release profiles.

For a focused run, use the following command. The previous `--open` flag is an alias.

    bash experiments/library-matrix/mires-bugs/native-diff/run.sh --regressions

Both runs include the [compiler regressions](tests/regressions.rs) for array sorting, array keys in `BTreeMap`, unwinding on capacity overflow and zero-offset field addresses.

The [React fixture](no-memo/src/lib.rs) runs separately in both modes. A Node worker gets 10 seconds to load the module. Both the plain loop and the `#[component(no_memo)]` loop must still be running after 500 ms. Other controls check a null return, a panic and ordinary strings that resemble compiler markers.
