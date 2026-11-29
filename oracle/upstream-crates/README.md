# Upstream `crates.io` Differential Test Suites

This directory defines pinned, 100% unmodified upstream `crates.io` unit and
integration test suites executed differentially via `cargo mires test --diff`
with `RCGJS_WITNESS_CHECK=1`.

## Design

- **Zero vendoring**: Upstream `.rs` files are never committed to this repo and
  never edited or weakened. Exact crate versions are pinned in
  [`oracle/crates/Cargo.lock`](../crates/Cargo.lock) and resolved from
  `${CARGO_HOME:-$HOME/.cargo}/registry/src/` (automatically running
  `cargo fetch --locked --manifest-path oracle/crates/Cargo.toml` if needed).
- **Ephemeral offline harnesses**: For each crate in [`manifest.json`](manifest.json),
  [`oracle/run-upstream-crates.mjs`](../run-upstream-crates.mjs) symlinks all
  unmodified upstream files into `target/oracle-work/upstream-crates/<crate>-<ver>/`,
  strips unavailable benches/examples/dev-dependencies from the ephemeral
  `Cargo.toml`, copies `oracle/crates/Cargo.lock`, and runs Cargo offline
  (`CARGO_NET_OFFLINE=true`).
- **Explicit skip accounting**: Every skipped individual test (`skippedTests`
  and `releaseSkippedTests`) or skipped profile (`skipProfiles`) is recorded in
  [`manifest.json`](manifest.json) with an explicit rationale.

## Usage

```bash
# Fast tier (curated 7 diverse crates in dev & release-speed profiles, suitable for PR CI)
node oracle/run-upstream-crates.mjs --tier fast
node oracle/run-upstream-crates.mjs --tier fast --profiles dev,release-speed

# Full tier (all 64 crates across dev and release-balanced with witness checking; 0 releaseSkippedTests)
node oracle/run-upstream-crates.mjs --tier full

# Custom crate / profile / witness selection
node oracle/run-upstream-crates.mjs --only pulldown-cmark,bytes,indexmap --profiles dev,release-balanced,release-speed --witness 1
```

Outputs are written to `build/oracle/upstream-crates-receipt.json` and
`build/oracle/upstream-crates-scorecard.md`. The runner exits non-zero on any
compilation failure, runtime failure, witness mismatch, or native-vs-Mires
outcome mismatch.
