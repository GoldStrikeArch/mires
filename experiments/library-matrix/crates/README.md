# Existing Rust crates next to their npm counterparts

These lanes run published Rust crates on the same workloads as their npm counterparts. The libraries can choose different algorithms and data structures, so these comparisons include library design as well as compiler quality. The runner checks the 32-bit checksum from Mires against native Rust and reports npm equality separately. A matching checksum alone cannot establish equivalent behavior.

From `experiments/library-matrix`, after installing the matrix dependencies and building Mires, run

```sh
unset CARGO_INCREMENTAL
node crates/run.mjs build
node crates/run.mjs time
```

Append one or more lane names to either command to select a subset. The available lanes are `rstar`, `yrs`, `dagre`, `fjadra` and `imbl`. `MIRES_ROOT` selects the compiler and output tree, defaulting to this checkout. The source manifests and npm packages come from the checkout containing the runner.

Each size runs all six orders of native Rust, npm and Mires. Each arm gets a fresh process, four untimed calls and at least five measured calls over at least one second. The runner records the median per process and the median across processes in `build/library-matrix/crates/timings.json`. A process failure, unstable result, invalid sample or native mismatch gives that size an error without timing or equality claims and makes the command exit unsuccessfully.
