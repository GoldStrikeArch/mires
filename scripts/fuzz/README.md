# Differential fuzzing

The fuzzer compares stdout byte for byte and checks that JavaScript and the reference program both exit normally or both abort. [Templates](gen.mjs) and [random Rust programs](gen-ast.mjs) generated with `--ast` use `no_std` and a WebAssembly reference built by rustc. Use `--std-ast` for programs that need `std` and a native rustc reference.

[Build Mires from source](../../README.md#building-from-source) and run from the repository root with `CARGO_INCREMENTAL` unset. The [runner](run.sh) prepares the selected sysroots and uses rustup to install `wasm32-unknown-unknown` when needed.

```sh
bash scripts/fuzz/run.sh --fast-smoke -j 4
bash scripts/fuzz/run.sh 10 --family j --all-profiles --verify-passes -j 4
bash scripts/fuzz/run.sh 20 --ast --all-profiles --flag-matrix -j 4
bash scripts/fuzz/run.sh 15 --std-ast --all-profiles -j 4
```

The number immediately after `run.sh` sets the seed count. Use `-j` for parallelism because simultaneous runs share and reset the same working files.

`--flag-matrix` varies compiler settings by seed. `--verify-passes` checks the whole batch for optimizer witness failures and requires each targeted optimization to fire on at least one seed. Family `j` adds extra coverage checks.

## Reproduce a failure

Copy `build/fuzz/<seed>/` before rerunning that seed. The runner recreates the directory even with `--keep`, which retains passing cases too.

- For a rejected seed, check `gen.err`, `oracle.compile.log` and `<profile>/js.compile.log`.
- For a mismatch, inspect `prog.rs`, `<profile>/stdout.diff` and the reported exit classes. A timeout or different exit class can leave the diff empty.

Replay one seed with the original generator, profile, engine and compiler settings. Keep `--flag-matrix` if used, and omit the batch check `--verify-passes` when isolating a runtime mismatch.

```sh
bash scripts/fuzz/run.sh 1 --seed 123 --ast --flag-matrix --profile release-speed --keep
```

The [shrinker](shrink.mjs) tries to reduce the first mismatching profile's program to `shrunk.<profile>.rs`. The fast smoke run skips shrinking. Use `--no-shrink` to skip it on other runs or set `SHRINK_BUDGET` to limit evaluations.
