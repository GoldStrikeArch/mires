# The `mires` Differential Fuzzer (Template, Random AST/CFG & Native `std` Oracle)

This fuzzer generates defined-behavior Rust programs per seed, compiles them with a reference oracle (LLVM `wasm32-unknown-unknown` for `#![no_std]` programs or native host `rustc` for full `std` programs) and with `rustc_codegen_mires` across one or more compiler profiles, and runs every build. Every JavaScript build must produce the exact same stdout and finish with the same exit class (normal exit or abort) as the reference oracle.

```sh
# Template fuzzer (10 families a..j vs LLVM wasm32)
scripts/fuzz/run.sh 200                                                # seeds 0..199, all 10 families
scripts/fuzz/run.sh 30 --all-profiles -j 4                             # 3 seeds/family vs dev, release-size, release-speed
scripts/fuzz/run.sh --ci-smoke -j 4                                    # 30 seeds (3/family) across dev, release-size, release-speed
scripts/fuzz/run.sh 10 --family j --all-profiles --verify-passes -j 4  # pass-trigger stress + .lane.json verification
scripts/fuzz/run.sh 20 --seed 1000 --family d -j 4                     # heap/collections + non-escaping SoaRecord

# Grammar/type-directed random Rust AST & CFG fuzzer
scripts/fuzz/run.sh 20 --ast --all-profiles --verify-passes -j 4       # random no_std ASTs vs LLVM wasm32
scripts/fuzz/run.sh 15 --std-ast -j 4                                  # random std ASTs vs native rustc (dev, release-size, release-speed)
scripts/fuzz/run.sh 15 --ast --flag-matrix --all-profiles -j 4         # orthogonal flag-fuzzing presets
```

## Generator modes & reference oracles

| Mode | Generator | Oracle | Coverage |
| --- | --- | --- | --- |
| Default (`template`) | `gen.mjs` (10 families `a..j`, `seed % 10`) | LLVM `wasm32-unknown-unknown` (`shim.mjs`) | Structured coverage of all compiler & stdlib subsystems + dedicated pass-triggering Family `j`. |
| `--ast` | `gen-ast.mjs --mode no_std` | LLVM `wasm32-unknown-unknown` (`shim.mjs`) | Structurally novel random type graphs (structs, enums 2–12 variants, tuples, arrays, `Option`/`Result`/`NonZero`, `DropGuard`), 3–8 helper functions (values, `&T`, `&mut T`, slices, `impl Fn`/`FnMut`/`FnOnce`, bounded direct & mutual recursion), recursive expression trees across all integer widths & floats, fuel-bounded structured/labeled CFGs (`'l: loop` + `break 'l val` / `continue 'l`, guarded `match`, early `return`), and non-escaping `Vec<SoaNode>`. |
| `--std-ast` | `gen-ast.mjs --mode std` | Native `rustc` binary | Everything in `--ast` plus `std::panic::catch_unwind` over safe panics (`unwrap`, `assert_eq!`, intentional OOB BCE fallback, div-by-zero) verifying `Drop` counts, `HashMap`/`HashSet` with custom constant-hash `BuildHasher` collision chains (`entry`/`retain`/`drain`), `BTreeMap` with 200+ keys (multi-level splits/merges), `PathBuf` + `Cursor`/`BufWriter`, `f32`/`f64` transcendental math (`mul_add`, `powf`, `round_ties_even`, `copysign`, `hypot`, `tan`), and multi-yield `async` futures with cancellation drops and references across `.await`. |

## Pass-trigger verification (`--verify-passes`)

Passing `--verify-passes` compiles the highest-optimization profile (`release-speed`) with `-Cllvm-args=js-lane-report=<path>` (which emits `<out>.js.lane.json`), `RCGJS_SOA_DEBUG=1`, and `RCGJS_STR_PROV_DEBUG=1`, collects per-seed firing telemetry, prints a batch summary table, and **fails the run** if required passes did not actually trigger on at least one seed in the batch:

- Core required passes (`--ast` and `--family j`): `soa_vec`, `enum_repr`, `abi_flat`, `loop_opt`, `post_opt` (plus zero optimizer witness failures).
- Family `j` additionally asserts `fat_str`, `abi_registers` (`$rN` spill registers), `copyWithin`, `indexOf` (`memchr`), `ascii_lut`, `switch_stmt`, and `math_minmax`.

This prevents silent pass disqualifications (such as boxing a `Vec<T>` element type and accidentally disabling `soa_vec`).

## Orthogonal flag-fuzzing (`--flag-matrix`)

`--flag-matrix` deterministically cycles seeds across orthogonal compiler & link-time flag presets:
- `bytes-latest`: default opt-level, `JSC_PANIC=unwind`, `js-str=bytes`, `js-ecma-target=latest`
- `utf16-es2018`: default opt-level, `JSC_PANIC=unwind`, `js-str=utf16`, `js-ecma-target=2018`
- `fat-opt2`: `JSC_RUST_OPT_LEVEL=2`, `JSC_PANIC=unwind`, `JSC_STR_PROVENANCE=fat`, `js-str=bytes`
- `abort-es2018` (`opt2-es2018` in `--std-ast`): `JSC_PANIC=abort`, `js-str=bytes`, `js-ecma-target=2018`
- `fat-utf16`: `JSC_STR_PROVENANCE=fat`, `js-str=utf16`, `js-ecma-target=latest`

All required keyed sysroots are pre-built sequentially before spawning parallel workers.

## Structural delta-debugging shrinker (`shrink.mjs`)

When a seed diverges on any profile, `run.sh` preserves `build/fuzz/<seed>/` and invokes `scripts/fuzz/shrink.mjs` to produce `build/fuzz/<seed>/shrunk.<profile>.rs` (and `shrunk.rs`):

1. **Phase 1 (Coarse Structural `ddmin`)**: shrinks `rust_entry` / `main` body statements & balanced `{ ... }` blocks first, then bulk-drops unreferenced top-level items (`fn`, `struct`, `enum`, `impl`, `trait`, `mod`, `use`, `static`, `const`), then shrinks remaining helper bodies and nested blocks.
2. **Phase 2 (Simplification & Polish)**: strips redundant `black_box(...)` wrappers, collapses `if cond { a } else { b }` → `a` or `b`, reduces loop trip counts (`0..200` → `0..1`), and runs line-level `ddmin` polish with content-hash caching.
3. **Fast `--shrink-opt-diff` mode**: whenever `dev` agrees with the oracle and only a release profile (`release-speed` / `release-size`) diverges, `run.sh` automatically shrinks by comparing `dev` vs `<failing-profile>` directly (skipping LLVM/native compilation on every shrink step), then verifies the final shrunk repro once against the authoritative oracle (bisecting checkpoints if needed).

`SHRINK_BUDGET=<n>` caps shrink evaluations (default `150`). Pass `--no-shrink` or `--max-shrinks-per-family <N>` to limit shrinking.

Standalone shrinker CLI:
```sh
node scripts/fuzz/shrink.mjs input.rs shrunk.rs --cmd "./check.sh {file}" --budget 150
node scripts/fuzz/shrink.mjs input.rs shrunk.rs --fast-cmd "./fast.sh {file}" --verify-cmd "./oracle.sh {file}"
```

## Profiles, MIR inline, and parallel execution

- `--profile <dev|release-size|release-speed>` runs each seed against one mires profile (`js-profile=<name>`).
- `--all-profiles` compares the oracle against `dev`, `release-size`, and `release-speed` on every seed, compiling and running the oracle once per seed.
- `--mir-inline` adds `release-speed` with `JSC_RUST_MIR_INLINE=on` (`-Zinline-mir`).
- `--ci-smoke` runs 30 seeds (3 per family across all 10 families `a..j`) against `dev`, `release-size`, and `release-speed`.
- `--fast-smoke` runs 10 seeds (1 per family) against `dev` and `release-speed` with `--no-shrink`.
- `-j <N>` / `--jobs <N>` runs up to `N` seeds concurrently after sequentially pre-building every required keyed sysroot under the repository integration lock.
- `RCGJS_WITNESS_CHECK=1` is enabled by default so optimizer witness checks run on every fuzzed build.

## Files

| File | Role |
| --- | --- |
| `gen.mjs` | `node gen.mjs <seed> [--family a..j] [--include-large-enums]` writes one deterministic template `#![no_std]` program to stdout. |
| `gen-ast.mjs` | `node gen-ast.mjs <seed> [--mode no_std\|std] [--max-depth N] [--funcs N]` generates a structurally novel random Rust AST/CFG program. |
| `shrink.mjs` | Structural AST/brace-block delta-debugging shrinker with expression/CFG simplification and `--fast-cmd` + `--verify-cmd` opt-diff support. |
| `shim.mjs` | `node shim.mjs <program.wasm>` runs the LLVM `wasm32` build under `WebAssembly.instantiate`, matching `runtime/shim.js` imports. |
| `run.sh` | Orchestrates sysroot pre-building, generation (`template`, `--ast`, `--std-ast`), oracle + multi-profile JS execution, `--verify-passes`, `--flag-matrix`, and shrinking. |

## Template seed families (`gen.mjs`)

When `--family` is omitted in template mode, the family is chosen deterministically by `seed % 10`:

| Family | Coverage |
| --- | --- |
| `a` | **Expanded arithmetic**: all 12 integer widths + `f32`/`f64`, wrapping/checked/saturating/overflowing ops, shifts, rotates, bit ops, casts, `total_cmp`. |
| `b` | **Aggregates & control flow**: structs, nested structs, 6–10 variant enums, nested `Option`/`Result`, arrays, subslices, labeled loops/blocks, closures, `dyn Trait`. |
| `c` | **Destructors & control-flow drops**: `Drop` guards across scopes, early `break`/`continue`/returns, `mem::replace`/`mem::swap`, final required `#[track_caller]` panic abort. |
| `d` | **Heap & collections (`extern crate alloc`)**: `Vec<i32>`, `Vec<u8>`, `Vec<f64>`, non-escaping `Vec<SoaRecord>` (`i32`/`u32`/`f64`/`bool`, triggering `soa_vec`), `String`, `format!`, `Box<Item>`, `Box<[i32]>`, `Box<dyn Eval>`, `Rc<Item>`, `BTreeMap`. |
| `e` | **Aliasing, mutable borrows, interior mutability & statics**: `Cell`, `RefCell`, disjoint `&mut` reborrows, `#[inline(never)]` `&mut` mutations (`abi_flat`), `Copy` isolation, `static`/`const` niche tables. |
| `f` | **JS-engine & representation stress**: JS-reserved field names, `i64`/`u64` struct/loop fields, multi-arm `match`, UTF-8 `&str`/`String` with astral Unicode. |
| `g` | **Stdlib collections, slices, atomics & memory primitives**: `Option::as_slice`, `array::each_ref/each_mut`, `slice::rotate_*`, `VecDeque`, `BinaryHeap`, `LinkedList`, `String::retain`, `AtomicBool`/`AtomicUsize`, `ManuallyDrop`, `MaybeUninit`, `select_unpredictable`. |
| `h` | **Trait objects, `Rc<str>`/`Arc<str>`, POD byte views, `dyn` upcasting & `async` pollers**: supertrait upcasting, `Rc<str>`/`Arc<str>`/`Box<str>`, `#[repr(C)]` byte views, `Ipv6Addr`, `NonZero<char>`, manual `Future` polling with `Waker::noop`, `#[track_caller]` forwarding. |
| `i` | **Phase 5 architectural surfaces**: pointer provenance (`_live_addrs`/`resolve_addr`), flat & nested POD `as_chunks(_mut)`, `align_to(_mut)` & recursive POD wrappers, `#[repr(u8)]` enum views, selective `fat_str`, deep recursive `Box<T>` trees, `BTreeSet` ops, uninhabited `Result<Impossible, E>`. |
| `j` | **Pass-triggering optimizer stress (`extern crate alloc`)**: dedicated non-escaping `Vec<FlatSoa>` (2..8 scalar fields) for `soa_vec`, `NullNiche`/`SentinelNiche`/`IntTag` + negative `#[repr(i32)]` + in-place `Drop` enum overwrites for `enum_repr`, multi-hop `&mut` + mutually recursive `$rN` spill-register calls for `abi_flat`, constant-trip unrolling (2..10) + hot/cold BCE + `u32_demote` + `memchr->indexOf` + `NativeVec::copyWithin` for `loop_opt`, `f64` sign-bit + IEEE `min/max` + slice SROA + Copy-struct swap + dense ASCII LUT + chained `==` -> switch + `i64`/`u64` div/rem fusion + recursive local coalescing for `post_opt`, and region-scoped `fat_str` over duplicate subslices & `BTreeMap<&str, i32>`. |

## Prerequisites

- `scripts/build.sh` — builds the backend library and `jsc-link`.
- The `wasm32-unknown-unknown` target for the pinned nightly (`run.sh` installs it automatically when needed).
- Keyed sysroots for the selected profiles (`run.sh` builds and caches any missing sysroot automatically).
