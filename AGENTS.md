# Agent & Engineering Guidelines for `mires`

Read this file first. Keep it small, high-signal, and focused on **non-obvious traps and invariants**—let the Rust type system and code serve as the map.

## Architecture & Hard Boundaries

- **Two-executable split:** `backend/` (`rustc_codegen_mires`, `rustc_private` dylib) encodes MIR into JIR-S binary objects (`mires-object/`); `mires-link/` is a `rustc`-free whole-program linker, SSA optimizer (`mires-jir-ssa/`), structurizer (`structurizer/`), JS AST pipeline (`mires-jsast/`), and emitter.
- **Keep `backend/` and `mires-object/` slim:** Never pull link-time optimizer, JS-AST, or runtime-emitter crates into `backend/` or `mires-object/`. Any change to `backend/` invalidates every cached sysroot.
- **Three Rust build scopes:**
  - Root workspace ([`Cargo.toml`](Cargo.toml)): 15 compiler/linker/CLI/macro/user-facade crates (Rust 2021).
  - Ecosystem sub-workspace ([`ecosystem/Cargo.toml`](ecosystem/Cargo.toml)): `mires-web`, `mires-bindgen`, `mires-react`, `mires-react-macro` (Rust 2021, decoupled from core compiler internals).
  - Sysroot crates (`mires-std/`, `mires-test/`): Rust 2024 (`#[unsafe(no_mangle)]`, `unsafe extern`).
- **Single-source contracts:** All live wire versions (`FORMAT_VERSION`, `JIR_SCHEMA`, `MANIFEST_VERSION`), IR capability tokens, lowering carriers, and runtime registries are indexed in [`CONTRACT.md`](CONTRACT.md) ("Statically Enforced Contracts"). Never hardcode version numbers or duplicate those tables in prose.
- **Subsystem guides (read before editing that area):** [`mires-link/AGENTS.md`](mires-link/AGENTS.md) · [`backend/AGENTS.md`](backend/AGENTS.md) · [`runtime/AGENTS.md`](runtime/AGENTS.md).

## Core Compiler Philosophy

- **Generality over benchmaxxing:** Never add pattern matchers, heuristics, or special cases keyed on benchmark names, application names, third-party crate names, source paths, or symbol substrings. Every pass must follow from general Rust/MIR/SSA semantics, algebraic/dataflow/alias/escape facts, or stdlib lang/diagnostic items.
- **Optimize at the right IR level:** Keep semantic, dataflow, loop, and representation optimizations in typed SSA IR (`mires-jir-ssa/` + `mires-link/src/opt/`), not brittle untyped JS-AST pattern matchers. Reserve JS-AST post-passes for JS-engine-level concerns (local coalescing, giant switch outlining, LUT emission, tiny syntactic peepholes).
- **Fail closed, never silent wrong answers:** A change that turns a compile refusal or runtime abort into a silent wrong result is a critical regression.

## Type-Level Invariants & `mires`-Specific Rust Rules

Prefer idiomatic Rust types that make illegal states unrepresentable—**never** Turing-complete trait gymnastics (no Peano arithmetic, `HList`s, or recursive trait-solver Prolog). Apply the **7 House Patterns**:

1. **Move-consumed phase typestates:** plain structs consuming `self` by value (`LaneSession` phases, `DedupedTable -> DecodedProgram -> ...`) so skipped steps and stale snapshots do not compile.
2. **Unforgeable capability & proof tokens:** private-field newtypes (`VerifiedFunc<S>`, `WitnessedPass`, `BudgetTicket`, `ValidatedManifest`) whose only constructors check the invariant; pin critical invariants with `compile_fail` doctests.
3. **RAII scope & rollback guards:** bind mutations, staging dirs, and transactions to `Drop` guards (`TypeTxn`, `SmiFuncScanner<'a>`, `ActiveKeyedList<'a>`) so `?` early returns cannot leak dirty state.
4. **Algebraic sum types over bool/`Option` bags:** replace correlated flags, inverted `Option`s, magic sentinels, and parallel vectors with exhaustive enums.
5. **Zero-cost representation carriers:** wrap lowered JS expressions in distinct transparent newtypes (`I64PairExpr`/`BigIntExpr`, `HostStrExpr`/`ByteStrExpr`, `SlotExpr`/`RawPtrExpr`/`RefExpr`) instead of raw `jsast::Expr`.
6. **Single-source typed registries:** runtime helpers (`ShimHelper`), pointer record keys (`PtrProp`), host ops (`HostOperation`), and escape policies live in one canonical Rust definition tested 1:1 against `runtime/shim/`.
7. **Distinct index & identity newtypes:** `IndexVec<K, V>`, newtype indices (`ChunkId`, `FuncIdx`, `SelId`, `CaseId`), `NonZero*`/`NonEmpty`, and typed identity keys (`TypeTableKey`, `InternsKey`, `Sha256Hex`).

**Repo-specific Rust traps (each caused real CI or soundness failures):**
- **No raw pointer-keyed maps across drops:** Never key a dedup/rewrite map on `Arc::as_ptr(&arc) as usize` while dropping the old `Arc` before the pass finishes. Linux glibc LIFO tcache immediately reuses the address (ABA bug that never reproduces on macOS). Use `InternsKey`/`TypeTableKey` or pin replaced `Arc`s until lookups complete.
- **Deterministic emission & serialization:** Never iterate `HashMap`/`HashSet` when order can affect JIR, object bytes, `semantic_hash`, or emitted JS; use `BTreeMap`/`BTreeSet`/`IndexVec` and fixed-key `Hash128` (`DefaultHasher` is banned workspace-wide in `clippy.toml`, and `HashMap`/`HashSet` are banned via per-crate `clippy.toml` across all compiler/IR/CFG/AST/runtime/macro/build/ecosystem crates outside `mires-link` and public `mires` interop APIs).
- **Windows CLI portability:** `cargo-mires` and `mires-build` run on `windows-latest` CI. Never hardcode `/` separators in path logic or test assertions—use `Path::join` / `PathBuf::from`.
- **Iterative walks on deep graphs:** Large real crates (`rustfft`, `sqlparser`) blow default stacks on recursive CFG/AST traversals. Use explicit `Worklist<I: Idx>` / stacks.
- **No ambient `thread_local!` state:** Thread explicit plans/configs (`ProgramPlans`, `LoweringConfig`, `LoweringPhase`) instead of thread-locals that leak across retries or threads.
- **Errors vs. panics:** External inputs, malformed objects, and unsupported Rust constructs return `Result`/`Decline`/zombies. Internal compiler invariants should be type-checked or fail loudly with `.expect("invariant: ...")`. Never silently swallow fallible operations with `let _ =`.
- **Safe Rust & lints:** Preserve `unsafe_code = "deny"`, `undocumented_unsafe_blocks = "deny"`, `clippy::allow_attributes = "warn"` (`#[expect(lint, reason = "...")]`, never `#[allow(...)]`), and `clippy -D warnings` in both root and `ecosystem/` workspaces.

## Code Comments & Documentation Minimality

- **Let types and code speak:** Do **not** write per-function doc comments or inline comments that restate *what* the code or type signature already says—comments go stale faster than code.
- **When comments are earned:** (1) non-obvious *why* (soundness subtle cases, JS-engine quirks, workarounds), (2) `// SAFETY:` blocks, and (3) concise module/shared-state (`//!`) headers explaining cross-module ownership or invariants when the types alone cannot.
- **Minimal static docs:** Keep the repo to a handful of enduring docs ([`README.md`](README.md), [`CONTRACT.md`](CONTRACT.md), [`JIR.md`](JIR.md), [`OPTIMIZER.md`](OPTIMIZER.md), and these `AGENTS.md` files). Document **end-state behavior only**—never add "Wave/Round/Stage" design diaries, checklists, or historical status reports.

## Build, Cache & Verification Traps

- **Rebuild compiler:** Always run `bash scripts/build.sh --locked` (never bare `cargo build --release`, which produces mismatched `js-producer` hashes and sysroot keys).
- **`CARGO_INCREMENTAL` trap:** Keep `CARGO_INCREMENTAL` **unset** for sysroot builds, baselines, and comparisons—`-Cincremental` disables rustc MIR inlining, altering emitted JS while sharing the same sysroot cache key.
- **Pre-warm keyed sysroots:** Before running `SKIP_BUILD=1 scripts/test.sh --require-core`, run `target/release/cargo-mires sysroot --profile dev --panic unwind --panic-fmt full --mires-root .` (or `--panic abort` / `--rust-opt-level z`) once per mode.
- **Fast local pre-push gate:** `bash scripts/fast-gate.sh` (diff-aware: runs dual-workspace `fmt`, `clippy -D warnings`, targeted unit tests with `MIRES_WITNESS_CHECK=1`, runtime tests, round2 checks, and fast fuzz smoke). Full workspace check: `bash scripts/check.sh`.
- **Dual-workspace CI check:** Whenever touching shared/macro/ecosystem crates, check both `Cargo.toml` and `--manifest-path ecosystem/Cargo.toml` (`fmt`, `clippy --workspace --all-targets -- -D warnings`, `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps`, `test`).
- **Multi-mode verification:** Default `scripts/test.sh` runs `js-opt=off`; pass `JS_EXTRA_ARGS='js-opt=on'` (and do not assume `.maxbytes` waivers). For compiler/optimizer changes, also probe `release-size`/`release-speed`, `MIRES_RUST_MIR_INLINE=on MIRES_RUST_OPT_LEVEL=z`, `MIRES_PANIC=abort` + `js-ecma-target=2018`, and `MIRES_WITNESS_CHECK=1`.
- **Verify macro output on expansion:** Never verify what a proc macro emits by grepping its source or test inputs—inspect `-Zunpretty=expanded` or MIR.

## Rules & Git Hygiene

- **High bar for `AGENTS.md` edits:** Do not add one-off session notes to `AGENTS.md`. A rule earns a line only if it is **non-obvious**, **repeatedly encountered**, and **concrete**. Propose additions in your final summary/PR rather than making drive-by edits.
- **Never** include `Co-Authored-By:` or "co-authored by..." lines in commit messages.
