# Agent & Engineering Guidelines for `mires`

## Core Compiler Philosophy: Generality Over Benchmaxxing
- **Never "benchmaxx"**: Do not add pattern matchers, heuristics, special cases, or hard-coded rewrites tailored to specific benchmark workloads, application names, third-party crate names (e.g., `yaml_rust2`, `hashlink`, `indexmap`, `big-js`, `earcut`, `minisearch`, `d3-hierarchy`), source paths, or symbol-name substrings.
- **Optimize via general compiler principles**: Every optimization must follow from general Rust/MIR/SSA semantics, algebraic properties, dataflow/range/alias/escape facts, or language-level stdlib/lang-item/diagnostic-item identities — so it works uniformly across all Rust programs, not just known benchmarks.
- **Optimize at the right IR level**: Keep typed semantic/dataflow/loop/representation optimizations in typed SSA IR (JIR-R / JS-LIR), not as brittle pattern-matching passes over untyped JavaScript ASTs. Reserve JS-AST post-passes strictly for JS-engine-level concerns (local slot coalescing, giant switch outlining, LUT emission, and tiny syntactic peepholes).

## Type-Level Invariants & Lean Rust Design
- **Make illegal states unrepresentable** using idiomatic Rust — **never** Turing-complete trait gymnastics (no Peano arithmetic, `HList` pipelines, or recursive trait-solver Prolog). Apply these **7 House Patterns** across all crates:
  1. **Move-consumed phase typestates**: model ordered multi-step pipelines as plain structs consuming `self` by value (`PhaseA -> PhaseB -> PhaseC`) so skipped steps, stale snapshots, and double-application are compile errors.
  2. **Unforgeable capability & proof tokens**: wrap validated/verified IR, manifests, and budget/rewrite proofs in private-field newtypes (`VerifiedFunc<S>`, `WitnessedPass`, `BudgetTicket`, `ValidatedManifest`) whose only constructors perform the check; add `compile_fail` doctests for critical invariants.
  3. **RAII scope & rollback guards**: tie mutations, temporary files, staged directories, double-buffered caches, and per-function scanners to scoped guards (`TypeTxn`, `SmiFuncScanner<'a>`, `ActiveKeyedList<'a>`, `TempFileGuard`) so `?` early returns cannot leak dirty state.
  4. **Algebraic sum types over boolean/`Option` matrices**: replace correlated `bool`/`Option` bags, inverted `Option`s, sentinel integers, and parallel vectors with exhaustive enums (`EffectsState`, `ReprState`, `TrackedSet<T>`, `LinkJir`, `LayoutShape`).
  5. **Zero-cost representation carriers**: wrap lowered JS expressions and cross-boundary values in distinct transparent newtypes (`I64PairExpr`/`BigIntExpr`, `HostStrExpr`/`ByteStrExpr`, `SlotExpr`/`RawPtrExpr`/`RefExpr`, `SsrHtml`) instead of passing raw `jsast::Expr` or `JsValue`.
  6. **Single-source typed registries**: runtime helper names/effects/arities (`ShimHelper`/`RtHelper`), pointer record tags (`PtrProp`), host intrinsics (`HostIntrinsic`), type escape facts, and intercepted-op policies must each live in one canonical typed definition verified by tests against `runtime/shim.js` — never duplicated across passes or string allowlists.
  7. **Distinct index & identity newtypes**: use `IndexVec<K, V>`, newtype indices (`ChunkId`/`ChunkOwner`, `FuncIdx`/`VtableSlot`/`ThrowNodeIdx`, `SelId`/`CaseId`), `NonZero*`/`NonEmpty` wrappers, and typed identity keys (`TypeTableKey`, `UniverseKey`, `Sha256Hex`) instead of raw `usize`/`u32`/pointer casts or magic sentinels.
- **Keep crate boundaries acyclic and minimal**: Keep wire schemas slim and decoupled from link-time optimizers/emitters so edits to linker or optimizer code do not invalidate `backend` / sysroot caches. Keep framework/ecosystem crates (`mires-web`, `mires-bindgen`, `mires-react*`) cleanly decoupled from core compiler internals.
- **Safe Rust only**: Preserve `unsafe_code = "deny"` and `clippy -D warnings` workspace-wide.

## Git Hygiene
- Never use `Co-Authored-By:` or "co-authored by..." lines in commit messages.
