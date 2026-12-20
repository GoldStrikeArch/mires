# Working on mires

Read the relevant guide before editing [the backend or wire schema](backend/AGENTS.md),
[the linker, SSA or JS AST](mires-link/AGENTS.md), or [the shim or runtime crate](runtime/AGENTS.md).

## Compiler boundaries

- **Never benchmaxx.** Derive optimizations from general Rust, MIR or SSA semantics, algebraic, dataflow, alias or escape facts, or standard-library lang/diagnostic items. Never match benchmark, application or third-party crate names, source paths or symbol substrings.
- Keep semantic, dataflow, loop and representation optimizations in typed SSA. Reserve JS AST post-passes for engine concerns such as local coalescing, switch outlining, lookup tables and tiny syntactic peepholes.
- Only `backend/` needs rustc internals. It encodes monomorphized MIR into JIR-S (`mires-object/`). Keep the backend and wire schema independent of the linker, SSA optimizer, JS AST and runtime emitter.
- Three Rust build scopes: root [workspace](Cargo.toml) (compiler/linker/CLI/macros/facade, Rust 2021), [ecosystem](ecosystem/Cargo.toml) (public-API web/React/bindgen crates, Rust 2021), and sysroot crates ([mires-std](mires-std/Cargo.toml), [mires-test](mires-test/Cargo.toml) — Rust 2024, `#[unsafe(no_mangle)]` / `unsafe extern`, excluded from both workspaces; upstream `core`/`alloc` are also patched via [patches/](patches/)).
- Fail closed. Preserve observable Rust behavior, including drops, aliasing, unwinding and aborts. Safe compiler code and valid IR alone cannot establish that a rewrite is sound.

## Rust invariants

- Model valid states with exhaustive enums, `IndexVec` and typed IDs, `NonEmpty`/`NonZero*`, `Sha256Hex` and distinct lowering carriers (`I64PairExpr`, `HostStrExpr`, `SlotExpr`, etc.). Avoid correlated flags, parallel vectors, sentinels and recursive trait machinery.
- Consume phase state by value (`LaneSession`, `DedupedTable`). Invalidate analyses after mutation. Guard proof and capability tokens with private checked constructors (`VerifiedFunc<S>`, `ValidatedManifest`, `ValidatedPhysicalSummary`, `WitnessedPass`) and pin public invariants with `compile_fail` doctests. A recording scope alone proves nothing about the result.
- Use RAII `Drop` guards (`TypeTxn`, `TableUndoLog`) for rollback and early returns. Pass plans and options explicitly so `thread_local!` state cannot leak across retries.
- Give runtime helpers (`ShimHelper`), pointer keys (`PtrProp`), host operations (`HostOperation`) and escape policies one typed definition each. Check agreement with external consumers at the boundary.
- Never key maps on `Arc::as_ptr(&arc) as usize` across drops: Linux glibc LIFO tcache immediately reuses freed addresses (an ABA bug that never reproduces on macOS). Use `InternsKey`/`TypeTableKey` and retain replaced `Arc`s through the last lookup.
- Keep observable ordering and persisted hashes deterministic (`BTreeMap`/`BTreeSet`, fixed-key `Hash128`; `DefaultHasher` is banned in `clippy.toml`). Follow workspace/crate Clippy policies, use iterative worklists for deep graphs, and use `Path::join`/`PathBuf` in `cargo-mires`/`mires-build` (`windows-latest` CI fails on hardcoded `/`).
- Report malformed or unsupported inputs through diagnostics, `Result`, declines or reachable zombies. Fail loudly on broken internal invariants. Never discard errors with `let _ =`.
- Preserve safe Rust, `unsafe_code = "deny"` and documented safety boundaries. Use `#[expect(..., reason = "...")]` for justified exceptions (only use `#[allow(..., reason = "...")]` when `cfg`-conditional lints prevent `#[expect]`).

## Verification

- Rebuild with `bash scripts/build.sh --locked`. The backend dylib digest keys every sysroot. Leave `CARGO_INCREMENTAL` unset for sysroots and comparisons because it can change MIR inlining without changing the cache key.
- To pre-warm the default core suite, run `target/release/cargo-mires sysroot --profile dev --panic unwind --panic-fmt full --mires-root .`. Match the suite’s panic and optimization settings when changing modes.
- Use `bash scripts/fast-gate.sh` for targeted feedback and `bash scripts/check.sh` for the root workspace and fixture corpus. For shared, macro or ecosystem changes, run formatting, Clippy with `-D warnings`, rustdoc with warnings denied and tests in **both** [root](Cargo.toml) and [ecosystem](ecosystem/Cargo.toml) workspaces. Follow [CI](.github/workflows/ci.yml) for exact commands and modes.
- Check macro output in expanded Rust or MIR. For compiler fixes, prove the affected path ran and compare observable results.

## Maintenance

Keep [user guidance](README.md) and [runtime semantics](CONTRACT.md) concise. Leave version numbers, registries and pipeline order in code. Comments should explain soundness, safety, workarounds or ownership across modules. Omit implementation diaries and restatements of signatures.
Only propose non-obvious, recurring, actionable guide changes. Never include `Co-Authored-By:` or “co-authored by” in commit messages.
