# `mires-link` Agent Traps

Read root [`AGENTS.md`](../AGENTS.md) first. This file covers traps specific to whole-program analysis, optimization, and JS lowering in `mires-link/`.

## Pipeline & Invariant Traps

- **Phase & retry rollback completeness:** `link/compile/driver.rs` executes a move-consumed `LaneSession` state machine (`PhaseABuilt -> PhaseB1Planned -> PhaseB2Ready -> PhaseCLowered -> PhaseInstalled`). If Phase C declines after Phase B reshaped ABIs, repr, SoA, or PodFlat, the retry path (`pristine_shells`, `TableUndoLog`) must restore **all** mutated state—including `raw_byte_derefs` and rewritten items.
- **Post-inline analyses vs. pre-inline `LinkItem::refs`:** Post-Phase-O analyses (`analysis/byte_views/`, `analysis/heap/`, `link/compile/fat_region.rs`) walk post-inline `Func`s while `LinkItem::refs` still records pre-inline references. Resolve `CastKind::PointerCoercion` unsize vtables directly from `(from, to)` via `collect_unsize_vtables_with` instead of assuming `item.refs` lists every vtable introduced by inlining.
- **Consume semantics, never JS expression spelling:** Lowering helpers must branch on typed SSA/place/type-table facts—never on the syntactic shape of an emitted `jsast::Expr` (`x.f` vs. a local identifier). Expression fusion (`lower/fuse.rs`) relies on inline expressions meaning the same as named locals; always test both fused and unfused (`Invoke`-bearing) shapes.
- **Use `VerifiedFunc<S>` & witnesses:** Every IR transform runs through `opt/tx.rs` and `Func::verify`. Run tests with `RCGJS_WITNESS_CHECK=1`, and pass `--assert-zero-witness-failures` when modifying `opt/`. Bisect optimizer regressions with `scripts/bisect-pass.mjs` or `RCGJS_JIR_PASSES=...`.

## Lowering & JS-Engine Traps

- **Avoid untyped JS-AST dataflow heuristics:** Most historical Wave 3C miscompiles came from missing WAW, multi-branch alias, `Stmt::Labeled`, or call-clobber invalidation in `lower/js/loop_opt/`, `post_opt/`, and `i64_pair/`. Put new value/range/escape optimizations in `opt/` (typed SSA) with witness coverage.
- **Prototype-safe property writes:** Rust struct fields or map keys can literally be named `"__proto__"`. Emit via `__rt._set_prop` / `Object.defineProperty`, never plain object literal keys, and verify with `--polluted-proto`.
- **ES2018 & multi-engine safety:** Under `js-ecma-target=2018`, emit `BigInt("...")` (never `1n` literals) and avoid post-ES2018 syntax (`scripts/es2018-test.sh`). Keep function-body scoping compatible with both V8 (Node/Deno) and JSC (Bun).
- **Adjacent-form testing:** When fixing a pointer/representation bug, test every adjacent form (slot, scaled, window, prefix, fat slice, `Box`, static, `NullNiche`), not only the reported repro.
