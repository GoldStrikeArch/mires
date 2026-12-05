# Agent & Engineering Guidelines for `mires`

## Core Compiler Philosophy: Generality Over Benchmaxxing
- **Never "benchmaxx"**: Do not add pattern matchers, heuristics, special cases, or hard-coded rewrites tailored to specific benchmark workloads, application names, third-party crate names (e.g., `yaml_rust2`, `hashlink`, `indexmap`, `big-js`, `earcut`, `minisearch`, `d3-hierarchy`), source paths, or symbol-name substrings.
- **Optimize via general compiler principles**: Every optimization must follow from general Rust/MIR/SSA semantics, algebraic properties, dataflow/range/alias/escape facts, or language-level stdlib/lang-item/diagnostic-item identities — so it works uniformly across all Rust programs, not just known benchmarks.
- **Optimize at the right IR level**: Keep typed semantic/dataflow/loop/representation optimizations in typed SSA IR (JIR-R / JS-LIR), not as brittle pattern-matching passes over untyped JavaScript ASTs. Reserve JS-AST post-passes strictly for JS-engine-level concerns (local slot coalescing, giant switch outlining, LUT emission, and tiny syntactic peepholes).

## Type-Level Invariants & Lean Rust Design
- **Make illegal states unrepresentable**: Prefer sum types, phase-consumed structs, `IndexVec`/newtype indices, `NonZero*`/`NonEmpty` wrappers, and exhaustive enums over boolean bags, parallel vectors, sentinel integers, `Option` matrices, and stringly-typed runtime checks.
- **Single source of truth**: Runtime helper names/effects (`RtHelper`), host intrinsics (`HostIntrinsic`), type escape facts, and intercepted-op policies must each live in one canonical typed definition — never duplicated across passes or allowlists.
- **Keep crate boundaries acyclic and minimal**: Keep wire schemas slim and decoupled from link-time optimizers/emitters so edits to linker or optimizer code do not invalidate `backend` / sysroot caches. Keep framework/ecosystem crates (`mires-web`, `mires-bindgen`, `mires-react*`) cleanly decoupled from core compiler internals.
- **Safe Rust only**: Preserve `unsafe_code = "deny"` and `clippy -D warnings` workspace-wide.

## Git Hygiene
- Never use `Co-Authored-By:` or "co-authored by..." lines in commit messages.
