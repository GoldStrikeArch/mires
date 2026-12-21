# Backend and wire schema

Read the [root rules](../AGENTS.md) for build and cache requirements. This guide also covers `mires-object`.

- `backend/` uses `#![feature(rustc_private)]` against the pinned nightly in [rust-toolchain.toml](../rust-toolchain.toml) and targets [mires32-unwind.json](../targets/mires32-unwind.json) (`-Cpanic=unwind`) or `wasm32-unknown-unknown` (`-Cpanic=abort`). Sysroot builds also patch upstream `core`/`alloc` via [patches/](../patches/) (including diagnostic items recognized during classification).
- Postcard uses positional fields and variant indices. Append variants to preserve existing indices. For wire changes bump the affected constant (`FORMAT_VERSION`, `JIR_SCHEMA`, `PHYSICAL_SUMMARY_FORMAT`, `THIN_SUMMARY_FORMAT`, `MANIFEST_VERSION`, `ARTIFACT_SCHEMA`), rebuild the producer and regenerate incompatible artifacts. Follow the [object reader](../mires-object/src/object.rs), [JIR schema](../mires-object/src/jir/mod.rs), [summary formats](../mires-object/src/jir/summary/), [manifest](../mires-object/src/manifest.rs) and [artifact schema](../mires-object/src/artifact.rs).
- Keep diagnostic spans and names in `OriginTable` so `Body: Eq` and `semantic_hash` stay CGU-independent. A `#[track_caller]` location visible to Rust is semantic. Intern IDs are local to their table, so compare [normalized bodies](../mires-object/src/jir/summary/normalize.rs) across codegen units. Keep positional origins with the selected body.
- [Classify FFI boundaries](src/jir/classify/known.rs) once while `TyCtxt` is available. TypeScript declarations and JS marshaling must consume that same classification.
- Use `TypeTxn` to roll back partial encodings. When checking unwinding across foreign ABIs in [unwind_check.rs](src/unwind_check.rs), instantiate generic inlined callees before judging whether they can unwind, and verify with `bash scripts/unwind-mode-test.sh`.

To inspect [duplicate resolution](../mires-object/src/jir/summary/merge.rs), pass `-Cllvm-args=js-jir-dump-conflicts=PATH` or run `cargo run -p mires-jir-ssa --example jir-conflicts -- <objects-or-rlibs>...`.
