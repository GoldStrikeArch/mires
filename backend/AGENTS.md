# `backend` & Wire Schema Agent Traps

Read root [`AGENTS.md`](../AGENTS.md) first. This file covers traps specific to `backend/` (`rustc_codegen_mires`) and the shared wire schema in `mires-object/`.

## Sysroot Cache & Crate Boundary Traps

- **Backend edits invalidate every sysroot:** `mires-config/src/sysroot.rs` hashes the built `rustc_codegen_mires` dylib (`-Cllvm-args=js-producer=<sha256>`). Never move link-time optimization, JS-AST, or runtime-emitter logic into `backend/` or `mires-object/`.
- **Pinned nightly & targets:** `backend/` uses `#![feature(rustc_private)]` against the exact nightly in [`rust-toolchain.toml`](../rust-toolchain.toml) and compiles target crates for [`targets/mires32-unwind.json`](../targets/mires32-unwind.json) (32-bit `usize`/pointers, `-Cpanic=unwind`) or `wasm32-unknown-unknown` (`-Cpanic=abort`).
- **Rebuild via script:** Always rebuild with `bash scripts/build.sh --locked` (with `CARGO_INCREMENTAL` unset for reproducible sysroots).

## Wire Schema & Encoding Traps

- **Positional `postcard` versioning:** `mires-object` serializes JIR-S, objects, manifests, and physical summaries with positional `postcard`. Any added/reordered/changed struct field or enum variant requires bumping the corresponding constant (`JIR_SCHEMA`, `FORMAT_VERSION`, `MANIFEST_VERSION`, `PHYSICAL_SUMMARY_FORMAT`), syncing [`CONTRACT.md`](../CONTRACT.md) (checked by `mires-object` unit tests), and rebuilding sysroots.
- **Semantic purity (`Body: Eq`):** Never put source spans, file paths, or diagnostic strings inside `mires-object/src/jir/{semantic,types}.rs`. Diagnostic metadata belongs exclusively in `OriginTable` so `semantic_hash` and `NormalizedBody` stay crate/CGU-independent.
- **Single-source FFI classification:** `TypeMeta::boundary_kind` is classified once from `TyCtxt` in `backend/src/jir/classify.rs` and consumed identically by `.d.mts` synthesis (`backend/src/dts.rs`) and link-time marshaling (`mires-link/src/lower/js/export_boundary/`). Never duplicate type classification logic in `dts.rs` or `mires-link`.
- **RAII encoding & unwind checks:** Guard `TypeTable` encoding mutations with `TypeTxn` so declined/partial items roll back cleanly. Keep `backend/src/unwind_check.rs` instantiating generic `data.inlined` callees when checking non-unwinding foreign ABIs (`scripts/unwind-mode-test.sh`).
