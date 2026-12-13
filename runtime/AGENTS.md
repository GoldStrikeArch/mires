# `runtime` & `mires-runtime` Agent Traps

Read root [`AGENTS.md`](../AGENTS.md) first. This file covers traps specific to `runtime/shim/` and `mires-runtime/`.

## Single-Source Modular Shim Workflow

- **Never edit `runtime/shim.js` directly:** Author all runtime changes in `runtime/shim/00_core.js`..`12_table_decoders.js` (ordered by `runtime/shim/manifest.json`), then run:
  ```sh
  node scripts/build-shim.mjs
  ```
  `node scripts/build-shim.mjs --check` and `mires-runtime/src/runtime_shim.rs` enforce byte-for-byte identity between `runtime/shim/*.js`, `manifest.json`, and `runtime/shim.js`.
- **Always rebuild `mires-link` after any shim edit:** `mires-runtime` embeds `runtime/shim/*.js` at compile time via `include_str!`. An un-rebuilt `mires-link` silently links the old shim.
- **Cost-model side effect:** `mires-link/src/plan/cost.rs` scores helper sizes against the embedded shim text, so unrelated shim edits can flip flat-ABI or representation decisions in downstream programs. Check diffs and run runtime + core suites after shim changes.

## Lockstep Registries & Safety

- **Update typed registries in lockstep:** Adding/renaming helpers, `$`-prefixed pointer record keys, or prunable internal tables requires updating `ShimHelper` (`mires-runtime/src/rt_helper.rs`), `PtrProp` (`mires-jsast/src/ptr.rs`), and `ELIDABLE_TABLES` / `TableKeepRule` (`mires-runtime/src/runtime_emit/mod.rs`). `cargo test -p mires-runtime` enforces 1:1 parity.
- **ES2018 & polluted-prototype hardening:** Shim code must parse under ES2018 (`scripts/es2018-test.sh`), avoid leaking `Object.prototype` properties into record/table lookups (test with `node oracle/run-adversarial-safe.mjs --polluted-proto`), and preserve fail-closed aborts (`__rt.js_abort`) vs. catchable panics (`__rt.js_panic_error`).
- **Quick verification:** `npm run test:runtime` and `cargo test -p mires-runtime`.
