# Runtime shim and mires-runtime

Read the [root rules](../AGENTS.md) and preserve the [runtime contract](../CONTRACT.md).

- Edit the sources in the [shim manifest](shim/manifest.json) (keep top-level `globalThis.__rt.<name> = ...` bindings for the Rust indexer, and update `define_shim_parts!` in [runtime_shim.rs](../mires-runtime/src/runtime_shim.rs) if adding/renaming a file). Regenerate `runtime/shim.js` with `node scripts/build-shim.mjs` and verify with `node scripts/build-shim.mjs --check`. Never edit the bundle directly.
- Rebuild with `bash scripts/build.sh --locked`. The linker embeds the [shim parts](../mires-runtime/src/runtime_shim.rs) at compile time. Changing helper sizes can alter representation and ABI decisions elsewhere (`mires-link/src/plan/cost.rs`). Keep World-1 synthetic addresses ([02_addrs.js](shim/02_addrs.js)) disjoint from the World-2 linear heap ([13_world2_heap.js](shim/13_world2_heap.js)).
- Keep `ShimHelper` ([effects and arity](../mires-runtime/src/rt_helper.rs)), `PtrProp` ([pointer properties](../mires-jsast/src/ptr.rs)) and `ELIDABLE_TABLES` ([table pruning](../mires-runtime/src/runtime_emit/mod.rs)) consistent with the JS sources.
- Keep aborts (`__rt.js_abort`) distinct from catchable panics (`__rt.js_panic_error`). Verify ES2018 parsing (`bash scripts/es2018-test.sh`) and polluted prototypes (`node oracle/run-adversarial-safe.mjs --polluted-proto`), and run `npm run test:runtime`, `cargo test -p mires-runtime` and the core suite after shim changes.
