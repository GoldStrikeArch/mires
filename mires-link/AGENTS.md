# Linker, SSA and JS lowering

Read the [root rules](../AGENTS.md). Follow `LaneSession` / `run_with_opts` (and `run_thin_lto_lane_with_cgu` for ThinLTO) in the [driver](src/link/compile/driver.rs) for phase order and [pass configuration](src/opt/pass_config.rs) for enabled transformations.

- Use the current IR. After inlining, `LinkItem::refs` can miss newly introduced vtables. Resolve unsize coercions from their source and target types via `collect_unsize_vtables_with`. Refresh affected analyses before planning.
- Validate changed IR through [`VerifiedFunc`](../mires-jir-ssa/src/repr/mod.rs). Report mutations accurately. Check witnesses (`WitnessedPass`) before renumbering the blocks or values they reference.
- An optional rewrite may roll back. A representation or ABI retry (`pristine_shells`, `TableUndoLog`) must restore every affected caller, callee, constant, intern table and analysis together. Exercise a forced decline against the corresponding unspecialized plan. A final lowering refusal for an offered item is a link error.
- Lower from typed SSA/place/type-table facts — never branch on `jsast::Expr` spelling (`x.f` vs local ident), because [expression fusion](src/lower/fuse.rs) relies on inline expressions meaning the same as named locals. Test both fused and unfused (`Invoke`) shapes and every adjacent pointer form (slot, scaled, window, prefix, fat slice, `Box`, static, `NullNiche`). Account for spill and scratch values clobbered by calls and control-flow joins.
- Emit arbitrary property names such as `__proto__` via `__rt._set_prop` / `Object.defineProperty` (never plain object literal keys) and verify with `node oracle/run-adversarial-safe.mjs --polluted-proto`. Under `js-ecma-target=2018`, emit `BigInt("...")` (never `1n` literals) and run `bash scripts/es2018-test.sh`. Check both V8 (Node/Deno) and JavaScriptCore (Bun) when changing emission.
- When changing ThinLTO partition cache layouts or daemon IPC, bump the corresponding schema version in [partition/cache.rs](src/link/partition/cache.rs) or [daemon.rs](src/daemon.rs).

## Checking a transformation

`scripts/test.sh` defaults to unoptimized output and replaying witnesses. For optimized checks use `MIRES_WITNESS_STRICT=1 JS_EXTRA_ARGS='js-opt=on' bash scripts/test.sh --require-core`. Strict mode fails the link on witness failures except during deliberate fault injection. Replay disables `fast_dev`, so also check shipped behavior with [the metamorphic suite](../scripts/metamorphic-test.sh) (`--shipped`).

Follow [CI](../.github/workflows/ci.yml) for release-size, release-speed, MIR inlining with `MIRES_RUST_MIR_INLINE=on MIRES_RUST_OPT_LEVEL=z` and abort with ES2018. Use `js-opt-report=PATH` to confirm the rewrite ran. [Bisect pass groups](../scripts/bisect-pass.mjs) with `--passes` or select SSA passes with `MIRES_JIR_PASSES`.
