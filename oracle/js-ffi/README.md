# Mires JS ↔ Rust FFI, Multi-Chunk ESM & Multi-Engine Differential Suite

Self-contained differential test suite verifying the full Mires JS/TS boundary contract across:

- **Native Rust reference oracle** (`native-oracle`) running the exact same pure-Rust `ffi_core` and `ffi_chunks` logic on the host
- **All 3 Mires optimization profiles**: `dev`, `release-balanced`, and `release-speed` (with `RCGJS_WITNESS_CHECK=1` by default)
- **All installed JS engines**: Node (V8), Bun (JavaScriptCore), and Deno (V8)
- **Strict TypeScript `.d.mts` verification**: `tsc --strict --noUncheckedIndexedAccess --module nodenext --moduleResolution nodenext --noEmit` covering both positive usage (`ts-tests/positive.mts`) and `@ts-expect-error` negative checks (`ts-tests/negative.mts`)

## Structure

- `ffi-core/` — Comprehensive `#[js_export]` crate covering structs/enums/renaming, ES6 classes + `Drop`/`Symbol.dispose`, `#[js_opaque]` + `HostHandle`, `JsFn` callbacks + 3-frame LIFO exception unwinding & Rust `panic!` across FFI, sized `Box<T>` & deep cyclic recursive ADTs (depth 27 via `MarshalPool`), numeric/BigInt/float/Unicode/collection marshaling (`HashMap`, `BTreeMap`, `HashSet`/`BTreeSet` ↔ JS `Set<T>`, `Uint8Array`), and `async`/`Promise` interop with concurrent tasks and drop guards across `.await`.
- `ffi-chunks/` — Multi-chunk ESM crate (`alpha`, `beta`, `counter_widget`, `worker_rpc`) with shared live Rust state, chunked ES6 class, async procedure, per-chunk `.d.mts` isolation, and `--npm` `package.json` `"exports"` subpath resolution.
- `native-oracle/` — Host binary emitting canonical JSON digests for differential parity assertions.
- `harness/run-engine.mjs` — Engine-agnostic ESM test runner executed identically by Node, Bun, and Deno.
- `ts-tests/` — Strict TypeScript positive and `@ts-expect-error` negative `.d.mts` tests.

## Running

```bash
# Fast PR CI tier (dev + release-balanced, auto-detected engines, tsc)
node oracle/run-js-ffi.mjs --tier fast

# Full matrix (dev + release-balanced + release-speed, all 3 engines required, tsc required)
node oracle/run-js-ffi.mjs --tier full --engines node,bun,deno --require-tsc
```

Outputs are written to `build/oracle/js-ffi-receipt.json` and `build/oracle/js-ffi-scorecard.md`. All temporary build artifacts live under `target/oracle-work/js-ffi/`.
