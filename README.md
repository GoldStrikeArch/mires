# mires

`mires` compiles ordinary Rust crates — including `std` (`HashMap`, `Vec`, `String`, `Result`) and React 19 components — directly to native JavaScript ES modules, TypeScript `.d.mts` declarations, source maps, and npm packages with **no WebAssembly runtime and no linear memory heap**.

Your project stays on **stable Rust** (`cargo check` and `cargo test` work natively), while `cargo mires` isolates the pinned nightly toolchain used to drive the `rustc_codegen_mires` backend and `mires-link` whole-program optimizer.

## Install & 60-Second Quickstart

Install `cargo-mires` (prebuilt binaries for macOS arm64/x64, Linux x64/arm64, Windows x64) — the installer automatically runs `cargo mires setup` to fetch the prebuilt compiler toolchain and sysroots:

```sh
# macOS / Linux (installs cargo-mires + prebuilt compiler toolchain)
curl -fsSL https://github.com/GoldStrikeArch/mires/releases/latest/download/install.sh | sh
```

<details>
<summary>Other install methods (Windows PowerShell, cargo-binstall, Homebrew, from source)</summary>

```powershell
# Windows (PowerShell 5.1 / 7+)
irm https://github.com/GoldStrikeArch/mires/releases/latest/download/install.ps1 | iex
```

```sh
# cargo-binstall (then run `cargo mires setup`)
cargo binstall cargo-mires && cargo mires setup

# Homebrew (macOS / Linux)
curl -fsSLO https://github.com/GoldStrikeArch/mires/releases/latest/download/cargo-mires.rb && brew install --formula ./cargo-mires.rb && cargo mires setup

# From a local checkout
cargo install --path cargo-mires --locked
```

</details>

Verify your setup and add Mires to an existing project or spin up a fresh one:

```sh
cargo mires doctor

# Existing Rust crate or React + Vite app (incremental adoption)
cargo mires add --react --vite --dry-run   # preview Cargo.toml, package.json & vite.config.* edits
cargo mires add --react --vite             # apply atomically, then `npm install && cargo mires types`

# New Rust library -> typed ES module + npm package
cargo mires new my-lib
cd my-lib && cargo test && cargo mires test --diff && cargo mires build --release --npm

# New Rust + React 19 + TypeScript + Vite app (client-only by default; pass `--ssr` for SSR chunk demo)
cargo mires new my-app --template vite-react
cd my-app && npm install && npm run dev
```

Other greenfield templates: `--template nextjs` (Next.js App Router + Turbopack/Webpack), `--template esbuild`, and `--template fullstack` (3-crate Rust workspace: shared domain + JS client + native server). Manage installed toolchains anytime with `cargo mires setup`, `cargo mires toolchain list`, and `cargo mires toolchain clean`.

---

## Core Workflows

### 1. Turn an Existing Rust Library into an npm Package

Add Mires to any existing Rust crate without switching off stable Rust, adding `#![no_std]`, or deriving `serde`:

```sh
cd your-rust-crate
cargo mires add                 # updates Cargo.toml safely (use --dry-run to preview)
cargo mires doctor --project    # audits exports & flags reachable unsupported std::fs/net/thread calls
```

Annotate the functions and types you want to expose — structs, enums, `Vec`, `String`, `Option`, `Result`, and callbacks marshal automatically into idiomatic JS with strict `.d.mts` typings:

```rust
use mires::prelude::*;

#[js_export]
pub struct Greeting {
    pub message: String,
    pub length: usize,
}

#[js_export]
pub fn greet(name: &str) -> Result<Greeting, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("name must not be empty".to_owned());
    }
    let message = format!("Hello, {trimmed}!");
    Ok(Greeting { length: message.chars().count(), message })
}

#[js_export]
pub fn map_names(names: Vec<String>, format_name: JsCallback<(String,), String>) -> Vec<String> {
    names.into_iter().map(|n| format_name.call((n,))).collect()
}
```

Test natively and differentially in Node, then emit a publish-ready npm package:

```sh
cargo test                        # native stable Rust tests
cargo mires test --diff           # compiles tests to JS in Node and checks parity vs native rustc
cargo mires build --release --npm # emits target/mires/<crate>.mjs, .d.mts, README.md, package.json
```

`--npm` writes a ready-to-publish ES module package in `target/mires/` (no Wasm bootstrap, source maps on by default with redacted paths unless `--no-source-map` is passed, `exports` with `types`/`import`/`default`, `@throws {Error}` JSDoc for `Result`, and `peerDependencies` inferred from local `package.json` / external npm imports, overrideable via `[package.metadata.mires.npm]`). Runtime boundary input validation stays enabled by default in both dev and release builds (`#[js_export(unchecked)]` or `--no-boundary-checks` opts out).

### 2. Use Rust React 19 Components inside an Existing React App

Adopt Mires incrementally — one component at a time — inside an existing Vite, Webpack, Rollup, esbuild, Bun, or Next.js app:

```sh
cd your-react-app
cargo init --lib                  # skip if this repo already has a Cargo.toml
cargo mires add --react --vite    # wires Cargo.toml, package.json (unplugin-mires), and vite.config.*
npm install && cargo mires types  # installs unplugin-mires and writes src/mires-env.d.ts for tsc / VS Code
```

Export React 19 components from Rust using React's real JSX runtime, hooks, `Style`, `Callback<T>`, and `children`:

```rust
use mires::prelude::*;
use mires_react::prelude::*;

#[component(export)]
pub fn GreetingCard(
    title: String,
    subtitle: Option<String>,
    on_select: Callback<String>,
    children: ReactNode,
) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let heading = title.clone();

    rsx! {
        <section class="card" style={Style::new().set("padding", "1.25rem")}>
            <h2>{&title}</h2>
            if let Some(sub) = subtitle {
                <p>{sub}</p>
            }
            <div>{children}</div>
            <button on_click={move |_| set_count.update(|n| *n + 1)}>
                {format!("Clicked {} times", count.get())}
            </button>
            <button on_click={move |_| on_select.emit(heading.clone())}>"Select"</button>
        </section>
    }
}
```

Import it in TSX like any TypeScript component, with end-to-end prop type-checking and React Fast Refresh HMR (state preserved across Rust edits):

```tsx
import { GreetingCard } from "virtual:mires";

export function App() {
  return (
    <GreetingCard
      title="Hello from Rust + React 19"
      onSelect={(selected) => console.log("Selected:", selected)}
    >
      <p>Type-checked end-to-end from Rust to TSX.</p>
    </GreetingCard>
  );
}
```

You can also **compose existing npm React libraries inside Rust `rsx!`** — generate typed bindings from any package's `.d.ts` files (`cargo mires bindgen @radix-ui/react-dialog --react --strict -o src/dialog.rs`) or declare them inline:

```rust
use mires_react::prelude::*;

mires_react::extern_components! {
    module = "@mui/material";

    #[js(name = "Button")]
    pub fn MuiButton(
        variant: Option<&str>,
        disabled: Option<bool>,
        on_click: Option<Callback<MouseEvent>>,
        children: ReactNode,
    );
}

#[component]
pub fn Toolbar(on_save: Callback<()>) -> Element {
    rsx! {
        <MuiButton variant="contained" on_click={move |_| on_save.emit(())}>
            "Save"
        </MuiButton>
    }
}
```

### 3. Port an Existing JavaScript / TypeScript Module to Rust

Because `mires` emits plain ES modules with zero async initialization, you can replace a hot or bug-prone JS/TS module with Rust while keeping its exact caller contract and existing JS test suite:

1. **Create a side-by-side Mires crate** (or drop one into your repo):
   ```sh
   cargo mires new my-parser
   ```
2. **Match the original JS API shape** with `#[js_export]` (camelCase by default, plain structs/enums, `Vec<u8>`/`&[u8]` → `Uint8Array`, `HashMap`/`Result`, and `JsCallback` for JS hooks; use `name = "..."` or `rename_all = "none"` to override):
   ```rust
   use mires::prelude::*;

   #[js_export]
   pub struct ParseResult {
       pub tokens: Vec<String>,
       pub line_count: usize,
   }

   #[js_export]
   pub fn parse_document(input: &str) -> Result<ParseResult, String> {
       if input.is_empty() {
           return Err("empty document".to_owned());
       }
       let tokens = input.split_whitespace().map(str::to_owned).collect();
       Ok(ParseResult { tokens, line_count: input.lines().count() })
   }
   ```
3. **Call back into existing JS/npm/browser APIs where needed** with `cargo mires bindgen <pkg> -o src/bindings.rs`, `js_bindings!`, or `mires-web` (`Document`, `Window`, `fetch`, timers).
4. **Verify parity and swap the import:**
   ```sh
   cargo mires test --diff             # prove Rust unit tests match native rustc in Node
   cargo mires build --release --npm   # produces target/mires/my_parser.mjs + my_parser.d.mts
   ```
   Point your existing JS/TS tests (Vitest, Jest, Node test runner) at `./target/mires/my_parser.mjs` — or import directly from `"virtual:mires"` via [`unplugin-mires`](packages/unplugin-mires/README.md) — with no Wasm loader or wrapper glue to rewrite.

### 4. Share Rust Logic Across a Native Server & Browser Client (`mires-build`)

Keep your shared domain crate completely free of Mires dependencies, and let a stable `build.rs` compile your thin client crate automatically:

```rust
// server/build.rs (runs on stable Rust)
fn main() {
    // Prevent recursion when cargo-mires compiles the current crate for JS (`cfg(mires)`).
    if mires_build::is_target_build() {
        return;
    }

    mires_build::Crate::new("../client")
        .if_toolchain_available()
        .cfg("my_client")
        .emit_rust_module("client_assets.rs")
        .build()
        .expect("compile client crate to JS");
}
```

Include the generated zero-dependency assets module (`ENTRY_NAME`, `ENTRY_JS`, `ENTRY_SHA256`, `SOURCE_MAP`, `CHUNKS`, `FILES`, `MANIFEST_JSON`) in your server crate:

```rust
#[cfg(not(mires))]
mod client_assets {
    include!(concat!(env!("OUT_DIR"), "/client_assets.rs"));
}
```

`mires-build` automatically emits `cargo::rustc-check-cfg=cfg(mires)`, watches every transitive workspace/path dependency via `cargo:rerun-if-changed`, and supports `MIRES_SKIP_BUILD=1` (and `.if_toolchain_available()`) so `cargo check`, `cargo test`, and `rust-analyzer` keep working on machines without the Mires toolchain installed.

### Runnable Examples
- [`examples/vite-react-app/`](examples/vite-react-app/) — React 19 + Vite application with Rust `#[component]`/`rsx!`, SSR, and Fast Refresh HMR.
- [`examples/react-npm-interop/`](examples/react-npm-interop/) — bidirectional React 19 + npm UI showcase composing real `lucide-react` and `@radix-ui/react-dialog` bindings (`cargo mires bindgen --react`) inside an exported Rust `#[component(export)]` modal rendered in TSX.
- [`examples/fullstack-workspace/`](examples/fullstack-workspace/) — 3-crate Cargo workspace (`shared`, `client`, `server`) sharing plain Rust domain types and `std::collections::HashMap` logic across native Rust and compiled ES modules.
- [`examples/npm-markdown/`](examples/npm-markdown/) — standalone Rust-to-npm Markdown library with zero-macro `#[js_export]` marshaling, TypeScript `.d.mts` declarations, and generated `package.json`.
- [`examples/standalone-consumer/`](examples/standalone-consumer/) — single-file `.rs` compilation driven by `mires_build::SingleFile`.

## JavaScript & Ecosystem Crates

- **`mires`** — typed host value wrappers (`JsValue`, `JsString`, `JsArray`, `JsUint8Array`, `JsUint8ClampedArray`, `JsFloat32Array`, `JsFloat64Array`, `JsInt32Array`, `JsUint32Array`, `JsUint16Array`, `JsArrayBuffer`, `JsDataView`), host-backed `HashMap`/`HashSet` over JS `Map`/`Set`, boundary-marshaled `JsCallback` and zero-copy `JsFn`, `Future` ↔ `Promise` interop, `#[js_export]`, `#[js_opaque]`, `#[js_interface]`, `js_bindings!`, and inline `js!{}`.
- **`mires-react`** — React 19 `#[component]` (including generic internal components and opt-in `#[component(export, island)]` / `features = ["direct-dom"]` Direct-DOM islands), `rsx!` (inline `match`, string interpolation, `classes!`), `extern_components!` (generics, `#[props(html/svg)]` mixins, `data-*`/`aria-*`), hooks (`use_state`, `use_memo`, `use_ref`, `use_effect`, `use_layout_effect`, `use_callback`, `use_reducer`, `use_transition`, `use_deferred_value`, `use_sync_external_store`, `use_context`, `use_promise`), `JsContext`, `NodeRef<T>`, `Suspense`, `ErrorBoundary`, `create_portal`, typed `Style`, and compiled SSR (`render_to_string`).
- **`mires-web`** — typed Web & DOM API bindings (`Document`, `Window`, `HtmlElement`, `SvgElement`, zero-derive `MarshalPool` `fetch`/`Storage`/`History` JSON helpers, `AbortController`, `URL`/`URLSearchParams`, `WebSocket`, `Blob`/`File`/`FormData`, `ResizeObserver`/`IntersectionObserver`/`MutationObserver`, `Navigator`/`Clipboard`, Canvas 2D, RAII timers & events; `mires_web::prelude` exports `DomElement`/`DomMouseEvent`/`DomKeyboardEvent` so it coexists cleanly with `mires_react::prelude`).
- **`mires-bindgen`** (`cargo mires bindgen`, `cargo mires bindgen --sync`) — generates `js_bindings!`, `#[js_interface]`, and (`--react`) `mires_react::extern_components!` directly from TypeScript `.d.ts` files or npm packages using the TypeScript Compiler API when available (with pure-Rust fallback, `--strict` / `--check` drift checks, and `[package.metadata.mires.bindgen]` declarative sync).
- **`unplugin-mires`** ([`packages/unplugin-mires/`](packages/unplugin-mires/)) — zero-dependency bundler plugins for **Vite** (with React Fast Refresh HMR + daemon rebuilds), **Rollup**, **esbuild**, **Webpack 5**, **Next.js** (`withMires` + live Turbopack `getMiresTurbopackConfig`), and **Bun** (`Bun.build` + `Bun.plugin`), all sharing virtual modules (`virtual:mires`, `virtual:mires/<chunk>`), auto-generated `mires-env.d.ts`, Rust source map composition, and Rust dependency tracking. (`vite-plugin-mires` is also published as a thin Vite compatibility alias.)

See [`CONTRACT.md`](CONTRACT.md) for the exact FFI, `js_bindings!` descriptor, and byte-buffer copy contracts.

## Profiles

Pass `--profile <name>` to `cargo-mires` (or `-Cllvm-args=js-profile=<name>` to `rustc`). Profiles expand before explicit flags, so any flag you pass overrides the profile default.

| Profile | Minification | Syntax ceiling | Intended use |
| --- | --- | --- | --- |
| `dev` | `off` | `latest` | Fast builds (`fast_dev` lowering), readable JS output, and Chrome/Node DevTools custom formatters (`0 B` in release) |
| `release-size` | `on` | `2018` | Smallest transfer size (item/local renaming, compact print, conservative inlining, `link-dedup`) |
| `release-speed` (alias `release`) | `on` | `2020` | Highest throughput (aggressive inlining, SoA `Vec`, bounds-check elimination, zero-offset slices, partitioned ThinLTO) |
| `release-fast` | `locals` | `2020` | Fast release builds via partitioned ThinLTO (`js-minify=locals`) |

`cargo mires build --release`, `mires_build::profile_from_cargo()`, and `unplugin-mires` / `vite-plugin-mires` production builds all default to `release-speed`; pass `--profile release-size` (or `profile: "release-size"` in plugin options) when optimizing for minimum bundle size.

`js-ecma-target=2018` constrains emitted JS syntax (for example, printing `BigInt("...")` calls instead of `1n` literals); runtime globals such as `BigInt`, `globalThis`, `queueMicrotask`, and `TextEncoder` still depend on the host engine. Set `MIRES_WITNESS_CHECK=1` to run independent proof-witness checks on optimizer transforms during linking.

## How it works

Compilation splits cleanly across two executables so `rustc` handles front-end analysis, borrow checking, monomorphization, and per-crate MIR encoding, while `mires-link` sees the entire program at once for dead-code elimination, representation planning, optimization, and JavaScript emission.

```text
  Rust sources (std via mires-std, or #![no_std] + core + alloc + deps)
                         |
                         v
  +-------------------------------------------------------------------+
  | rustc  (-Zcodegen-backend=librustc_codegen_mires)                 |
  |   * Parses, typechecks, borrow-checks, and monomorphizes MIR      |
  |   * Targets wasm32-unknown-unknown (abort) or mires32-unwind.json |
  |   * Encodes each item's MIR + type/origin tables into JIR-S       |
  +-------------------------------------------------------------------+
                         |
                         |  .o / .rlib files  (MIRES\0 binary format)
                         |  + link manifest
                         v
  +-------------------------------------------------------------------+
  | mires-link  (whole-program linker, optimizer, and JS emitter)       |
  |                                                                   |
  |   Phase A: Load objects -> verify headers/schemas -> merge        |
  |            duplicate items -> reachability walk (DCE)             |
  |                                                                   |
  |   Phase B: JIR-S -> JIR-R (SSA) -> interprocedural analyses       |
  |            (effects, escape, aliasing, range, carrier planning)   |
  |            -> JIR optimizer passes + fail-closed witness checks   |
  |                                                                   |
  |   Phase C: Control-flow structurizer -> JS AST lowering ->        |
  |            item/local minification, ES module chunking,           |
  |            printing (ES2018 / ES2020 / latest), and source maps   |
  +-------------------------------------------------------------------+
                         |
                         v
  +-------------------------------------------------------------------+
  | Output artifacts                                                  |
  |   app.mjs          ES module with exported Rust functions/statics |
  |   app.d.mts        TypeScript declarations                        |
  |   app.mjs.map      VLQ source map back to original .rs lines      |
  |   app.runtime.mjs  Optional external trimmed __rt shim            |
  |   *.mjs (optional) Code-split chunks + shared module (js-chunk=)  |
  +-------------------------------------------------------------------+
```

### Inside `mires-link`

Because `mires-link` has no dependency on `rustc` internals (it reads self-contained `mires-object` archives), whole-program passes can inspect every caller and callee before choosing JavaScript representations:

```text
  .o / .rlib objects
         |
         v
  +--------------------+     +-----------------------+     +---------------------+
  | Summary & Merge    | --> | Whole-Program DCE     | --> | SSA Build (JIR-R)   |
  | * header/ABI check |     | * walk from exports   |     | * RPO blocks + phis |
  | * min-hash dedup   |     | * drop dead items     |     | * cell promotion    |
  +--------------------+     +-----------------------+     +---------------------+
                                                                      |
         +------------------------------------------------------------+
         v
  +----------------------------------------------------------------------------+
  | Whole-Program Analysis & Representation Planning                           |
  | * Effect & escape analysis     * Native carriers (NativeVec, ByteStr)      |
  | * Enum repr (null niche / tag) * Flat direct-call ABI (multi-arg / tuple)  |
  | * SoA Vec layout & bounds/range proofs   * Landing-pad pruning             |
  +----------------------------------------------------------------------------+
                                       |
                                       v
  +----------------------------------------------------------------------------+
  | JIR Optimization Passes  (verified by Func::verify + optional witnesses)   |
  | * Inlining & single-use folding  * Copy/const propagation & GVN            |
  | * Slice-iterator cursors         * Dead store & dead code elimination      |
  +----------------------------------------------------------------------------+
                                       |
                                       v
  +--------------------+     +-----------------------+     +---------------------+
  | Structurizer       | --> | JS AST & Peepholes    | --> | Print & Package     |
  | * CFG -> if/while/ |     | * SROA & expression   |     | * ES2018/2020/latest|
  |   switch/try-catch |     |   inlining            |     | * minify + chunks   |
  | * dispatch fallback|     | * link_dedup aliases  |     | * .map + .d.mts     |
  +--------------------+     +-----------------------+     +---------------------+
```

### How Rust maps to JavaScript

`mires` represents Rust values directly as JavaScript values so compiled code interops cleanly with JS objects and avoids shipping a Wasm memory allocator or UTF-8/UTF-16 trampoline layer at every call boundary.

```text
  Rust value                     Baseline JS representation
  ----------------------------   --------------------------------------------
  i8..i32, u8..u32, isize/usize  JS Number (masked: |0, >>>0, Math.imul)
  i64, u64, i128, u128           JS BigInt (BigInt.asIntN / asUintN)
  f32, f64, bool, char           JS Number, Boolean, Unicode scalar Number
  struct { a, b }                JS Object { a, b }  (aliased by identity)
  (T, U), [T; N]                 JS Array  [v0, v1, ...]
  fieldless enum                 Discriminant Number (#[repr(int)]) or String
  payload enum                   { TAG: "Variant", ... } (or null-niche/int)
  &mut x (primitive local)       Slot { buf: [val], off: 0 }  ->  p.buf[p.off]
  &[T] / &mut [T]                Slice { buf, off, len } (subslice shares buf)
  &dyn Trait                     Fat pointer { ptr, meta: vtable_array }
  &str                           ByteStr (JS string of UTF-8 bytes) or fat slice (on provenance demand)
  Vec<T> / String                Heap array block or native JS Array (NativeVec)
  ZST / ()                       undefined
```

Key design choices:

- **Element-indexed pointer slots (`{ buf, off }`).** A pointer to an element inside an array or boxed local stores the backing JS container and an element index (`p.buf[p.off]`). Pointer arithmetic produces a new slot, and dereferencing is an ordinary assignable JS place.
- **Typed heap blocks.** `__rt.alloc` creates a JS array block that specializes on its first `*mut u8 -> *mut T` cast. `dealloc` clears and poisons freed blocks so use-after-free casts fail loudly.
- **Whole-program specialization.** When `js-opt=on` is active, `mires-link` replaces baseline representations wherever escape and alias analyses prove it safe: `Vec<T>` becomes a plain JS array (`NativeVec`) or parallel arrays (`SoA`), `&str`/`String` operates directly on UTF-8 byte strings (`ByteStr`, or selective `{ $b, $o, $l }` fat slices when non-stdlib `&str` pointer/offset provenance is demanded), `Option<&T>` uses a null niche, and private functions flatten struct arguments and return values across direct calls.
- **Dual panic modes (`Abort` & `Unwind`).** `cargo mires build`/`compile` and `mires-build` default to `-Cpanic=abort` (`wasm32-unknown-unknown`) for minimal bundle size with zero landing pads, while `cargo mires test` and the compiler test suites default to `-Cpanic=unwind` (`targets/mires32-unwind.json`) so Rust panics (`__rt.js_panic_error`) and host throws run live Rust destructors (`Drop`) and support `std::panic::catch_unwind`. Compiler safety aborts (`__rt.js_abort`) always bypass cleanup and rethrow uncaught.

## Building from Source

Prerequisites: macOS or Linux, Rustup, and Node.js 24+. [`rust-toolchain.toml`](rust-toolchain.toml) pins the nightly toolchain and `rustc-dev` components used to build the compiler; downstream Cargo crates using `mires-build` build on stable Rust.

```sh
npm ci --ignore-scripts
bash scripts/build.sh --locked

# Compile a standalone file directly
target/release/cargo-mires compile examples/standalone/hello.rs --out build/hello.mjs --mires-root .
node --input-type=module -e 'import {sum_squares, greeting} from "./build/hello.mjs"; console.log(greeting(), sum_squares(5))'

# Pre-warm a cached sysroot directly
target/release/cargo-mires sysroot --profile dev --panic unwind --panic-fmt full --mires-root .
```

Sysroots are cached under `build/sysroots/` and keyed by backend producer hash, panic mode/target, and Rust opt-level, so switching link-time profiles or flags reuses the cached sysroot automatically.

### Runtime performance checks

After root setup, run `npm ci --prefix experiments/library-matrix --ignore-scripts` once. Use `npm run test:perf` for harness tests, `npm run perf` for the smaller local comparison, or `npm run perf -- --full` for the [CI suite](experiments/library-matrix/README.md#runtime-regression-gate). The timing runs build both the pinned reference and your working tree. Allow extra time for the first build.

## Supported Rust and known boundaries

- **Supported:** full `std` via `mires-std` (`HashMap`/`HashSet`/`BTreeMap`/`BTreeSet` including `extract_if`, upstream `alloc::io` re-exports, `path`, `env`, `fmt`, `sync`, signed `Instant`, IEEE-754 float math, `panic::catch_unwind` across Rust and `core` panics) as well as `#![no_std]` crates with real `core` and `alloc`; generics, traits, `&dyn Trait` vtables and supertrait upcasting, closures (`Fn`/`FnMut`/`FnOnce`), `Drop` and unwind cleanup on Rust panics and host throws, `Box`, `Vec`, `String`, `Rc<T>`/`Arc<T>`/`Rc<str>`/`Arc<str>`/`Rc<[T]>`/`Arc<[T]>` (including `Rc<str>::from_raw` / `Arc<str>::from_raw`), `&mut str`, POD byte views and zero-copy `slice::as_chunks`/`align_to` (`hashbrown`, `encoding_rs`, `yaml-rust2`, `generic-array`, `tinystr`), World-2 auto-routed linear/multi-region raw memory (`ThinBox`-style header+payload packing, `bumpalo`-style heterogeneous arenas, `> 16B` over-aligned alloc/realloc, pointer-containing opaque byte copies, linear struct-field address offsets & `container_of`, `ptr::mask`, and lazy live-address recovery for integer bit-tagged pointers like `bytes`), selective fat-slice `&str` pointer/offset provenance (`toml`, `pest`, `nom`, `tinytemplate`), `#[js_export]` zero-macro FFI with unified `BoundaryKind` and recursive `MarshalPool` (`Box<T>` cyclic ADTs, `HashSet`/`BTreeSet` ↔ JS `Set<T>`, `HashMap`/`BTreeMap`, `JsFn`, `JsCallback`, ES6 classes + `Symbol.dispose`, `async`/`Promise`), Chrome/Node DevTools custom formatters in `dev` builds (`globalThis.devtoolsFormatters`, tree-shaken to `0 B` in release), cyclic statics, source maps, and ES module code splitting (`js-chunk=`).
- **Out of scope by design / documented boundaries:** arbitrary uninitialized or non-scalar byte punning (fails closed at runtime), custom non-slice/`str`/`dyn` unsized heap tails, misaligned raw pointer offsets (`__rt.thin`), `f16`/`f128`, `simd_*`, and OS/filesystem/network/multi-threaded host APIs (atomics lower to single-threaded operations).
- **Fail-closed diagnostics:** any unsupported construct that stays reachable after dead-code elimination fails the link with an error naming the construct and its reachability chain from the entry point.

## Repository layout

| Directory | Purpose |
| --- | --- |
| [`cargo-mires/`](cargo-mires/) | Cargo subcommand (`new`, `init`, `add`, `build`, `check`, `types`, `compile`, `link`, `test`, `watch`, `bindgen`, `doctor`, `sysroot`, `setup`, `toolchain`), `RUSTC_WRAPPER`, and cached sysroot manager |
| [`backend/`](backend/) | `rustc_codegen_mires`: `rustc` codegen backend that encodes MIR into JIR object files and synthesizes `.d.mts` declarations |
| [`mires-object/`](mires-object/) | Slim `rustc`-independent wire object format, JIR-S schemas, and shared options |
| `mires-jir-ssa/`, `mires-jsast/`, `mires-runtime/` | Link-time JIR-R SSA & conflict autopsy (`--example jir-conflicts`), JS AST/printer/minifier/source maps/`.d.mts`, and bundled `runtime/shim.js` emitter |
| [`mires-link/`](mires-link/) | Whole-program linker, SSA builder, analyses, optimizer passes, ABI/layout planners, boundary marshaling, and JS emission |
| [`structurizer/`](structurizer/) | Converts control-flow graphs into structured JavaScript control flow |
| [`mires/`](mires/) | Ergonomic host-interop crate (`#[js_export]`, `#[js_opaque]`, `JsValue`, `JsString`, `JsArray`, `JsUint8Array`, `JsFn`, `JsCallback`, `Promise`, collections, `prelude`) |
| [`mires-macro/`](mires-macro/) | Proc macros for `#[js_export]`, `#[js_opaque]`, `#[js_interface]`, `#[derive(ToJs, FromJs)]`, `js_bindings!`, and inline `js!{}` blocks |
| [`mires-std/`](mires-std/) | Pure-Rust `std` sysroot crate (`HashMap`/`HashSet`, `io`, `path`, `fmt`, IEEE-754 float math, `panic::catch_unwind`) |
| [`mires-build/`](mires-build/) | Stable Rust `build.rs` wrapper around `cargo-mires` (`Crate` and `SingleFile` builders with optional toolchain fallback) |
| [`ecosystem/`](ecosystem/Cargo.toml) | Dedicated sub-workspace decoupled from the core compiler workspace (`mires-web`, `mires-bindgen`, `mires-react`, `mires-react-macro`) |
| [`packages/unplugin-mires/`](packages/unplugin-mires/), [`packages/vite-plugin-mires/`](packages/vite-plugin-mires/) | Zero-dependency JS bundler plugins for Vite (with Fast Refresh HMR), Rollup, esbuild, Webpack, Next.js, and Bun |
| `runtime/` | Modular runtime shim sources (`runtime/shim/*.js`) assembled into `runtime/shim.js` via `scripts/build-shim.mjs`, trimmed per build |
| `patches/` | Small `core`/`alloc` patches (scalar `memchr`/`memrchr`, non-formatting panic stubs, native string/vec/rc markers, unwind personality) |
| [`oracle/`](oracle/README.md) | Continuous differential oracle (`coretests`, `alloctests`, `alloc-internal`, `std-tests`, `rustc-ui`, 1,069 pinned upstream `rustc-ui`/`miri-pass` tests, 95 `crates.io` suites, 101 unmodified upstream crate suites, 58 multi-engine adversarial safe-Rust stress tests, and multi-engine JS↔Rust FFI) |
| `scripts/`, `examples/` | Build drivers, test suites, differential AST/CFG fuzzers + structural shrinker (`scripts/fuzz/`), pass bisector (`scripts/bisect-pass.mjs`), standalone examples, and 4 multi-crate composed stress apps (`examples/apps/`) |

## Verification

```sh
bash scripts/check.sh
SKIP_BUILD=1 JS_EXTRA_ARGS='js-opt=on' bash scripts/test.sh --require-core
SKIP_BUILD=1 npm run test:cleanup
bash scripts/react-vite-e2e.sh
bash scripts/react-ecosystem-smoke.sh
bash scripts/scaffold-e2e.sh
bash scripts/bundler-e2e.sh

# Continuous differential oracle (native rustc vs mires, MIRES_WITNESS_CHECK=1)
node oracle/run-oracle.mjs --tier fast
node oracle/run-rustc-ui-upstream.mjs --tier fast
node oracle/run-upstream-crates.mjs --tier fast
node oracle/run-adversarial-safe.mjs --profiles dev,release-size,release-speed --engines node,bun,deno --polluted-proto
node oracle/run-js-ffi.mjs --tier fast --require-tsc
bash scripts/apps-e2e.sh
```

### Conformance & Bundle-Size Snapshot

| Verification Axis | Verified Result | Notes |
| --- | --- | --- |
| Upstream `core` / `alloc` / `std` suites | **4,648 / 4,648** per profile (**9,296 / 9,296** across `dev` + `release-speed`, `MIRES_WITNESS_CHECK=1`) | `coretests` `2,773`, `alloctests` `1,371`, `alloc-internal` `241`, `std-tests` `263` (100% differential parity vs native `rustc`) |
| Compiler core suite (`abort` + `js-opt=on` + `ES2018`) | **307 / 307** PASS | Includes `525_world2_unsafe_memory_stress` and fail-closed `guard_*` fixtures |
| Multi-engine adversarial safe-Rust suite | **1,476 / 1,476** PASS | 82 tests × 3 profiles (`dev`, `release-size`, `release-speed`) × 3 engines (Node, Bun, Deno) × clean & polluted `Object.prototype` |
| Upstream `rustc/tests/ui`, `miri/pass`, & crate suites | **1,069** UI/Miri tests, **95** `crates.io` suites, **101** unmodified upstream crate suites | See [`oracle/README.md`](oracle/README.md) for full tier breakdown and exception ledgers |
| Real-crate transfer size vs raw LLVM `wasm32` | **1.04× median / 1.09× geomean** Brotli-11 (`release-size`, 13 wasm-comparable crates; **17,142/17,142** witnesses, 0 failures) | 5 crates at or smaller than raw LLVM `wasm32` (zero JS glue): `sqlparser` (`0.59×`), `regex` (`0.91×`), `toml` (`0.93×`), `yaml-rust2` (`1.00×`), `chacha20poly1305` (`1.00×`); full tables in [`oracle/BENCHMARKS.md`](oracle/BENCHMARKS.md) |

`scripts/check.sh` runs formatting checks, Clippy (`-D warnings`), workspace unit, property, and JIR-R translation-validation tests with `MIRES_WITNESS_CHECK=1`, runtime shim tests, sysroot cache-key checks, landing-pad pruning tests, and multi-chunk linking tests. See [`oracle/README.md`](oracle/README.md) for the full differential oracle suites (`coretests`/`alloctests`/`alloc-internal`/`std-tests`/`rustc-ui`, **1,069** pinned upstream `rustc/tests/ui` + `miri/tests/pass` tests, **95** `crates.io` suites, **101** unmodified upstream crate suites across `dev`/`release-size`/`release-speed`, **1,476** multi-engine adversarial safe-Rust executions, and **207** multi-engine Node/Bun/Deno JS↔Rust FFI runs + strict `tsc`) and [`examples/apps/README.md`](examples/apps/README.md) for the 4 multi-crate composed stress apps.

## Documentation

- [`CONTRACT.md`](CONTRACT.md) — JavaScript value representation, pointers, allocation, modules, chunks, coroutines, callbacks, FFI contracts, and statically enforced Rust contract index
- [`JIR.md`](JIR.md) — JIR schema, body normalization, and duplicate/alias merging
- [`OPTIMIZER.md`](OPTIMIZER.md) — Link-time optimizer passes, analyses, profiles, and optimization reports
- [`AGENTS.md`](AGENTS.md) — Compiler architecture boundaries, Rust invariant patterns, and build/test workflows
- [`oracle/README.md`](oracle/README.md), [`oracle/BENCHMARKS.md`](oracle/BENCHMARKS.md) & [`oracle/CRATES-FINDINGS.md`](oracle/CRATES-FINDINGS.md) — Differential oracle suites, 15-workload real-crate & ecosystem benchmark baseline, coverage ledger, and documented boundaries
- [`scripts/fuzz/README.md`](scripts/fuzz/README.md) — Differential fuzzer comparing LLVM `wasm32` / native `rustc` output against `mires`
