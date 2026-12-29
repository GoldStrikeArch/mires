# mires

Mires compiles Rust crates to JavaScript ES modules that you can import directly in Node.js or a browser. It can also emit TypeScript declarations, source maps and npm packages. The generated modules run without WebAssembly.

Keep using stable Rust for native development. `cargo mires` manages the compiler toolchain separately.

## Install

Install [Rust with rustup](https://rustup.rs/) and Node.js for the examples below. Choose the installer for your platform. It installs `cargo-mires` and runs `cargo mires setup` to fetch the compiler.

**macOS and Linux**

```sh
curl -fsSL https://github.com/GoldStrikeArch/mires/releases/latest/download/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://github.com/GoldStrikeArch/mires/releases/latest/download/install.ps1 | iex
```

<details>
<summary>Other ways to install the CLI</summary>

```sh
# npm (for JS/TS projects; rustup is still used for Rust compilation)
npm i -D @mires/cli
npx cargo-mires setup

# cargo-binstall
cargo binstall cargo-mires

# Or Homebrew
curl -fsSLO https://github.com/GoldStrikeArch/mires/releases/latest/download/cargo-mires.rb
brew install --formula ./cargo-mires.rb

# Or from a local checkout
cargo install --path cargo-mires --locked
```

After choosing one of these methods, run `cargo mires setup` (or `npx cargo-mires setup`). To build the compiler locally, see [Building from source](#building-from-source).

</details>

Upgrading from `0.2.2`? See [MIGRATION.md](MIGRATION.md).

## Try a library

Run these commands from the directory where you want to create a project.

```sh
cargo mires doctor
cargo mires new my-lib
cd my-lib
cargo mires test --diff
cargo mires build --release --npm
node --input-type=module -e 'import { greet } from "./target/mires/my_lib.mjs"; console.log(greet("Mires").message)'
```

The last command prints `Hello, Mires!`. The project includes a Rust test suite. `--diff` runs it natively and in Node.js and compares the outcomes. Add `--compare-stdout` to compare printed output too.

The build writes `my_lib.mjs`, `my_lib.d.mts`, a source map and `package.json` under `target/mires/`. Use `--out-dir` to choose a different directory.

## Export an existing Rust library

From the crate directory, preview the changes with `cargo mires add --dry-run`, then run `cargo mires add`. Mark the public API in `src/lib.rs` with `#[js_export]`. Use `name` to match an existing JavaScript API.

```rust
use mires::js_export;

#[js_export(name = "wordCount")]
pub fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}
```

Run `cargo mires doctor --project`, then test and build as above. In a Cargo workspace, pass the member directory to `cargo mires add crates/text-utils` and select the package with `-p text-utils` for builds, tests and project checks.

## Import ESM or ship an npm package

For a crate named `text-utils`, run `cargo mires build --release --dts`. Keep the output directory together so any chunks and local imports resolve. Node, browsers and bundlers can load the module directly. TypeScript reads the adjacent `.d.mts` declarations.

```js
import { wordCount } from "./target/mires/text_utils.mjs";
console.log(wordCount("Hello from Rust"));
```

To share the library with another project, build, verify and pack it in the Rust project.

```sh
cargo mires pack --verify
```

`cargo mires pack --verify` runs a release npm build (also available via `cargo mires build --release --npm --verify`), packs a `.tgz` tarball and verifies the emitted files, imports, `.d.mts` references and `node --check`. Install the tarball in the JavaScript app with `npm install /path/to/text-utils-0.1.0.tgz` and change the import to `import { wordCount } from "text-utils"`. The consuming project needs neither Cargo nor a Mires plugin. The same workflow works for exported React components: install the package's peer dependencies in the app, set `use-client = "auto"` under `[package.metadata.mires]` for Next.js (Mires splits client React components behind `"use client"` while keeping plain Rust exports server-safe; use `use-client = true` to mark the entire primary module `"use client"`), and for Tailwind CSS v4 add `@source "../node_modules/<pkg>";` to your stylesheet so utility classes inside the package are scanned.

The [starter library](cargo-mires/src/scaffold/templates.rs) shows how to return a struct, throw an error from `Result` and call a JavaScript callback. See the [interface contract](CONTRACT.md) for value conversions and error handling and the [Markdown library](examples/npm-markdown/src/lib.rs) for a working package.

## Use Rust components in React

Start a React and Vite app from a new directory. Add `--ssr` to the first command for a server rendering example.

```sh
cargo mires new my-app --template vite-react
cd my-app
npm install
npm run dev
```

For an existing React and Vite app without Rust yet, run the following from the app directory. It creates `./rust/` (setting `[package.metadata.mires].js-dir = ".."` and `crateDir: "./rust"`) so the JS app's `src/` stays clean; pass `.` to co-locate in the app root, or omit `--init-rust` if a `Cargo.toml` already exists.

```sh
cargo mires add --init-rust --react --vite --dry-run
cargo mires add --init-rust --react --vite
npm install
```

In sibling or pnpm monorepo layouts (for example `crates/ui` beside `apps/web`), pass `--js-dir ../web` (or set `js-dir` under `[package.metadata.mires]`) so `add`, `types`, `bindgen` and `doctor` resolve the JS app's `node_modules` and `tsconfig.json`.

Mark a Rust component with `#[component(export)]` and import it with `import { Counter } from "virtual:mires"` in TSX. The [Vite template](cargo-mires/src/scaffold/templates.rs) shows how props and children cross the boundary, including how `on_select` becomes `onSelect`. For custom build scripts run `cargo mires types` before `tsc` on clean checkouts. Use `--nextjs` in place of `--vite` for Next.js.

Framework-managed SSR via `react-dom/server` (Next.js, TanStack Start, React Router, or a host server entry) works with default `mires-react` features. To call `mires_react::render_to_string` or `mires_react::render_to_static_markup` directly from Rust (compiled direct-to-HTML SSR), enable `features = ["ssr"]` on `mires-react` in `Cargo.toml`.

To use npm components or local TSX helpers inside Rust, generate only the bindings you use and save them under `[package.metadata.mires.bindgen]` in `Cargo.toml`. With TypeScript 7, install `npm install -D @typescript/typescript6` alongside it for the compiler API. Use `--ts-resolve` to require that API or `--no-ts-resolve` for the Rust parser.

```sh
# Automatic library bindings
cargo mires bindgen @radix-ui/react-dialog --react --include Root,Trigger,Content --save -o src/dialog.rs

# Local TSX/TS bridge for custom components or hooks
cargo mires bindgen src/bridge.tsx --react --include Fade,useGreeting --strict --save -o src/bridge.rs

# Regenerate all saved bindings or verify against drift in CI
cargo mires bindgen --sync
cargo mires bindgen --sync --check
```

Declare `mod dialog;` / `mod bridge;` in `src/lib.rs` and run `cargo mires check` to compile the bindings. Use `--strict` to reject warnings and type degradations. The [npm interop example](examples/react-npm-interop/) uses generated components inside `rsx!`. See the [Vite app](examples/vite-react-app/) for hooks and [unplugin-mires](packages/unplugin-mires/README.md) for other bundlers.

## Share Rust between a server and browser

`cargo mires new my-app --template fullstack` creates a shared Rust crate, a browser client and a native server. Use [mires-build](mires-build/src/lib.rs) in the server's build script to compile the client. Guard shared build scripts with `mires_build::is_target_build()` to avoid recursive builds.

Use `emit_rust_module` to embed the assets or [serve the bundle separately](examples/fullstack-workspace/server/build.rs). For native checks without the compiler, set `MIRES_SKIP_BUILD=1`. The [standalone consumer](examples/standalone-consumer/) builds a single Rust file.

## Profiles

Use `dev` for readable output, `--release` for runtime speed, `--profile release-size` for download size or `--profile release-fast` for faster optimized builds.

Run `cargo mires build --help` for [command defaults and overrides](cargo-mires/src/cli/mod.rs). The [profile definitions](mires-object/src/opts.rs) control optimization and minification. `--ecma-target` limits emitted syntax. Your JS engine still needs to provide the APIs the program uses, such as `BigInt` for 64-bit arithmetic.

## Supported Rust and known boundaries

Mires supports `#![no_std]` with `core` and `alloc`, and provides a [JavaScript implementation of std](mires-std/src/lib.rs). When porting a crate, check how it uses memory, host services and panic handling.

- Pointers and `usize` are 32-bit. Low-level code that relies on native layouts, arbitrary byte reinterpretation or unsupported intrinsics may fail to compile or abort at runtime.
- JavaScript execution is single-threaded. Native thread creation, sockets and general host filesystem access are unavailable through `std`. For tests, `cargo mires test --fixture-fs <dir>` mounts read-only files. For browser APIs, use [mires-web](ecosystem/mires-web/).
- `cargo mires build` defaults to aborting on panic. Use `--panic unwind` for panic cleanup and `catch_unwind`. The test runner defaults to unwinding.

## Building from source

From a checkout on macOS or Linux, use rustup with the [pinned toolchain](rust-toolchain.toml) and the [repository's Node.js version](.node-version).

```sh
unset CARGO_INCREMENTAL
npm ci --ignore-scripts
bash scripts/build.sh --locked
target/release/cargo-mires compile examples/standalone/hello.rs --out build/hello.mjs --mires-root .
node --input-type=module -e 'import { sum_squares, greeting } from "./build/hello.mjs"; console.log(greeting(), sum_squares(5))'
```

The [rustc backend](backend/src/lib.rs) encodes Rust MIR into [JIR-S objects](mires-object/src/jir/). The [linker](mires-link/src/link.rs) reads the objects for the whole program and emits JavaScript. See [AGENTS.md](AGENTS.md) for compiler invariants and build guidance.

## Verification

After building from source, run the workspace checks and optimized core fixtures.

```sh
bash scripts/check.sh
SKIP_BUILD=1 MIRES_WITNESS_STRICT=1 JS_EXTRA_ARGS='js-opt=on' bash scripts/test.sh --require-core
```

The [CI workflow](.github/workflows/ci.yml) shows the full test matrix. See the [differential oracle](oracle/README.md), [fuzzer](scripts/fuzz/README.md) and [runtime regression gate](experiments/library-matrix/README.md#runtime-regression-gate) for focused checks.
