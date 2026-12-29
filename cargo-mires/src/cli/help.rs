//! CLI help topics and version string formatting.

const HELP_NEW: &str = "\
Create a new Mires project in a new directory

Usage: cargo mires new <PATH> [OPTIONS]

Arguments:
  <PATH>                      Directory to create for the new project

Options:
  -t, --template <TEMPLATE>   Project template: lib (default), vite-react (alias: react), fullstack, nextjs (alias: next), or esbuild
      --name <NAME>           Set the Cargo package name (default: directory name)
      --mires-path <DIR>      Use local path dependencies from a Mires checkout instead of registry versions
      --ssr                   Include sample `render_to_string` SSR export in the `vite-react` starter
      --force                 Allow scaffolding into a non-empty directory and overwrite existing files
  -h, --help                  Print help
";

const HELP_INIT: &str = "\
Initialize a Mires project in an existing directory (skipping existing files unless --force)

Usage: cargo mires init [PATH] [OPTIONS]

Arguments:
  [PATH]                      Directory to initialize (default: `.`)

Options:
  -t, --template <TEMPLATE>   Project template: lib (default), vite-react (alias: react), fullstack, nextjs (alias: next), or esbuild
      --name <NAME>           Set the Cargo package name (default: directory name)
      --mires-path <DIR>      Use local path dependencies from a Mires checkout instead of registry versions
      --ssr                   Include sample `render_to_string` SSR export in the `vite-react` starter
      --force                 Overwrite existing files
  -h, --help                  Print help
";

const HELP_ADD: &str = "\
Safely integrate Mires into an existing Rust and/or Vite/React/Next.js/esbuild project

Usage: cargo mires add [PATH] [OPTIONS]

Arguments:
  [PATH]                      Crate directory (default: `.`, or `./rust` with `--init-rust` in a JS-only project)

Options:
      --init-rust             Initialize a new Rust crate (`Cargo.toml` + `src/lib.rs`) if none exists
      --name <PKG>            Set the new Cargo package name (requires `--init-rust`)
      --example               Generate a richer interactive starter example (requires `--init-rust`)
      --react                 Add `mires-react` and `mires-web` (plus React setup with `--vite`)
      --vite                  Add `unplugin-mires` to `package.json` and wire `vite.config.*`
      --nextjs                Add `unplugin-mires` to `package.json` and wire `next.config.*`
      --esbuild               Add `unplugin-mires` to `package.json` and scaffold/wire esbuild config
      --js-dir <DIR>          JavaScript/bundler project directory (default: auto-detect)
      --mires-path <DIR>      Use local path dependencies from a Mires checkout instead of registry versions
      --dry-run               Print planned edits without modifying any files
  -h, --help                  Print help
";

const HELP_TYPES: &str = "\
Generate TypeScript `.d.mts` declarations and an ambient `mires-env.d.ts` shim for `virtual:mires`

Usage: cargo mires types [OPTIONS]

Options:
  -p, --package <NAME>        Package to generate declarations for
      --manifest-path <PATH>  Path to Cargo.toml
      --lib                   Generate declarations for the library target
      --bin <NAME>            Generate declarations for the named binary target
  -o, --out <PATH>            Output path for the ambient shim (default: `src/mires-env.d.ts` or `mires-env.d.ts`)
      --js-dir <DIR>          JavaScript/TypeScript project directory for `mires-env.d.ts` (overrides `[package.metadata.mires].js-dir`)
      --no-shim               Emit only `.d.mts` files in `--out-dir` without writing `mires-env.d.ts`
      --virtual-id <ID>       Virtual module specifier (default: `virtual:mires`)
      --out-dir <DIR>         Declaration directory (default: `<target_dir>/mires-types/<package>`)
      --target-dir <DIR>      Override Cargo target directory
      --mires-root <DIR>      Path to a local Mires checkout or installed toolchain bundle
      --release               Build with release optimizations
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --reexport <CRATE>      Re-export `#[js_export]` items from a dependency crate (repeatable)
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_DOCTOR: &str = "\
Check Mires toolchain, Rust nightlies, cached sysroots, JS runtimes, and project configuration

Usage: cargo mires doctor [OPTIONS]

Options:
      --project               Run reachability-backed compatibility audit on the current Rust project
  -p, --package <SPEC>        Package to inspect when running `--project` in a workspace
      --manifest-path <PATH>  Path to project Cargo.toml to inspect (default: auto-detect)
      --js-dir <DIR>          JavaScript/TypeScript project directory (overrides `[package.metadata.mires].js-dir`)
      --mires-root <DIR>      Path to a local Mires checkout or installed toolchain bundle
      --json                  Emit machine-readable JSON diagnostics
  -h, --help                  Print help
";

const HELP_SETUP: &str = "\
Download and install a prebuilt Mires compiler toolchain bundle

Usage: cargo mires setup [OPTIONS]

Options:
      --version <VER>         Toolchain version to install (default: current cargo-mires version)
      --from-archive <PATH>   Install from a local `.tar.gz` toolchain archive instead of downloading
      --url <BASE_URL>        Override release download base URL (env: MIRES_RELEASE_URL)
      --sha256 <HEX>          Verify archive against an explicit SHA-256 hex digest
      --no-rustup             Skip automatic `rustup toolchain install` check for pinned nightly
      --force                 Reinstall even if this version is already cached
  -v, --verbose               Print verbose download and setup logs
  -h, --help                  Print help
";

const HELP_TOOLCHAIN: &str = "\
Inspect, clean, or package Mires compiler toolchain bundles

Usage: cargo mires toolchain <SUBCOMMAND> [OPTIONS]

Subcommands:
  list      List installed managed Mires toolchains in MIRES_HOME
  path      Print the active resolved Mires toolchain root directory
            Options: [--mires-root <PATH>]
  clean     Remove temporary files or installed toolchains
            Options: [--all | --version <VER>]
  package   Package a Mires source checkout into a release `.tar.gz` bundle + `.sha256`
            Options: --out <ARCHIVE.tar.gz> [--mires-root <DIR>] [--version <VER>]
                     [--host <TRIPLE>] [--include-cli] [--no-sysroots] [--verbose]
";

const HELP_BINDGEN: &str = "\
Generate idiomatic Mires `js_bindings!` and `#[js_interface]` Rust code from TypeScript `.d.ts` declarations

Usage:
  cargo mires bindgen <INPUT> [OPTIONS]
  cargo mires bindgen --sync [OPTIONS]

Arguments:
  <INPUT>                     Path to a `.d.ts` file, package directory, or bare npm package (e.g. `marked`)

Options:
  -o, --out <PATH>            Write generated Rust to <PATH> (default: stdout)
      --sync                  Regenerate all bindings declared under `[package.metadata.mires.bindgen]`
  -p, --package <NAME>        Package whose `[package.metadata.mires.bindgen]` to sync
      --manifest-path <PATH>  Path to Cargo.toml (with `--sync`)
      --js-dir <DIR>          JavaScript/TypeScript project directory for `node_modules` / `tsconfig.json` resolution (overrides `[package.metadata.mires].js-dir`)
      --module <SPEC>         ES module specifier (default: inferred from node_modules/package.json)
      --global                Emit host global bindings instead of an ES module import
      --include <NAMES>       Comma-separated exported names to include (+ transitive deps; repeatable)
      --use-mires-web         Map standard DOM/Web types (`HTMLElement`, `Document`, ...) to `mires_web::*`
      --react                 Emit `mires_react::extern_components!` and `mires_react::*` types for React `.d.ts`
      --ts-resolve / --no-ts-resolve
                              Require or skip the TypeScript compiler API (default: auto, TypeScript 7 needs @typescript/typescript6)
      --no-follow             Do not follow relative `import` / `export ... from` across `.d.ts` files
      --no-header             Omit top-level `#![allow(...)]` and `use mires::prelude::*;` header
      --strict                Fail if warnings, 0 declarations, or `JsValue` degradations occur
      --check                 Verify output file(s) match generated bindings without writing
      --save                  Save this binding under `[package.metadata.mires.bindgen.\"<OUT>\"]` in `Cargo.toml` (requires `-o`)
  -h, --help                  Print help
";

const HELP_SYSROOT: &str = "\
Build or refresh the cached Mires sysroot

Usage: cargo mires sysroot [OPTIONS]

Options:
      --clean                   Delete and rebuild the matching sysroot cache entry
      --print-path              Print the resolved sysroot path without building
      --release                 Target the `release-speed` profile
      --profile <PROFILE>       Profile: dev|release|release-fast|release-speed|release-size
      --panic <MODE>            Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>        Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --rust-opt-level <LEVEL>  Rust `-Copt-level` for sysroot crates: 0|1|2|3|s|z (or MIRES_RUST_OPT_LEVEL)
      --mires-root <PATH>       Path to the Mires toolchain checkout or installed bundle
      --manifest-path <P>       Path to Cargo.toml
  -p, --package <NAME>          Package whose `[package.metadata.mires]` to read
  -v, --verbose                 Print verbose command logs
  -h, --help                    Print help
";

const HELP_TEST: &str = "\
Compile and run Rust `#[test]` suites in a JavaScript runtime via Mires

Usage: cargo mires test [OPTIONS] [TESTNAME]... [-- <HARNESS_ARGS>...]

Options:
  -p, --package <NAME>        Package to test
      --workspace             Test all packages in the workspace
      --manifest-path <PATH>  Path to Cargo.toml
      --lib                   Test only the package's library unit tests
      --tests                 Test all integration test targets
      --test <NAME>           Test only the named integration test target (repeatable)
      --bins                  Test all binary targets
      --bin <NAME>            Test only the named binary target (repeatable)
      --release               Compile tests with release optimizations (release-speed)
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (default by profile)
      --panic <MODE>          Panic strategy: unwind|abort (default: unwind)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --runtime <ENGINE>      JS test runtime: node|bun|deno (default: node)
      --dom                   Bootstrap a lightweight DOM environment (happy-dom or jsdom)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --no-run                Compile test binaries to JS without executing them
      --diff                  Also run native `cargo test` and verify identical outcomes
      --compare-stdout        Capture and diff per-test stdout against native `cargo test` (implies `--diff`)
      --fixture-fs <DIR>      Mount read-only fixture directory for `std::fs` reads (repeatable; or set `MIRES_FIXTURE_FS`)
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_LINK: &str = "\
Relink cached `.o` object files and `.rlib` archives directly via `mires-link`

Usage: cargo mires link --out <PATH> [OPTIONS]

Options:
  -o, --out <PATH>            Output JS path (required)
      --obj <PATH>            Input CGU `.o` object file (repeatable)
      --rlib <PATH>           Input dependency `.rlib` archive (repeatable)
      --root <NAME>           Extra DCE root symbol name (repeatable)
      --chunk <NAME:ENTRY>    Emit a named code-split chunk (repeatable; requires `--format esm`)
      --format <FORMAT>       Output module format: esm (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (default: ./shim.mjs or ./shim.js)
      --release               Enable release defaults (release-speed: `--opt on --minify on`)
      --profile <PROFILE>     Profile defaults: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (overrides profile default)
      --opt <on|off>          Whole-program optimizer mode (overrides profile default)
      --minify <on|locals|off>
                              JavaScript minification level (overrides profile default)
      --dts / --no-dts        Emit TypeScript declarations sidecar (default: off)
      --source-map / --no-source-map
                              Emit source map `.map` sidecar (default: off)
      --test-main <CRATE>     Discover and export the crate's test harness `main()`
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -v, --verbose               Print verbose linker command logs
  -h, --help                  Print help
";

const HELP_COMPILE: &str = "\
Compile a standalone Rust source file directly to JavaScript via Mires

Usage: cargo mires compile <INPUT.rs> [OPTIONS]

Options:
  -o, --out <PATH>            Output JS path (default: <stem>.mjs for esm, <stem>.js for script)
      --release               Build with release optimizations (default profile: release-speed)
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (default by profile)
      --format <FORMAT>       Output module format: esm (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (default: ./shim.mjs or ./shim.js)
      --dts / --no-dts        Emit TypeScript declarations (default: on for esm)
      --source-map / --no-source-map
                              Emit source map .map file (default: on)
      --boundary-checks / --no-boundary-checks
                              Validate JS arguments at exported boundaries (default: on)
      --debug-names           Keep readable top-level item names in release builds (js-minify=locals)
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --extern <NAME=PATH>    Link an external crate rlib (repeatable)
      --search <DIR>          Add a dependency library search directory (repeatable; -L dependency=<DIR>)
      --edition <YEAR>        Rust edition: 2021|2024 (default: 2021)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --crate-name <NAME>     Override derived Rust crate name
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
      --message-format <FMT>  Output format: human|json (default: human)
  -v, --verbose               Print verbose compiler command logs
  -h, --help                  Print help
";

const HELP_CHECK: &str = "\
Typecheck a Cargo crate against the Mires sysroot without JS codegen or linking

Usage: cargo mires check [OPTIONS]

Options:
  -p, --package <NAME>        Package to check
      --manifest-path <PATH>  Path to Cargo.toml
      --release               Check with release profile settings
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable; e.g. `client_mode`)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --lib                   Check only the package's library target
      --bin <NAME>            Check only the named binary target
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_BUILD: &str = "\
Compile or watch a Cargo crate targeting JavaScript via Mires

Usage: cargo mires <build|watch> [OPTIONS]

Options:
  -p, --package <NAME>        Package to compile
      --manifest-path <PATH>  Path to Cargo.toml
      --release               Build with release optimizations (default profile: release-speed)
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (default: 2020 in release-speed/fast, 2018 in release-size, latest in dev)
      --debug-names           Keep readable top-level item names in release builds (js-minify=locals)
      --format <FORMAT>       Output module format: esm (default: esm)
      --dev-esm / --no-dev-esm
                              Emit incremental per-partition ES modules in dev builds (`<stem>.parts/`)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (e.g. `./runtime.mjs` or `solid-js/web`)
      --out-dir <DIR>         Output directory (default: <target_dir>/mires)
      --dts / --no-dts        Emit TypeScript .d.ts declarations (default: on for esm)
      --source-map / --no-source-map
                              Emit source map .map files (default: on)
      --boundary-checks / --no-boundary-checks
                              Validate JS arguments at exported boundaries (default: on)
      --use-client[=MODE] / --no-use-client
                              Emit `\"use client\";` for React client boundaries: auto|always|off (bare `--use-client` = always; default: off)
      --npm / --no-npm        Emit package.json in --out-dir
      --verify                Verify published npm package graph, `node --check`, and `.d.mts` references (requires `--npm`)
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable; e.g. `client_mode`)
      --reexport <CRATE>      Re-export `#[js_export]` items from a dependency crate (repeatable)
      --chunk <NAME:ENTRY>    Emit a named code-split chunk (repeatable)
      --shared-chunk <NAME>   Name for the shared chunk holding common items
      --discover-chunks <M>   Auto-discover `#[js_export(chunk = ...)]`: auto|on|off (default: auto)
      --message-format <FMT>  Build output format: human|json (default: human; `build` only)
      --react-report          Print React renderer, memoization, and template diagnostics
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --lib                   Build only the package's library target
      --bin <NAME>            Build only the named binary target
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_PACK: &str = "\
Build a release npm package (`--release --npm`), verify its module graph, and pack a `.tgz` tarball

Usage: cargo mires pack [OPTIONS]

Options:
      --verify                Extract the packed `.tgz` into a temporary directory and verify all files, imports, dependencies, `.d.mts` references, and `node --check`
  -p, --package <NAME>        Package to build and pack
      --manifest-path <PATH>  Path to Cargo.toml
      --profile <PROFILE>     Profile: release|release-fast|release-speed|release-size|dev (default: release-speed)
      --out-dir <DIR>         Output directory for package and `.tgz` (default: <target_dir>/mires)
      --use-client[=MODE] / --no-use-client
                              Emit `\"use client\";` for React client boundaries: auto|always|off (bare `--use-client` = always)
      --dts / --no-dts        Emit TypeScript `.d.mts` declarations (default: on)
      --source-map / --no-source-map
                              Emit source map `.map` files (default: on)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --reexport <CRATE>      Re-export `#[js_export]` items from a dependency crate (repeatable)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --lib                   Build only the package's library target
      --bin <NAME>            Build only the named binary target
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_ROOT: &str = "\
Cargo subcommand for compiling Rust crates to JavaScript with Mires

Usage: cargo mires <COMMAND> [OPTIONS]

Commands:
  new        Create a new Mires project (lib, vite-react, fullstack, nextjs, or esbuild)
  init       Initialize a Mires project in an existing directory
  add        Safely integrate Mires into an existing Rust and/or Vite/React project
  build      Compile a crate to JavaScript and publish artifacts
  pack       Build a release npm package, verify its graph, and create a `.tgz` tarball
  check      Typecheck a crate against the Mires sysroot without codegen
  types      Generate `.d.mts` declarations and ambient `mires-env.d.ts` without a bundler run
  compile    Compile a standalone `.rs` file directly to JavaScript
  link       Relink cached `.o` / `.rlib` artifacts directly via `mires-link`
  test       Compile and run Rust `#[test]` suites in Node.js (with optional `--diff`)
  watch      Rebuild automatically whenever Rust sources or Cargo.toml change
  sysroot    Ensure or rebuild the cached Mires sysroot
  setup      Download and install a prebuilt Mires toolchain bundle
  toolchain  Inspect, clean, or package Mires toolchain bundles
  bindgen    Generate Rust `js_bindings!` / `#[js_interface]` from a TypeScript `.d.ts` file
  doctor     Diagnose Mires toolchain, Rust, sysroot, JS runtime, and project setup
  help       Print this message or help for a subcommand

Options:
  -h, --help     Print help
  -V, --version  Print version
";

/// Format top-level or subcommand usage help.
pub fn help_text(topic: Option<&str>) -> &'static str {
    match topic {
        Some("new") => HELP_NEW,
        Some("init") => HELP_INIT,
        Some("add") => HELP_ADD,
        Some("types") => HELP_TYPES,
        Some("doctor") => HELP_DOCTOR,
        Some("setup") => HELP_SETUP,
        Some("toolchain") => HELP_TOOLCHAIN,
        Some("bindgen") => HELP_BINDGEN,
        Some("sysroot") => HELP_SYSROOT,
        Some("test") => HELP_TEST,
        Some("link") => HELP_LINK,
        Some("compile") => HELP_COMPILE,
        Some("check") => HELP_CHECK,
        Some("pack") => HELP_PACK,
        Some("build" | "watch") => HELP_BUILD,
        _ => HELP_ROOT,
    }
}

pub fn version_text() -> String {
    format!("cargo-mires {}", env!("CARGO_PKG_VERSION"))
}
