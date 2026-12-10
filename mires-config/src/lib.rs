//! Shared configuration enums, validated paths, IPC wire schemas, and toolchain helpers for Mires crates.
//!
//! Kept free of heavy default dependencies so `rcgjs-object`, `cargo-mires`, and `mires-build`
//! share a single source of truth for compiler profiles, module formats, minification modes,
//! panic formatting, emit-affecting options, `cfg` validation, safe relative paths, environment
//! scrubbing, (under `feature = "serde"`) JSON IPC schemas, and (under `feature = "sysroot"`)
//! sysroot digests and cache keys.

#[cfg(feature = "serde")]
mod ipc;
mod path;
mod sha256;
#[cfg(feature = "sysroot")]
mod sysroot;

#[cfg(feature = "serde")]
pub use ipc::{BuildJsonOutput, CompileJsonOutput, JsonChunkInfo, IPC_JSON_SCHEMA};
pub use path::{SafeRelPath, SafeRelPathError};
pub use sha256::{Sha256Hex, Sha256HexError};
#[cfg(feature = "sysroot")]
pub use sysroot::{
    collect_rs_files, collect_sorted_patches, compute_sysroot_key, format_sysroot_key_material,
    mires_crate_digest, patches_digest, sha256_bytes, sha256_file, PanicTarget, SysrootKeyInput,
};

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::process::Command;
use std::str::FromStr;

/// Named bundle of compiler option settings (`js-profile=<name>`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum Profile {
    /// Fastest compile with optimizer and minification disabled.
    Dev,
    /// ThinLTO incremental release policy (parallel/incremental release links).
    #[cfg_attr(feature = "serde", serde(alias = "fast-release"))]
    ReleaseFast,
    /// Speed-oriented release policy (default for Cargo release builds).
    #[cfg_attr(feature = "serde", serde(alias = "release"))]
    ReleaseSpeed,
    /// Size-oriented release policy.
    ReleaseSize,
}

impl Profile {
    /// Canonical CLI spelling of this profile (`"dev"`, `"release-fast"`, `"release-speed"`, or `"release-size"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::ReleaseFast => "release-fast",
            Self::ReleaseSpeed => "release-speed",
            Self::ReleaseSize => "release-size",
        }
    }

    /// `-Cllvm-args` spelling of this profile (`"js-profile=..."`).
    #[must_use]
    pub const fn backend_arg(self) -> &'static str {
        match self {
            Self::Dev => "js-profile=dev",
            Self::ReleaseFast => "js-profile=release-fast",
            Self::ReleaseSpeed => "js-profile=release-speed",
            Self::ReleaseSize => "js-profile=release-size",
        }
    }

    /// Parse a profile from its CLI or backend spelling.
    ///
    /// Accepts `"fast-release"` as an alias for [`Profile::ReleaseFast`], and `"release"`
    /// as an alias for [`Profile::ReleaseSpeed`].
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "dev" => Some(Self::Dev),
            "release-fast" | "fast-release" => Some(Self::ReleaseFast),
            "release" | "release-speed" => Some(Self::ReleaseSpeed),
            "release-size" => Some(Self::ReleaseSize),
            _ => None,
        }
    }

    /// Whether this profile enables release optimizations and minification.
    #[must_use]
    pub const fn is_release(self) -> bool {
        matches!(
            self,
            Self::ReleaseFast | Self::ReleaseSpeed | Self::ReleaseSize
        )
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output JavaScript module format (`js-modules=<esm|script>`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum Modules {
    /// An ES module: imports the runtime (unless inlined) and exports items with `export`.
    Esm,
    /// A plain script: expects global `__rt` (unless inlined) and exposes global bindings.
    Script,
}

impl Modules {
    /// Canonical CLI spelling of this module format (`"esm"` or `"script"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Esm => "esm",
            Self::Script => "script",
        }
    }

    /// Default output file extension without a leading dot (`"mjs"` for ESM, `"js"` for script).
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Esm => "mjs",
            Self::Script => "js",
        }
    }

    /// Parse a module format from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "esm" => Some(Self::Esm),
            "script" => Some(Self::Script),
            _ => None,
        }
    }
}

impl fmt::Display for Modules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How the runtime shim is supplied to the linked JavaScript program (`js-runtime`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum RuntimeMode {
    /// Import `__rt` from `js-shim-module` in ESM output, or expect global `__rt` in script output.
    #[default]
    External,
    /// Inline the minimal transitive runtime closure as a lexical prelude inside each emitted unit.
    Inline,
    /// Emit neither a runtime import nor an inline prelude; the host supplies `__rt`.
    None,
}

impl RuntimeMode {
    /// Canonical CLI spelling of this runtime mode (`"external"`, `"inline"`, or `"none"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::External => "external",
            Self::Inline => "inline",
            Self::None => "none",
        }
    }

    /// Parse a runtime mode from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "external" => Some(Self::External),
            "inline" => Some(Self::Inline),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

impl fmt::Display for RuntimeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Whether the linker auto-discovers code-split chunks from `#[js_export(chunk = "...")]` items
/// (`js-discover-chunks=<auto|on|off>`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum DiscoverChunks {
    /// Discover attribute-declared chunks automatically when `js-modules=esm`; ignore them in
    /// plain script builds.
    #[default]
    Auto,
    /// Require attribute-discovered chunk splitting (requires `js-modules=esm`).
    On,
    /// Disable attribute chunk discovery; split only on explicit `-Cllvm-args=js-chunk=...`.
    Off,
}

impl DiscoverChunks {
    /// Canonical CLI spelling of this chunk discovery mode (`"auto"`, `"on"`, or `"off"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    /// Parse a chunk discovery mode from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }
}

impl fmt::Display for DiscoverChunks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// File extension used for code-split chunks (`js-chunk-ext=<js|mjs>`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum ChunkExt {
    #[default]
    Js,
    Mjs,
}

impl ChunkExt {
    /// Canonical CLI spelling of this chunk extension (`"js"` or `"mjs"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Js => "js",
            Self::Mjs => "mjs",
        }
    }

    /// JavaScript chunk file extension without a leading dot (`"js"` or `"mjs"`).
    #[must_use]
    pub const fn js_ext(self) -> &'static str {
        self.as_str()
    }

    /// Matching TypeScript declaration file extension (`"d.ts"` or `"d.mts"`).
    #[must_use]
    pub const fn dts_ext(self) -> &'static str {
        match self {
            Self::Js => "d.ts",
            Self::Mjs => "d.mts",
        }
    }

    /// Parse a chunk extension from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "js" => Some(Self::Js),
            "mjs" => Some(Self::Mjs),
            _ => None,
        }
    }
}

impl fmt::Display for ChunkExt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target panic strategy (`-Cpanic=unwind` on `mires32-unwind` or `-Cpanic=abort` on `wasm32`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum PanicMode {
    /// `-Cpanic=unwind` on `targets/mires32-unwind.json` (default).
    #[default]
    Unwind,
    /// `-Cpanic=abort` on `wasm32-unknown-unknown`.
    Abort,
}

impl PanicMode {
    /// Canonical CLI spelling of this panic mode (`"unwind"` or `"abort"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unwind => "unwind",
            Self::Abort => "abort",
        }
    }

    /// Rust target name under the sysroot (`"mires32-unwind"` or `"wasm32-unknown-unknown"`).
    #[must_use]
    pub const fn target_name(self) -> &'static str {
        match self {
            Self::Unwind => "mires32-unwind",
            Self::Abort => "wasm32-unknown-unknown",
        }
    }

    /// Value to set on `JSC_PANIC` for child processes (`None` removes an inherited variable).
    #[must_use]
    pub const fn env_value(self) -> Option<&'static str> {
        match self {
            Self::Unwind => None,
            Self::Abort => Some("abort"),
        }
    }

    /// Parse an explicit panic mode string (`"unwind"` or `"abort"`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "unwind" => Some(Self::Unwind),
            "abort" => Some(Self::Abort),
            _ => None,
        }
    }

    /// Parse an optional `JSC_PANIC` environment variable value (`None` or `""` defaults to
    /// [`PanicMode::Unwind`]).
    #[must_use]
    pub fn parse_env(value: Option<&str>) -> Option<Self> {
        match value {
            None | Some("" | "unwind") => Some(Self::Unwind),
            Some("abort") => Some(Self::Abort),
            Some(_) => None,
        }
    }
}

impl fmt::Display for PanicMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Panic message formatting mode (`--panic-fmt minimal|full`).
///
/// Release profiles default to [`PanicFmt::Minimal`] to eliminate `core::fmt::Formatter`
/// from stdlib panic paths, while `dev` builds default to [`PanicFmt::Full`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum PanicFmt {
    /// Strip `core::fmt::Formatter` from stdlib panic paths (`--cfg mires_panic_fmt_minimal`).
    Minimal,
    /// Preserve full formatted panic messages (e.g. `panic!("{x}")` and `Result::unwrap` payloads).
    Full,
}

impl PanicFmt {
    /// Canonical CLI spelling (`"minimal"` or `"full"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Full => "full",
        }
    }

    /// Parse a panic formatting mode from its CLI spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "minimal" => Some(Self::Minimal),
            "full" => Some(Self::Full),
            _ => None,
        }
    }

    /// Profile default: [`PanicFmt::Full`] in `dev`, [`PanicFmt::Minimal`] in release profiles.
    #[must_use]
    pub const fn default_for_profile(profile: Profile) -> Self {
        match profile {
            Profile::Dev => Self::Full,
            Profile::ReleaseFast | Profile::ReleaseSpeed | Profile::ReleaseSize => Self::Minimal,
        }
    }
}

impl fmt::Display for PanicFmt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How aggressively emitted JavaScript is minified (`js-minify` / `--minify`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum MinifyMode {
    /// Readable output with original local and item names.
    #[default]
    Off,
    /// Compact printing and shortened local names; top-level item names are preserved so a
    /// profile or grep still names Rust items.
    Locals,
    /// Compact printing, shortened local names, and link-time item renaming.
    #[cfg_attr(feature = "serde", serde(rename = "on"))]
    All,
}

impl MinifyMode {
    /// Canonical CLI and backend spelling (`"off"`, `"locals"`, or `"on"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Locals => "locals",
            Self::All => "on",
        }
    }

    /// Parse a minification mode from its CLI or backend spelling (`"off"`, `"locals"`, or `"on"`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "locals" => Some(Self::Locals),
            "on" => Some(Self::All),
            _ => None,
        }
    }

    /// Whether compact printing and local minification are active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether link-time item renaming is also active.
    #[must_use]
    pub const fn renames_items(self) -> bool {
        matches!(self, Self::All)
    }
}

impl fmt::Display for MinifyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// JavaScript syntax ceiling used by the printer and linker (`js-ecma-target=<2018|2020|latest>`).
///
/// Constrains emitted syntax only (BigInt literals and ES2021 logical assignments); host runtime
/// globals such as `BigInt`, `globalThis`, `queueMicrotask`, and `TextEncoder` depend on the
/// target engine.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EcmaTarget {
    /// ES2018 syntax ceiling: emits `BigInt("...")` calls and lowers `&&=` / `||=`.
    #[cfg_attr(feature = "serde", serde(rename = "2018", alias = "es2018"))]
    Es2018,
    /// ES2020 syntax ceiling: emits native `0n` BigInt literals while still lowering ES2021 `&&=` / `||=`.
    #[cfg_attr(feature = "serde", serde(rename = "2020", alias = "es2020"))]
    Es2020,
    /// Latest ECMAScript syntax (native `0n` BigInt literals and `&&=` / `||=`).
    #[default]
    #[cfg_attr(feature = "serde", serde(rename = "latest"))]
    Latest,
}

impl EcmaTarget {
    /// Canonical CLI and backend spelling (`"2018"`, `"2020"`, or `"latest"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Es2018 => "2018",
            Self::Es2020 => "2020",
            Self::Latest => "latest",
        }
    }

    /// `-Cllvm-args` spelling of this syntax ceiling (`"js-ecma-target=..."`).
    #[must_use]
    pub const fn backend_arg(self) -> &'static str {
        match self {
            Self::Es2018 => "js-ecma-target=2018",
            Self::Es2020 => "js-ecma-target=2020",
            Self::Latest => "js-ecma-target=latest",
        }
    }

    /// Parse an ECMAScript target from its CLI, metadata, or backend spelling.
    ///
    /// Accepts `"2018"` / `"es2018"`, `"2020"` / `"es2020"`, and `"latest"`.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "2018" | "es2018" => Some(Self::Es2018),
            "2020" | "es2020" => Some(Self::Es2020),
            "latest" => Some(Self::Latest),
            _ => None,
        }
    }

    /// Profile default syntax ceiling:
    /// `Dev` -> `Latest`, `ReleaseFast`/`ReleaseSpeed` -> `Es2020`, `ReleaseSize` -> `Es2018`.
    #[must_use]
    pub const fn default_for_profile(profile: Profile) -> Self {
        match profile {
            Profile::Dev => Self::Latest,
            Profile::ReleaseFast | Profile::ReleaseSpeed => Self::Es2020,
            Profile::ReleaseSize => Self::Es2018,
        }
    }

    /// Whether native ES2020 BigInt literals (`0n`) may be emitted directly.
    #[must_use]
    pub const fn supports_bigint_literals(self) -> bool {
        !matches!(self, Self::Es2018)
    }

    /// Whether ES2021 logical assignment operators (`&&=`, `||=`) may be emitted directly.
    #[must_use]
    pub const fn supports_logical_assignment(self) -> bool {
        matches!(self, Self::Latest)
    }
}

impl fmt::Display for EcmaTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Rust language edition supported for standalone single-file compilation (`--edition`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Edition {
    /// Rust 2021 edition (default).
    #[default]
    #[cfg_attr(feature = "serde", serde(rename = "2021"))]
    E2021,
    /// Rust 2024 edition.
    #[cfg_attr(feature = "serde", serde(rename = "2024"))]
    E2024,
}

impl Edition {
    /// Canonical CLI spelling (`"2021"` or `"2024"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E2021 => "2021",
            Self::E2024 => "2024",
        }
    }

    /// Parse a Rust edition from its CLI spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "2021" => Some(Self::E2021),
            "2024" => Some(Self::E2024),
            _ => None,
        }
    }
}

impl fmt::Display for Edition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<Edition> for String {
    fn from(edition: Edition) -> Self {
        edition.as_str().to_owned()
    }
}

/// Deployment entry/chunk role shared across CLI options, linker manifests, and JSON IPC.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum EntryRole {
    /// Primary application entry module.
    #[default]
    Main,
    /// Dedicated Web Worker entry module.
    Worker,
    /// Lazy-loaded interactive island chunk.
    Island,
    /// Server/RPC procedure chunk.
    Procedure,
    /// Shared module holding items deduplicated across multiple chunks.
    Shared,
}

/// Alias for [`EntryRole`] in chunk-oriented APIs.
pub type ChunkRole = EntryRole;

impl EntryRole {
    /// Canonical kebab-case wire spelling (`"main"`, `"worker"`, `"island"`, `"procedure"`, `"shared"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Worker => "worker",
            Self::Island => "island",
            Self::Procedure => "procedure",
            Self::Shared => "shared",
        }
    }

    /// Parse a deployment entry role from its wire/CLI spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "main" => Some(Self::Main),
            "worker" => Some(Self::Worker),
            "island" => Some(Self::Island),
            "procedure" => Some(Self::Procedure),
            "shared" => Some(Self::Shared),
            _ => None,
        }
    }
}

impl fmt::Display for EntryRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated `rustc -Copt-level` override for sysroot compilation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RustOptLevel {
    /// `-Copt-level=0`
    #[cfg_attr(feature = "serde", serde(rename = "0"))]
    O0,
    /// `-Copt-level=1`
    #[cfg_attr(feature = "serde", serde(rename = "1"))]
    O1,
    /// `-Copt-level=2`
    #[cfg_attr(feature = "serde", serde(rename = "2"))]
    O2,
    /// `-Copt-level=3`
    #[cfg_attr(feature = "serde", serde(rename = "3"))]
    O3,
    /// `-Copt-level=s`
    #[cfg_attr(feature = "serde", serde(rename = "s"))]
    Os,
    /// `-Copt-level=z`
    #[cfg_attr(feature = "serde", serde(rename = "z"))]
    Oz,
}

impl RustOptLevel {
    /// Canonical `rustc -Copt-level` value (`"0"`, `"1"`, `"2"`, `"3"`, `"s"`, or `"z"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::O0 => "0",
            Self::O1 => "1",
            Self::O2 => "2",
            Self::O3 => "3",
            Self::Os => "s",
            Self::Oz => "z",
        }
    }

    /// Parse a `rustc -Copt-level` string.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "0" => Some(Self::O0),
            "1" => Some(Self::O1),
            "2" => Some(Self::O2),
            "3" => Some(Self::O3),
            "s" => Some(Self::Os),
            "z" => Some(Self::Oz),
            _ => None,
        }
    }
}

impl fmt::Display for RustOptLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical prebuilt sysroot manifest key including explicit panic formatting
/// (`"<profile>:<panic>:<panic_fmt>"`).
#[must_use]
pub fn prebuilt_sysroot_key(profile: Profile, panic: PanicMode, panic_fmt: PanicFmt) -> String {
    format!(
        "{}:{}:{}",
        profile.as_str(),
        panic.as_str(),
        panic_fmt.as_str()
    )
}

/// Backend `-Cllvm-args` option keys that can change what an emitted object file contains.
///
/// With JIR-S bodies lowered at link time, no valid `-Cllvm-args` option is emit-affecting; only
/// unrecognized `js-profile=<value>` values survive normalization so typos cannot silently share
/// a cached sysroot. Must stay in lockstep with `scripts/sysroot-cache.sh`.
pub const EMIT_AFFECTING: &[&str] = &[];

/// Normalize emit-affecting backend options into canonical spelling.
///
/// Matches `scripts/sysroot-cache.sh`'s `jsc_normalize_emit_args` and `rcgjs-object`'s object
/// header compatibility check.
#[must_use]
pub fn normalized_emit_args(args: &[String]) -> String {
    normalize_emit_tokens(args.iter().map(String::as_str))
}

/// Whitespace-separated variant of [`normalized_emit_args`] for raw option strings.
#[must_use]
pub fn normalized_emit_args_str(raw: &str) -> String {
    normalize_emit_tokens(raw.split_whitespace())
}

fn normalize_emit_tokens<'a, I>(tokens: I) -> String
where
    I: IntoIterator<Item = &'a str>,
{
    let mut by_key: BTreeMap<&'a str, &'a str> = BTreeMap::new();
    for arg in tokens {
        if let Some(value) = arg.strip_prefix("js-profile=") {
            if Profile::parse(value).is_none() {
                by_key.insert("js-profile", value);
            }
        }
    }

    by_key
        .into_iter()
        .map(|(key, value)| {
            if value.is_empty() {
                key.to_owned()
            } else {
                format!("{key}={value}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns `true` when `name` is a valid ASCII Rust `cfg` identifier.
#[must_use]
pub fn is_valid_cfg_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Reason a candidate `--cfg` specification was rejected by [`CfgSpec::parse`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum CfgSpecError {
    /// Specification was empty or whitespace-only.
    Empty,
    /// Identifier key was not a valid ASCII Rust identifier.
    InvalidKey(String),
    /// Key-value specification had an empty value after `=`.
    EmptyValue(String),
    /// Key-value specification contained whitespace inside the value.
    WhitespaceInValue(String),
}

impl fmt::Display for CfgSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("cfg specification must not be empty"),
            Self::InvalidKey(raw) => write!(
                f,
                "invalid cfg specification `{raw}` (expected `<ident>` or `<ident>=\"<value>\"`)"
            ),
            Self::EmptyValue(raw) => write!(
                f,
                "invalid cfg specification `{raw}` (expected non-empty value after `=`)"
            ),
            Self::WhitespaceInValue(raw) => write!(
                f,
                "invalid cfg specification `{raw}`: whitespace inside cfg value is not supported"
            ),
        }
    }
}

impl std::error::Error for CfgSpecError {}

/// Canonical validated Rust `--cfg` specification: either a bare flag (`client_mode`) or a
/// key-value pair (`mode="csr"`).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "String", into = "String"))]
pub enum CfgSpec {
    /// Bare boolean cfg flag (e.g., `client_mode`).
    Flag(String),
    /// Key-value cfg pair (e.g., `mode="csr"`).
    KeyValue { key: String, value: String },
}

impl CfgSpec {
    /// Validate and normalize a `--cfg` specification (either `<ident>` or `<ident>=<value>`).
    ///
    /// # Errors
    ///
    /// Returns [`CfgSpecError`] if `raw` is empty, has an invalid ASCII Rust identifier key,
    /// omits the value after `=`, or contains whitespace inside the value.
    pub fn parse(raw: &str) -> Result<Self, CfgSpecError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CfgSpecError::Empty);
        }
        if let Some((key, value)) = trimmed.split_once('=') {
            let key = key.trim();
            let value = value.trim();
            if !is_valid_cfg_ident(key) {
                return Err(CfgSpecError::InvalidKey(raw.to_owned()));
            }
            if value.is_empty() {
                return Err(CfgSpecError::EmptyValue(raw.to_owned()));
            }
            if value.chars().any(char::is_whitespace) {
                return Err(CfgSpecError::WhitespaceInValue(raw.to_owned()));
            }
            Ok(Self::KeyValue {
                key: key.to_owned(),
                value: value.to_owned(),
            })
        } else if is_valid_cfg_ident(trimmed) {
            Ok(Self::Flag(trimmed.to_owned()))
        } else {
            Err(CfgSpecError::InvalidKey(raw.to_owned()))
        }
    }

    /// Borrow the cfg identifier key.
    #[must_use]
    pub fn key(&self) -> &str {
        match self {
            Self::Flag(key) | Self::KeyValue { key, .. } => key,
        }
    }

    /// Borrow the cfg value for key-value specs (`None` for bare flags).
    #[must_use]
    pub fn value(&self) -> Option<&str> {
        match self {
            Self::Flag(_) => None,
            Self::KeyValue { value, .. } => Some(value),
        }
    }

    /// Derive the matching `rustc --check-cfg=<expr>` expression (`cfg(k)` or
    /// `cfg(k,values(any()))`).
    #[must_use]
    pub fn check_cfg_expr(&self) -> String {
        match self {
            Self::Flag(key) => format!("cfg({key})"),
            Self::KeyValue { key, .. } => format!("cfg({key},values(any()))"),
        }
    }

    /// Format this cfg specification into its normalized `--cfg` value string.
    #[must_use]
    pub fn to_spec_string(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for CfgSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flag(key) => f.write_str(key),
            Self::KeyValue { key, value } => write!(f, "{key}={value}"),
        }
    }
}

impl FromStr for CfgSpec {
    type Err = CfgSpecError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for CfgSpec {
    type Error = CfgSpecError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<CfgSpec> for String {
    fn from(spec: CfgSpec) -> Self {
        spec.to_string()
    }
}

/// Derive a `rustc --check-cfg=<expr>` expression for a cfg specification (either `<ident>` or
/// `<ident>="<value>"`) so crates using `#[cfg(...)]` emit zero `unexpected_cfgs` warnings.
///
/// Returns `None` if the cfg specification is invalid.
#[must_use]
pub fn check_cfg_expr(spec: &str) -> Option<String> {
    CfgSpec::parse(spec).ok().map(|cfg| cfg.check_cfg_expr())
}

fn should_scrub_env_key(name: &str) -> bool {
    name.starts_with("CARGO")
        || name.starts_with("MIRES_WRAPPER_")
        || matches!(
            name,
            "MIRES_RUSTC_WRAPPER"
                | "RUSTC"
                | "RUSTC_WRAPPER"
                | "RUSTC_WORKSPACE_WRAPPER"
                | "RUSTUP_TOOLCHAIN"
                | "RUSTFLAGS"
        )
}

/// Remove Cargo, rustc, rustup, and Mires wrapper environment variables that would interfere with
/// nested toolchain or Cargo invocations.
pub fn scrub_cargo_env(cmd: &mut Command) {
    for (key, _) in env::vars_os() {
        let name = key.to_string_lossy();
        if should_scrub_env_key(&name) {
            cmd.env_remove(&key);
        }
    }
}

/// Platform-appropriate codegen backend dylib filename for a Rust `std::env::consts::OS` name.
#[must_use]
pub fn dylib_filename_for_os(os: &str) -> Option<&'static str> {
    match os {
        "macos" => Some("librustc_codegen_mires.dylib"),
        "linux" => Some("librustc_codegen_mires.so"),
        "windows" => Some("rustc_codegen_mires.dll"),
        _ => None,
    }
}

/// Platform-appropriate codegen backend dylib filename for the current host OS.
#[must_use]
pub fn current_dylib_filename() -> Option<&'static str> {
    dylib_filename_for_os(env::consts::OS)
}

/// Parse the `channel = "..."` entry out of a `rust-toolchain.toml` document.
///
/// Ignores `#` comments, strips surrounding single or double quotes, and returns the first
/// non-empty channel value found.
#[must_use]
pub fn parse_toolchain_channel(toml: &str) -> Option<String> {
    for line in toml.lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() == "channel" {
            let trimmed = value.trim().trim_matches('"').trim_matches('\'');
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_round_trips_and_aliases() {
        for (profile, name, arg, release) in [
            (Profile::Dev, "dev", "js-profile=dev", false),
            (
                Profile::ReleaseFast,
                "release-fast",
                "js-profile=release-fast",
                true,
            ),
            (
                Profile::ReleaseSpeed,
                "release-speed",
                "js-profile=release-speed",
                true,
            ),
            (
                Profile::ReleaseSize,
                "release-size",
                "js-profile=release-size",
                true,
            ),
        ] {
            assert_eq!(profile.as_str(), name);
            assert_eq!(profile.to_string(), name);
            assert_eq!(profile.backend_arg(), arg);
            assert_eq!(profile.is_release(), release);
            assert_eq!(Profile::parse(name), Some(profile));
        }
        assert_eq!(Profile::parse("fast-release"), Some(Profile::ReleaseFast));
        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-balanced"), None);
        assert_eq!(Profile::parse("report"), None);
        assert_eq!(Profile::parse(""), None);
    }

    #[test]
    fn modules_runtime_discover_chunk_ext_and_panic_round_trip() {
        for (format, name, ext) in [
            (Modules::Esm, "esm", "mjs"),
            (Modules::Script, "script", "js"),
        ] {
            assert_eq!(format.as_str(), name);
            assert_eq!(format.to_string(), name);
            assert_eq!(format.extension(), ext);
            assert_eq!(Modules::parse(name), Some(format));
        }
        assert_eq!(Modules::parse("cjs"), None);

        assert_eq!(RuntimeMode::default(), RuntimeMode::External);
        for (mode, name) in [
            (RuntimeMode::External, "external"),
            (RuntimeMode::Inline, "inline"),
            (RuntimeMode::None, "none"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(mode.to_string(), name);
            assert_eq!(RuntimeMode::parse(name), Some(mode));
        }
        assert_eq!(RuntimeMode::parse("auto"), None);

        assert_eq!(DiscoverChunks::default(), DiscoverChunks::Auto);
        for (mode, name) in [
            (DiscoverChunks::Auto, "auto"),
            (DiscoverChunks::On, "on"),
            (DiscoverChunks::Off, "off"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(mode.to_string(), name);
            assert_eq!(DiscoverChunks::parse(name), Some(mode));
        }
        assert_eq!(DiscoverChunks::parse("maybe"), None);

        assert_eq!(ChunkExt::default(), ChunkExt::Js);
        for (ext, name, dts) in [
            (ChunkExt::Js, "js", "d.ts"),
            (ChunkExt::Mjs, "mjs", "d.mts"),
        ] {
            assert_eq!(ext.as_str(), name);
            assert_eq!(ext.js_ext(), name);
            assert_eq!(ext.dts_ext(), dts);
            assert_eq!(ext.to_string(), name);
            assert_eq!(ChunkExt::parse(name), Some(ext));
        }
        assert_eq!(ChunkExt::parse("cjs"), None);

        assert_eq!(PanicMode::default(), PanicMode::Unwind);
        assert_eq!(PanicMode::Unwind.as_str(), "unwind");
        assert_eq!(PanicMode::Unwind.to_string(), "unwind");
        assert_eq!(PanicMode::Unwind.target_name(), "mires32-unwind");
        assert_eq!(PanicMode::Unwind.env_value(), None);
        assert_eq!(PanicMode::Abort.as_str(), "abort");
        assert_eq!(PanicMode::Abort.to_string(), "abort");
        assert_eq!(PanicMode::Abort.target_name(), "wasm32-unknown-unknown");
        assert_eq!(PanicMode::Abort.env_value(), Some("abort"));
        assert_eq!(PanicMode::parse("unwind"), Some(PanicMode::Unwind));
        assert_eq!(PanicMode::parse("abort"), Some(PanicMode::Abort));
        assert_eq!(PanicMode::parse(""), None);
        assert_eq!(PanicMode::parse_env(None), Some(PanicMode::Unwind));
        assert_eq!(PanicMode::parse_env(Some("")), Some(PanicMode::Unwind));
        assert_eq!(
            PanicMode::parse_env(Some("unwind")),
            Some(PanicMode::Unwind)
        );
        assert_eq!(PanicMode::parse_env(Some("abort")), Some(PanicMode::Abort));
        assert_eq!(PanicMode::parse_env(Some("Unwind")), None);

        assert_eq!(PanicFmt::Minimal.as_str(), "minimal");
        assert_eq!(PanicFmt::Minimal.to_string(), "minimal");
        assert_eq!(PanicFmt::Full.as_str(), "full");
        assert_eq!(PanicFmt::Full.to_string(), "full");
        assert_eq!(PanicFmt::parse("minimal"), Some(PanicFmt::Minimal));
        assert_eq!(PanicFmt::parse("full"), Some(PanicFmt::Full));
        assert_eq!(PanicFmt::parse("other"), None);
        assert_eq!(PanicFmt::default_for_profile(Profile::Dev), PanicFmt::Full);
        assert_eq!(
            PanicFmt::default_for_profile(Profile::ReleaseFast),
            PanicFmt::Minimal
        );
        assert_eq!(
            PanicFmt::default_for_profile(Profile::ReleaseSpeed),
            PanicFmt::Minimal
        );
        assert_eq!(
            PanicFmt::default_for_profile(Profile::ReleaseSize),
            PanicFmt::Minimal
        );

        assert_eq!(MinifyMode::default(), MinifyMode::Off);
        for (mode, name, enabled, renames) in [
            (MinifyMode::Off, "off", false, false),
            (MinifyMode::Locals, "locals", true, false),
            (MinifyMode::All, "on", true, true),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(mode.to_string(), name);
            assert_eq!(mode.is_enabled(), enabled);
            assert_eq!(mode.renames_items(), renames);
            assert_eq!(MinifyMode::parse(name), Some(mode));
        }
        assert_eq!(MinifyMode::parse("ultra"), None);

        assert_eq!(EcmaTarget::default(), EcmaTarget::Latest);
        for (target, name, arg, bigint_lit, logical_assign) in [
            (
                EcmaTarget::Es2018,
                "2018",
                "js-ecma-target=2018",
                false,
                false,
            ),
            (
                EcmaTarget::Es2020,
                "2020",
                "js-ecma-target=2020",
                true,
                false,
            ),
            (
                EcmaTarget::Latest,
                "latest",
                "js-ecma-target=latest",
                true,
                true,
            ),
        ] {
            assert_eq!(target.as_str(), name);
            assert_eq!(target.to_string(), name);
            assert_eq!(target.backend_arg(), arg);
            assert_eq!(target.supports_bigint_literals(), bigint_lit);
            assert_eq!(target.supports_logical_assignment(), logical_assign);
            assert_eq!(EcmaTarget::parse(name), Some(target));
        }
        assert_eq!(EcmaTarget::parse("es2018"), Some(EcmaTarget::Es2018));
        assert_eq!(EcmaTarget::parse("es2020"), Some(EcmaTarget::Es2020));
        assert_eq!(EcmaTarget::parse("2021"), None);
        assert_eq!(EcmaTarget::parse("ES2020"), None);
        assert_eq!(EcmaTarget::parse(""), None);
        assert_eq!(
            EcmaTarget::default_for_profile(Profile::Dev),
            EcmaTarget::Latest
        );
        assert_eq!(
            EcmaTarget::default_for_profile(Profile::ReleaseFast),
            EcmaTarget::Es2020
        );
        assert_eq!(
            EcmaTarget::default_for_profile(Profile::ReleaseSpeed),
            EcmaTarget::Es2020
        );
        assert_eq!(
            EcmaTarget::default_for_profile(Profile::ReleaseSize),
            EcmaTarget::Es2018
        );

        assert_eq!(
            prebuilt_sysroot_key(Profile::ReleaseSpeed, PanicMode::Abort, PanicFmt::Minimal),
            "release-speed:abort:minimal"
        );
    }

    #[test]
    fn normalized_emit_args_keeps_unknown_profiles() {
        assert_eq!(normalized_emit_args(&[]), "");
        for profile in [
            "dev",
            "release",
            "release-fast",
            "fast-release",
            "release-speed",
            "release-size",
        ] {
            let args = vec![
                "js-minify=on".to_owned(),
                format!("js-profile={profile}"),
                "js-opt=on".to_owned(),
                "js-modules=esm".to_owned(),
            ];
            assert_eq!(normalized_emit_args(&args), "", "{profile}");
            assert_eq!(
                normalized_emit_args_str(&format!("js-profile={profile} js-opt=on")),
                "",
                "{profile}"
            );
        }

        assert_eq!(
            normalized_emit_args_str("js-profile=unknown js-opt=on"),
            "js-profile=unknown"
        );
        assert_eq!(
            normalized_emit_args(&["js-profile=future".to_owned()]),
            "js-profile=future"
        );
    }

    #[test]
    fn cfg_ident_and_check_cfg_expr_validate_specs() {
        assert!(is_valid_cfg_ident("mires"));
        assert!(is_valid_cfg_ident("_private_1"));
        assert!(!is_valid_cfg_ident(""));
        assert!(!is_valid_cfg_ident("1abc"));
        assert!(!is_valid_cfg_ident("foo-bar"));

        assert_eq!(
            check_cfg_expr("topcoat_client").as_deref(),
            Some("cfg(topcoat_client)")
        );
        assert_eq!(
            check_cfg_expr(" mode = \"csr\" ").as_deref(),
            Some("cfg(mode,values(any()))")
        );
        assert_eq!(check_cfg_expr("123bad"), None);
        assert_eq!(check_cfg_expr("bad-key=\"v\""), None);
        assert_eq!(check_cfg_expr(""), None);

        let flag = CfgSpec::parse(" topcoat_client ").unwrap();
        assert_eq!(flag, CfgSpec::Flag("topcoat_client".to_owned()));
        assert_eq!(flag.key(), "topcoat_client");
        assert_eq!(flag.value(), None);
        assert_eq!(flag.to_string(), "topcoat_client");
        assert_eq!(flag.check_cfg_expr(), "cfg(topcoat_client)");

        let kv = CfgSpec::parse(" mode = \"csr\" ").unwrap();
        assert_eq!(
            kv,
            CfgSpec::KeyValue {
                key: "mode".to_owned(),
                value: "\"csr\"".to_owned(),
            }
        );
        assert_eq!(kv.key(), "mode");
        assert_eq!(kv.value(), Some("\"csr\""));
        assert_eq!(kv.to_string(), "mode=\"csr\"");
        assert_eq!(kv.check_cfg_expr(), "cfg(mode,values(any()))");

        assert_eq!(CfgSpec::parse("   "), Err(CfgSpecError::Empty));
        assert!(matches!(
            CfgSpec::parse("123bad"),
            Err(CfgSpecError::InvalidKey(_))
        ));
        assert!(matches!(
            CfgSpec::parse("mode="),
            Err(CfgSpecError::EmptyValue(_))
        ));
        assert!(matches!(
            CfgSpec::parse("mode=\"a b\""),
            Err(CfgSpecError::WhitespaceInValue(_))
        ));
    }

    #[test]
    fn scrub_env_matches_cargo_rustc_and_mires_wrapper_vars() {
        for var in [
            "CARGO",
            "CARGO_HOME",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS",
            "MIRES_WRAPPER_ACTIVE",
            "MIRES_WRAPPER_MODE",
            "MIRES_RUSTC_WRAPPER",
            "RUSTC",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "RUSTUP_TOOLCHAIN",
            "RUSTFLAGS",
        ] {
            assert!(should_scrub_env_key(var), "expected `{var}` to be scrubbed");
        }
        for var in ["PATH", "HOME", "MIRES_ROOT", "MIRES_HOME", "JSC_PANIC"] {
            assert!(
                !should_scrub_env_key(var),
                "expected `{var}` NOT to be scrubbed"
            );
        }
    }

    #[test]
    fn dylib_filename_maps_supported_oses() {
        assert_eq!(
            dylib_filename_for_os("macos"),
            Some("librustc_codegen_mires.dylib")
        );
        assert_eq!(
            dylib_filename_for_os("linux"),
            Some("librustc_codegen_mires.so")
        );
        assert_eq!(
            dylib_filename_for_os("windows"),
            Some("rustc_codegen_mires.dll")
        );
        assert_eq!(dylib_filename_for_os("plan9"), None);
        assert_eq!(
            current_dylib_filename(),
            dylib_filename_for_os(env::consts::OS)
        );
    }

    #[test]
    fn parse_toolchain_channel_handles_comments_and_quotes() {
        let toml = "\
# channel = \"stable\"
[toolchain]
channel = \"nightly-2026-07-27\" # pinned
profile = \"minimal\"
";
        assert_eq!(
            parse_toolchain_channel(toml).as_deref(),
            Some("nightly-2026-07-27")
        );
        assert_eq!(
            parse_toolchain_channel("channel = 'nightly-2026-01-01'").as_deref(),
            Some("nightly-2026-01-01")
        );
        assert_eq!(parse_toolchain_channel(""), None);
        assert_eq!(parse_toolchain_channel("# channel = \"nightly\"\n"), None);
        assert_eq!(parse_toolchain_channel("channel = \"\"\n"), None);
    }

    #[cfg(feature = "sysroot")]
    #[test]
    fn sysroot_digests_are_deterministic_and_ignore_hidden_files() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "mires-config-sysroot-test-{}-{nanos}",
            std::process::id()
        ));
        let patches = root.join("patches");
        let crate_src = root.join("mires-std/src/nested");
        fs::create_dir_all(&patches).unwrap();
        fs::create_dir_all(&crate_src).unwrap();

        // Missing or empty patches directory hashes `none\n`.
        assert_eq!(
            patches_digest(&root.join("missing")).unwrap(),
            sha256_bytes(b"none\n")
        );
        assert_eq!(patches_digest(&patches).unwrap(), sha256_bytes(b"none\n"));

        fs::write(patches.join("02-b.patch"), b"patch-b\n").unwrap();
        fs::write(patches.join("01-a.patch"), b"patch-a\n").unwrap();
        fs::write(patches.join(".hidden.patch"), b"ignored\n").unwrap();
        fs::write(patches.join("README.md"), b"ignored\n").unwrap();

        let h_a = sha256_file(&patches.join("01-a.patch")).unwrap();
        let h_b = sha256_file(&patches.join("02-b.patch")).unwrap();
        assert_eq!(h_a, sha256_bytes(b"patch-a\n"));
        let expected_patches =
            sha256_bytes(format!("01-a.patch {h_a}\n02-b.patch {h_b}\n").as_bytes());
        assert_eq!(patches_digest(&patches).unwrap(), expected_patches);

        let manifest = root.join("mires-std/Cargo.toml");
        let lib_rs = root.join("mires-std/src/lib.rs");
        let mod_rs = crate_src.join("mod.rs");
        fs::write(&manifest, b"[package]\nname = \"std\"\n").unwrap();
        fs::write(&lib_rs, b"pub fn a() {}\n").unwrap();
        fs::write(&mod_rs, b"pub fn b() {}\n").unwrap();
        fs::write(crate_src.join("notes.txt"), b"ignored\n").unwrap();

        let expected_crate = sha256_bytes(
            format!(
                "Cargo.toml {}\nsrc/lib.rs {}\nsrc/nested/mod.rs {}\n",
                sha256_file(&manifest).unwrap(),
                sha256_file(&lib_rs).unwrap(),
                sha256_file(&mod_rs).unwrap(),
            )
            .as_bytes(),
        );
        assert_eq!(
            mires_crate_digest(&root, "mires-std").unwrap(),
            expected_crate
        );
        assert_eq!(
            mires_crate_digest(&root, "nonexistent").unwrap(),
            sha256_bytes(b"none\n")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "sysroot")]
    #[test]
    fn sysroot_key_material_encodes_unwind_and_minimal_panic_fmt() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "mires-config-key-test-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(root.join("targets")).unwrap();
        let dylib = root.join("libbackend.dylib");
        let spec = root.join("targets/mires32-unwind.json");
        fs::write(&dylib, b"backend-bytes").unwrap();
        fs::write(&spec, b"{\"arch\":\"wasm32\"}").unwrap();

        let abort_full = format_sysroot_key_material(
            &SysrootKeyInput {
                sources_root: &root,
                dylib_path: &dylib,
                channel: "nightly-2026-07-27",
                panic_target: PanicTarget::Abort,
                panic_fmt: PanicFmt::Full,
                emit_args_raw: "js-profile=dev",
                rust_opt_level: None,
            },
            "rustc 1.90.0-nightly",
        )
        .unwrap();
        assert!(abort_full.contains("cache-format=1\n"));
        assert!(abort_full.contains("target=wasm32-unknown-unknown\n"));
        assert!(abort_full.contains("rust-opt=default\n"));
        assert!(!abort_full.contains("panic=unwind"));
        assert!(!abort_full.contains("panic-fmt=minimal"));

        let unwind_minimal = format_sysroot_key_material(
            &SysrootKeyInput {
                sources_root: &root,
                dylib_path: &dylib,
                channel: "nightly-2026-07-27",
                panic_target: PanicTarget::Unwind {
                    target_spec: Some(&spec),
                },
                panic_fmt: PanicFmt::Minimal,
                emit_args_raw: "js-profile=release-speed",
                rust_opt_level: Some(RustOptLevel::O3),
            },
            "rustc 1.90.0-nightly",
        )
        .unwrap();
        assert!(unwind_minimal.contains("target=mires32-unwind\n"));
        assert!(unwind_minimal.contains("rust-opt=3\n"));
        assert!(unwind_minimal.contains("panic=unwind\n"));
        assert!(unwind_minimal.contains("target-spec="));
        assert!(unwind_minimal.contains("unwind-patches="));
        assert!(unwind_minimal.contains("panic-fmt=minimal\n"));

        let k1 = compute_sysroot_key(
            &SysrootKeyInput {
                sources_root: &root,
                dylib_path: &dylib,
                channel: "nightly-2026-07-27",
                panic_target: PanicTarget::Abort,
                panic_fmt: PanicFmt::Full,
                emit_args_raw: "",
                rust_opt_level: None,
            },
            "rustc 1.90.0-nightly",
        )
        .unwrap();
        assert_eq!(k1.as_str().len(), 64);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn config_enums_and_ipc_structs_implement_serde_traits() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

        assert_serde::<Profile>();
        assert_serde::<Modules>();
        assert_serde::<RuntimeMode>();
        assert_serde::<DiscoverChunks>();
        assert_serde::<ChunkExt>();
        assert_serde::<PanicMode>();
        assert_serde::<PanicFmt>();
        assert_serde::<MinifyMode>();
        assert_serde::<EcmaTarget>();
        assert_serde::<Edition>();
        assert_serde::<EntryRole>();
        assert_serde::<RustOptLevel>();
        assert_serde::<CfgSpec>();
        assert_serde::<SafeRelPath>();
        assert_serde::<Sha256Hex>();
        assert_serde::<JsonChunkInfo>();
        assert_serde::<BuildJsonOutput>();
        assert_serde::<CompileJsonOutput>();
        assert_eq!(IPC_JSON_SCHEMA, 1);
    }
}
