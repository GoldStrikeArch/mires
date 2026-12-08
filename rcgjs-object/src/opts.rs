//! Backend options, parsed out of `-Cllvm-args`.
//!
//! `-Cllvm-args` is the one channel a hot-plugged codegen backend gets for free: rustc collects
//! every occurrence into `sess.opts.cg.llvm_args`, splitting each on whitespace. Every option this
//! backend understands is spelled `js-<name>` or `js-<name>=<value>`:
//!
//! ```text
//! -Cllvm-args=js-names=readable   readable|mangled   how identifiers are spelled (naming.rs)
//! -Cllvm-args=js-root=NAME        repeatable         an extra DCE root, by emitted JS name
//! -Cllvm-args=js-structure=...    regions|trampoline how control flow is rebuilt
//! -Cllvm-args=js-queue=off        on|off             the expression queue
//! -Cllvm-args=js-switch=dtree     dtree|flat         how `SwitchInt` is spelled
//! -Cllvm-args=js-comments=on      on|off             per item header comments
//! -Cllvm-args=js-line-comments    flag               `// file.rs:LINE` location comments
//! -Cllvm-args=js-source-map=off   on|off             emit a source map beside the program
//! -Cllvm-args=js-emit-skip=PREFIX repeatable         hide items under a def path prefix
//! -Cllvm-args=js-scoped-lets      flag               declare a local where it is assigned
//! -Cllvm-args=js-minify=off       on|locals|off      rename and print for size (minify.rs)
//! -Cllvm-args=js-ecma-target=latest 2018|latest       emitted JavaScript syntax ceiling
//! -Cllvm-args=js-hoist-consts=off on|off             share repeated constants (cgu.rs)
//! -Cllvm-args=js-modules=script   esm|script         ES module or plain script (link.rs)
//! -Cllvm-args=js-runtime=external external|inline|none how the runtime shim is supplied (link.rs)
//! -Cllvm-args=js-shim-module=...  a module specifier where `__rt` is imported from
//! -Cllvm-args=js-entry-role=main main|worker|island|procedure|shared deployment role
//! -Cllvm-args=js-chunk-role=NAME:ROLE repeatable     declared role of a chunk root
//! -Cllvm-args=js-dom-module=...   a module specifier where the DOM runtime is imported from
//! -Cllvm-args=js-chunk=NAME:ENTRY repeatable         split the program per entry point (link.rs)
//! -Cllvm-args=js-chunk-shared=... a chunk name       where two chunks' common items go
//! -Cllvm-args=js-chunk-registry=off on|off           register each chunk's entry for a loader
//! -Cllvm-args=js-discover-chunks=auto auto|on|off    discover `#[js_export(chunk = ...)]` splits
//! -Cllvm-args=js-chunk-ext=js      js|mjs            file extension for split chunks (.js/.d.ts or .mjs/.d.mts)
//! -Cllvm-args=js-opt=off          off|on             whole-program optimizer mode
//! -Cllvm-args=js-thin-lto=auto    auto|on|off        partitioned ThinLTO linking (link-only)
//! -Cllvm-args=js-fast-dev=on      on|off             fast dev lowering path (link-only)
//! -Cllvm-args=js-dev-modules=off  on|off             unbundled per-partition ESM dev output (link-only)
//! -Cllvm-args=js-opt-passes=all   a comma list       developer-only optimizer pass mask
//! -Cllvm-args=js-opt-warnings=on  on|off             warn for reachable workspace misses
//! -Cllvm-args=js-opt-report=PATH  a file path        write the deterministic optimizer report
//! -Cllvm-args=js-workspace-root=PATH a directory     source allowed to produce opt warnings
//! -Cllvm-args=js-cache-dir=PATH    a directory       persistent linker cache directory
//! -Cllvm-args=js-cleanup=off      on|off             accepted compatibility no-op
//! -Cllvm-args=js-jir=on           on                 accepted compatibility no-op
//! -Cllvm-args=js-lane=jir         jir                accepted compatibility no-op
//! -Cllvm-args=js-lane-sidecar=off on|off             write the `.lane.json` sidecar beside output
//! -Cllvm-args=js-lane-report=PATH a file path        write the per item lane availability report
//! -Cllvm-args=js-lane-classes=all a comma list       the ItemClass flags the JIR lane may own
//! -Cllvm-args=js-lane-only=NAME   a comma list       lower only these items on the JIR lane
//! -Cllvm-args=js-jir-flat-abi=on    on|off          plan the JIR lane's flat direct-call ABI
//! -Cllvm-args=js-jir-typed-storage=off on|off       accepted compatibility no-op
//! -Cllvm-args=js-jir-ready-futures=off on|off       accepted compatibility no-op
//! -Cllvm-args=js-str=bytes        utf16|bytes        how a Rust `str` is held at run time (defaults to `bytes` across `dev` and release)
//! -Cllvm-args=js-opt-weight-alloc=24 an integer     the representation cost model's bytes per
//!                                                   allocation site
//! -Cllvm-args=js-jir-dump-conflicts=PATH a file path where a dedup conflict autopsy is written
//! -Cllvm-args=js-profile=dev      an alias bundle    dev|release|release-fast|release-speed|release-size
//!                                                    (see [`Profile`])
//! ```
//!
//! The value shown above is the default. `js-switch` and `js-dom-module` are parsed, validated and
//! stored but not yet consumed; every other live option is consumed by the backend or linker.
//! `js-lane-sidecar`, `js-lane-report`, `js-lane-classes`, `js-lane-only` and
//! `js-jir-dump-conflicts` are the JIR lane controls read by `jsc-link` at link time.
//!
//! `js-profile` is an **alias layer**, not a setting of its own: it is resolved before the
//! individual options are read, so a profile names a starting point and any flag spelled out
//! alongside it wins, wherever the two appear on the command line. See [`Profile`].
//!
//! An option is **emit-affecting** when it can change what an object file contains, which is what
//! makes it one that every object in a program has to agree on — the sysroot's `core` included.
//! With JIR-S bodies lowered at link time, only `js-names` is emit-affecting; `js-minify`,
//! `js-ecma-target`, `js-opt`, `js-str`, and the module options are all link-only. See
//! CONTRACT.md.
//!
//! `js-emit-skip` is the odd one out: it is validated here but *acted on by
//! `scripts/emit-test.sh`*, which filters the text the backend printed. It cannot be a backend
//! rule — an item left out of the program would be a `ReferenceError` at run time rather than a
//! tidier golden file, and every emit fixture is also run under node. Keeping the flag here is
//! what puts the skip list in the compile command a golden was baselined with.

use serde::{Deserialize, Serialize};

use std::path::{Component, Path, PathBuf};

use crate::jir::summary::ItemClass;

pub use mires_config::{ChunkExt, DiscoverChunks, Modules, Profile, RuntimeMode};

/// Whether whole-program optimizer analyses and rewrites are enabled.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OptimizerMode {
    /// Preserve the current lowering and collect no optimization metadata.
    Off,
    /// Apply every optimization whose safety proof succeeds.
    On,
}

impl OptimizerMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "on" => Some(Self::On),
            _ => None,
        }
    }
}

/// Partitioned ThinLTO linker mode (`js-thin-lto=<auto|on|off>`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum ThinLtoMode {
    /// Enable ThinLTO automatically for [`Profile::ReleaseFast`], and disable it otherwise.
    #[default]
    Auto,
    /// Enable ThinLTO whenever the optimizer is active (`js-opt=on`).
    On,
    /// Disable ThinLTO even under [`Profile::ReleaseFast`].
    Off,
}

impl ThinLtoMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }
}

pub use mires_config::MinifyMode;

/// How a Rust `str` is held at run time (`js-str`).
///
/// `Utf16` is CONTRACT.md's hybrid: a `&str` is a JavaScript string holding the UTF-16 text, and
/// every byte-level operation converts. `Bytes` makes it a **byte string**: a JavaScript string
/// whose code unit `i` is byte `i` of the UTF-8 text, so every unit is below 256, its `length` is
/// the Rust length and a byte offset is an index. Host text is UTF-8 encoded where it becomes a
/// Rust `str` and decoded where Rust text reaches the host.
///
/// `Bytes` is the universal default across `dev`, release, and unprofiled invocations;
/// `js-str=utf16` remains parseable as an explicit override.
///
/// Link-only: every `str` operation the lowering emits is chosen at link time on the JIR lane,
/// and nothing an object file carries depends on it, so it never joins the sysroot key.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum StrRepr {
    Utf16,
    #[default]
    Bytes,
}

impl StrRepr {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Utf16 => "utf16",
            Self::Bytes => "bytes",
        }
    }
}

/// Writes `profile`'s settings into `opts`, before any explicit option is read.
pub fn apply_profile(profile: Profile, opts: &mut RawOpts) {
    opts.apply_profile(profile);
}

/// One independently selectable optimizer pass, in compiler execution order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum OptimizerPass {
    Sroa,
    AstDce,
    FuturePoller,
    NativeRepresentations,
    LinkDedup,
}

impl OptimizerPass {
    pub const ORDERED: [Self; 5] = [
        Self::Sroa,
        Self::AstDce,
        Self::FuturePoller,
        Self::NativeRepresentations,
        Self::LinkDedup,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sroa => "sroa",
            Self::AstDce => "ast-dce",
            Self::FuturePoller => "future-poller",
            Self::NativeRepresentations => "native-representations",
            Self::LinkDedup => "link-dedup",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "sroa" => Some(Self::Sroa),
            "ast-dce" => Some(Self::AstDce),
            "future-poller" => Some(Self::FuturePoller),
            "native-representations" => Some(Self::NativeRepresentations),
            "link-dedup" => Some(Self::LinkDedup),
            _ => None,
        }
    }

    const fn bit(self) -> u8 {
        match self {
            Self::Sroa => 1 << 0,
            Self::AstDce => 1 << 1,
            Self::FuturePoller => 1 << 2,
            Self::NativeRepresentations => 1 << 3,
            Self::LinkDedup => 1 << 4,
        }
    }
}

/// The optimizer passes selected for one compilation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OptimizerPassMask(u8);

impl OptimizerPassMask {
    pub const NONE: Self = Self(0);

    pub const ALL: Self = Self(
        OptimizerPass::Sroa.bit()
            | OptimizerPass::AstDce.bit()
            | OptimizerPass::FuturePoller.bit()
            | OptimizerPass::NativeRepresentations.bit()
            | OptimizerPass::LinkDedup.bit(),
    );

    pub const fn contains(self, pass: OptimizerPass) -> bool {
        self.0 & pass.bit() != 0
    }

    /// Returns a copy of `self` with `pass` enabled.
    pub const fn with(self, pass: OptimizerPass) -> Self {
        Self(self.0 | pass.bit())
    }

    /// Returns a copy of `self` with `pass` disabled.
    pub const fn without(self, pass: OptimizerPass) -> Self {
        Self(self.0 & !pass.bit())
    }

    pub fn ordered(self) -> impl Iterator<Item = OptimizerPass> {
        OptimizerPass::ORDERED
            .into_iter()
            .filter(move |pass| self.contains(*pass))
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "all" => return Some(Self::ALL),
            "none" => return Some(Self::NONE),
            "" => return None,
            _ => {}
        }

        let mut mask = Self::NONE;
        for name in value.split(',') {
            let pass = OptimizerPass::parse(name)?;
            mask.0 |= pass.bit();
        }
        Some(mask)
    }

    /// Applies a `js-opt-passes=` value on top of `self`.
    ///
    /// Accepts absolute masks (`all`, `none`, or comma-separated pass names) as well as relative
    /// delta lists whose entries each start with `+` or `-` (for example `+link-dedup` to
    /// re-enable `link-dedup` on top of `js-profile=release-speed`).
    pub fn apply_spec(self, value: &str) -> Option<Self> {
        if value.is_empty() {
            return None;
        }
        if value.starts_with('+') || value.starts_with('-') {
            let mut mask = self;
            for token in value.split(',') {
                if let Some(name) = token.strip_prefix('+') {
                    mask = mask.with(OptimizerPass::parse(name)?);
                } else {
                    let name = token.strip_prefix('-')?;
                    mask = mask.without(OptimizerPass::parse(name)?);
                }
            }
            return Some(mask);
        }
        Self::parse(value)
    }
}

impl Default for OptimizerPassMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// How the backend spells the identifiers it invents.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NameStyle {
    /// A sanitized def path plus a hash suffix: `mini_core$print_i32$h1c0ffee...`.
    Readable,
    /// The raw v0 symbol name, as the spike emitted it. Kept for bisecting.
    Mangled,
}

/// How control flow is rebuilt from the CFG.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Structure {
    /// The structurizer's region tree.
    Regions,
    /// The `switch (bb)` trampoline.
    Trampoline,
}

/// The JavaScript syntax ceiling used by the printer.
///
/// `Es2018` constrains syntax only. It may still emit calls to later runtime facilities such as
/// `BigInt`, whose availability is a separate deployment requirement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum EcmaTarget {
    Es2018,
    #[default]
    Latest,
}

impl EcmaTarget {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Es2018 => "2018",
            Self::Latest => "latest",
        }
    }
}

/// Default allocation-site weight in minified-byte equivalents for the representation cost model.
pub const DEFAULT_WEIGHT_ALLOC: u64 = 24;

/// Emit-affecting backend options: every object file linked into one program (including sysroot
/// crates) must agree on these.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EmitOpts {
    pub names: NameStyle,
}

impl Default for EmitOpts {
    fn default() -> Self {
        Self {
            names: NameStyle::Readable,
        }
    }
}

/// ES module code-splitting and chunking configuration.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EsmConfig {
    /// Explicit deployment roles for named chunks; unspecified chunks are main entries.
    pub chunk_roles: Vec<(String, crate::artifact::EntryRole)>,
    /// The chunks to split the program into, as `(name, entry)` pairs in request order.
    ///
    /// Empty means one file.
    pub chunks: Vec<(String, String)>,
    /// The name of the chunk holding what two or more chunks both reach.
    pub shared_chunk: String,
    /// Whether each named chunk registers its entry in `globalThis.__rcgjsChunks`.
    #[serde(default)]
    pub chunk_registry: bool,
    /// Whether the linker auto-discovers `#[js_export(chunk = "...")]` splits.
    #[serde(default)]
    pub discover_chunks: DiscoverChunks,
    /// File extension for emitted code-split chunks (`.js`/`.d.ts` vs `.mjs`/`.d.mts`).
    #[serde(default)]
    pub chunk_ext: ChunkExt,
}

impl Default for EsmConfig {
    fn default() -> Self {
        Self {
            chunk_roles: Vec::new(),
            chunks: Vec::new(),
            shared_chunk: "shared".to_owned(),
            chunk_registry: false,
            discover_chunks: DiscoverChunks::Auto,
            chunk_ext: ChunkExt::Js,
        }
    }
}

/// Validated module format and (in ES module mode) code-splitting configuration.
///
/// Encoding `Script` versus `Esm` as a sum type makes plain-script programs with split chunks,
/// chunk roles, or `js-discover-chunks=on` unrepresentable at compile time.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum ModuleConfig {
    /// Plain script output (`js-modules=script`): no `import`/`export` syntax and no splitting.
    #[default]
    Script,
    /// ES module output (`js-modules=esm`), supporting code splitting and chunk discovery.
    Esm(EsmConfig),
}

impl ModuleConfig {
    pub const fn modules(&self) -> Modules {
        match self {
            Self::Script => Modules::Script,
            Self::Esm(_) => Modules::Esm,
        }
    }

    pub const fn is_esm(&self) -> bool {
        matches!(self, Self::Esm(_))
    }

    pub const fn esm(&self) -> Option<&EsmConfig> {
        match self {
            Self::Script => None,
            Self::Esm(cfg) => Some(cfg),
        }
    }

    pub fn esm_mut(&mut self) -> Option<&mut EsmConfig> {
        match self {
            Self::Script => None,
            Self::Esm(cfg) => Some(cfg),
        }
    }
}

/// How the runtime shim (`__rt`) is supplied to the linked program.
///
/// Only [`RuntimeDelivery::External`] carries a module specifier (`shim_module`); inline and
/// omitted runtimes cannot carry a dead module specifier.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RuntimeDelivery {
    /// External runtime shim; in ES module output `__rt` is imported from `shim_module`.
    External { shim_module: String },
    /// Minimal runtime shim inlined directly into the emitted program.
    Inline,
    /// No runtime shim emitted or imported.
    None,
}

impl Default for RuntimeDelivery {
    fn default() -> Self {
        Self::External {
            shim_module: "./shim.js".to_owned(),
        }
    }
}

impl RuntimeDelivery {
    pub const fn mode(&self) -> RuntimeMode {
        match self {
            Self::External { .. } => RuntimeMode::External,
            Self::Inline => RuntimeMode::Inline,
            Self::None => RuntimeMode::None,
        }
    }

    pub fn shim_module(&self) -> Option<&str> {
        match self {
            Self::External { shim_module } => Some(shim_module.as_str()),
            Self::Inline | Self::None => None,
        }
    }
}

/// Whole-program optimizer state: either disabled (keeping only the requested pass mask for
/// reports) or enabled with active pass mask, workspace warning flag, and allocation cost weight.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OptimizerConfig {
    /// Whole-program optimizer disabled (`js-opt=off`).
    Off {
        /// Pass mask requested on the command line (retained for optimizer report metadata).
        requested_passes: OptimizerPassMask,
    },
    /// Whole-program optimizer enabled (`js-opt=on`).
    On {
        /// Developer-only mask used to attribute optimizer passes independently.
        passes: OptimizerPassMask,
        /// Whether reachable misses attributed to workspace source produce diagnostics.
        warnings: bool,
        /// What the representation planner's cost model charges per allocation site, in
        /// minified-byte equivalents: a site inside `depth` nested loops costs
        /// `weight_alloc · 4^min(depth, 3)`.
        weight_alloc: u64,
    },
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self::Off {
            requested_passes: OptimizerPassMask::default(),
        }
    }
}

impl OptimizerConfig {
    /// Whole-program optimizer enabled with all passes, warnings off, and default allocation weight.
    pub const fn on() -> Self {
        Self::On {
            passes: OptimizerPassMask::ALL,
            warnings: false,
            weight_alloc: DEFAULT_WEIGHT_ALLOC,
        }
    }

    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::On { .. })
    }

    pub const fn mode(self) -> OptimizerMode {
        match self {
            Self::Off { .. } => OptimizerMode::Off,
            Self::On { .. } => OptimizerMode::On,
        }
    }

    pub const fn pass_mask(self) -> OptimizerPassMask {
        match self {
            Self::Off { requested_passes } => requested_passes,
            Self::On { passes, .. } => passes,
        }
    }

    pub const fn warnings(self) -> bool {
        match self {
            Self::Off { .. } => false,
            Self::On { warnings, .. } => warnings,
        }
    }

    pub const fn weight_alloc(self) -> u64 {
        match self {
            Self::Off { .. } => DEFAULT_WEIGHT_ALLOC,
            Self::On { weight_alloc, .. } => weight_alloc,
        }
    }

    /// Returns an enabled [`OptimizerConfig::On`], preserving `requested_passes` if currently `Off`.
    pub const fn enabled(self) -> Self {
        match self {
            Self::On { .. } => self,
            Self::Off { requested_passes } => Self::On {
                passes: requested_passes,
                warnings: false,
                weight_alloc: DEFAULT_WEIGHT_ALLOC,
            },
        }
    }

    /// Returns a disabled [`OptimizerConfig::Off`], preserving the active pass mask.
    pub const fn disabled(self) -> Self {
        match self {
            Self::Off { .. } => self,
            Self::On { passes, .. } => Self::Off {
                requested_passes: passes,
            },
        }
    }

    pub const fn applies(self, pass: OptimizerPass) -> bool {
        match self {
            Self::Off { .. } => false,
            Self::On { passes, .. } => passes.contains(pass),
        }
    }
}

const fn default_true() -> bool {
    true
}

/// Link-only options that never change emitted object files or sysroot compatibility.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LinkOpts {
    /// Extra dead-code-elimination roots, named by their emitted JS name.
    pub roots: Vec<String>,
    pub structure: Structure,
    pub queue: bool,
    /// Whether each item is preceded by a `// <def path>` comment.
    pub comments: bool,
    /// Whether the finished program gets a `.map` and a `sourceMappingURL` comment.
    pub source_map: bool,
    /// Minification level: off, locals-only, or locals + link-time item renaming. See `minify.rs`.
    pub minify: MinifyMode,
    /// The syntax ceiling the item printer must satisfy.
    #[serde(default)]
    pub ecma_target: EcmaTarget,
    /// Validated module format and (in ES module mode) code-splitting configuration.
    pub module: ModuleConfig,
    /// How the runtime shim is supplied to the linked program.
    #[serde(default)]
    pub runtime: RuntimeDelivery,
    /// Declared deployment role of the unsplit program.
    pub entry_role: crate::artifact::EntryRole,
    /// Whether the link step writes a `.d.ts` beside each output file.
    pub dts: bool,
    /// Whole-program optimizer configuration (`Off` or `On` with passes, warnings, and weights).
    pub optimizer: OptimizerConfig,
    /// Partitioned ThinLTO linker mode (`auto`, `on`, or `off`).
    #[serde(default)]
    pub thin_lto: ThinLtoMode,
    /// Whether the fast unoptimized dev lowering path is enabled (`js-fast-dev=on|off`).
    #[serde(default = "default_true")]
    pub fast_dev: bool,
    /// Whether unoptimized ESM builds emit unbundled per-partition ES modules (`js-dev-modules=on|off`).
    #[serde(default)]
    pub dev_modules: bool,
    /// Where the link step writes its deterministic optimization and size report.
    pub optimization_report: Option<String>,
    /// The source tree whose rejected candidates may produce diagnostics.
    pub workspace_root: Option<PathBuf>,
    /// Persistent linker cache directory across incremental links.
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
    /// Whether the link step writes the `.lane.json` sidecar alongside the output.
    #[serde(default)]
    pub lane_sidecar: bool,
    /// Where the link step writes the per-item lane availability report.
    pub lane_report: Option<String>,
    /// The [`crate::jir::summary::ItemClass`] flags the JIR lane is allowed to own.
    pub lane_classes: ItemClass,
    /// Whether the JIR lane plans the flat direct-call ABI.
    pub flat_abi: bool,
    /// When non-empty, the only item names the JIR lane may lower: a bisection aid.
    pub lane_only: Vec<String>,
    /// Where the link step writes the autopsy of the items two objects defined differently.
    pub jir_dump_conflicts: Option<String>,
    /// How a Rust `str` is held at run time. See [`StrRepr`].
    #[serde(default)]
    pub str_repr: StrRepr,
    /// Whether `#[js_export]` JS→Rust boundary wrappers emit runtime type-validation checks.
    #[serde(default)]
    pub boundary_checks: bool,
    /// Dependency crate names (normalized `-` -> `_`) whose `.rlib` `#[js_export]` items should
    /// be preserved as program exports instead of demoted.
    #[serde(default)]
    pub reexport_crates: Vec<String>,
    /// The alias bundle this compilation named, if any. See [`Profile`].
    pub profile: Option<Profile>,
}

impl Default for LinkOpts {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            structure: Structure::Regions,
            queue: true,
            comments: true,
            source_map: false,
            minify: MinifyMode::Off,
            ecma_target: EcmaTarget::Latest,
            module: ModuleConfig::Script,
            runtime: RuntimeDelivery::default(),
            entry_role: crate::artifact::EntryRole::Main,
            dts: false,
            optimizer: OptimizerConfig::default(),
            thin_lto: ThinLtoMode::Auto,
            fast_dev: true,
            dev_modules: false,
            optimization_report: None,
            workspace_root: None,
            cache_dir: None,
            lane_sidecar: false,
            lane_report: None,
            lane_classes: ItemClass::all(),
            flat_abi: true,
            lane_only: Vec::new(),
            jir_dump_conflicts: None,
            str_repr: StrRepr::Bytes,
            boundary_checks: false,
            reexport_crates: Vec::new(),
            profile: None,
        }
    }
}

/// Validated compiler and linker options split into emit-affecting ([`EmitOpts`]) and link-only
/// ([`LinkOpts`]) halves.
///
/// Construct via [`Opts::default`], [`Opts::for_profile`], [`RawOpts::validate`], or
/// [`parse_args`]. Unvalidated [`RawOpts`] values cannot be passed where `Opts` is required:
///
/// ```compile_fail
/// use rcgjs_object::opts::{Opts, RawOpts};
/// fn take_opts(_opts: Opts) {}
/// let raw = RawOpts::default();
/// take_opts(raw);
/// ```
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct Opts {
    /// Emit-affecting options shared by every object in a program.
    pub emit: EmitOpts,
    /// Link-only options that never affect `.o` / `.rlib` output.
    pub link: LinkOpts,
}

impl Opts {
    /// Builds validated options with default emit flags and the supplied link options.
    pub fn from_link(link: LinkOpts) -> Self {
        Self {
            emit: EmitOpts::default(),
            link,
        }
    }

    /// Builds validated default options for `profile`.
    pub fn for_profile(profile: Profile) -> Self {
        let mut raw = RawOpts::default();
        raw.apply_profile(profile);
        raw.validate().expect("profile defaults are always valid")
    }

    /// Whether whole-program optimization is enabled.
    pub const fn is_optimized(&self) -> bool {
        self.link.optimizer.is_enabled()
    }

    /// Whether partitioned ThinLTO linking is active for this compilation.
    pub const fn use_thin_lto(&self) -> bool {
        if !self.is_optimized() {
            return false;
        }
        match self.link.thin_lto {
            ThinLtoMode::On => true,
            ThinLtoMode::Off => false,
            ThinLtoMode::Auto => matches!(self.link.profile, Some(Profile::ReleaseFast)),
        }
    }

    /// Whether the fast unoptimized dev lowering path is active for this compilation.
    pub const fn use_fast_dev(&self) -> bool {
        !self.is_optimized() && self.link.fast_dev
    }

    /// Whether unbundled per-partition ES module output is active for this compilation.
    pub const fn use_dev_modules(&self) -> bool {
        !self.is_optimized() && self.is_esm() && self.link.dev_modules
    }

    /// The optimizer mode (`Off` or `On`).
    pub const fn optimizer_mode(&self) -> OptimizerMode {
        self.link.optimizer.mode()
    }

    /// Whether reachable workspace optimizer misses emit warnings.
    pub const fn optimization_warnings(&self) -> bool {
        self.link.optimizer.warnings()
    }

    /// The representation cost model's per-allocation weight.
    pub const fn weight_alloc(&self) -> u64 {
        self.link.optimizer.weight_alloc()
    }

    /// The module output mode (`Script` or `Esm`).
    pub const fn modules(&self) -> Modules {
        self.link.module.modules()
    }

    /// Whether ES module output is selected.
    pub const fn is_esm(&self) -> bool {
        self.link.module.is_esm()
    }

    /// Borrows the ES module configuration when `js-modules=esm`.
    pub const fn esm(&self) -> Option<&EsmConfig> {
        self.link.module.esm()
    }

    /// Mutably borrows the ES module configuration when `js-modules=esm`.
    pub fn esm_mut(&mut self) -> Option<&mut EsmConfig> {
        self.link.module.esm_mut()
    }

    /// Explicit split chunks (`&[]` in script mode).
    pub fn chunks(&self) -> &[(String, String)] {
        self.esm().map_or(&[], |esm| esm.chunks.as_slice())
    }

    /// File extension for emitted chunks (`.js` in script mode).
    pub const fn chunk_ext(&self) -> ChunkExt {
        match &self.link.module {
            ModuleConfig::Script => ChunkExt::Js,
            ModuleConfig::Esm(esm) => esm.chunk_ext,
        }
    }

    /// The runtime delivery mode (`External`, `Inline`, or `None`).
    pub const fn runtime_mode(&self) -> RuntimeMode {
        self.link.runtime.mode()
    }

    /// The external shim module specifier when emitting an ES module with an external runtime.
    pub fn esm_shim_module(&self) -> Option<&str> {
        if self.is_esm() {
            self.link.runtime.shim_module()
        } else {
            None
        }
    }

    /// Whether module-level ESM `ItemKind::Static` `let` bindings should be rewritten to `var`.
    ///
    /// Active under optimized [`Profile::ReleaseSpeed`] builds to eliminate cross-function ESM
    /// Module Environment Record TDZ checks on mutable statics while preserving `let` in `dev`,
    /// `release-size`, and unprofiled builds.
    pub const fn esm_var_statics(&self) -> bool {
        self.is_optimized() && matches!(self.link.profile, Some(Profile::ReleaseSpeed))
    }

    /// Whether a rendered source file is inside the configured workspace.
    pub fn is_workspace_source(&self, file: &str) -> bool {
        let Some(root) = &self.link.workspace_root else {
            return false;
        };
        is_source_within(root, Path::new(file))
    }

    /// Whether per-item lane telemetry should be collected and written.
    pub fn needs_lane_telemetry(&self) -> bool {
        self.link.lane_sidecar
            || self.link.lane_report.is_some()
            || self.link.optimization_report.is_some()
            || std::env::var_os("RCGJS_LANE_SIDECAR").is_some_and(|v| v == "1")
            || std::env::var_os("RCGJS_COST_PROFILE").is_some_and(|v| v == "1")
    }

    /// Whether `pass` is enabled in this compilation.
    pub fn applies(&self, pass: OptimizerPass) -> bool {
        self.link.optimizer.applies(pass)
    }

    pub fn requested_passes(&self) -> impl Iterator<Item = OptimizerPass> {
        self.link.optimizer.pass_mask().ordered()
    }

    /// Passes enabled in this compilation.
    ///
    /// This is not the set that actually changed a reachable item. The final linker derives that
    /// set from emitted optimization evidence for the report.
    pub fn enabled_passes(&self) -> impl Iterator<Item = OptimizerPass> {
        let enabled = self.is_optimized();
        self.link
            .optimizer
            .pass_mask()
            .ordered()
            .filter(move |_| enabled)
    }
}

/// Unvalidated options collected while parsing `-Cllvm-args` or `--link` CLI flags.
///
/// Cross-option invariants (such as forbidding `js-chunk` or `js-discover-chunks=on` in plain
/// script mode, rejecting chunk name collisions, and clearing comments when minification is
/// enabled) are checked by [`RawOpts::validate`], which consumes `RawOpts` and produces a
/// validated [`Opts`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawOpts {
    pub names: NameStyle,
    pub roots: Vec<String>,
    pub structure: Structure,
    pub queue: bool,
    pub comments: bool,
    pub source_map: bool,
    pub minify: MinifyMode,
    pub ecma_target: EcmaTarget,
    pub modules: Modules,
    pub runtime: RuntimeMode,
    pub shim_module: String,
    pub entry_role: crate::artifact::EntryRole,
    pub chunk_roles: Vec<(String, crate::artifact::EntryRole)>,
    pub chunks: Vec<(String, String)>,
    pub shared_chunk: String,
    pub chunk_registry: bool,
    pub discover_chunks: DiscoverChunks,
    pub chunk_ext: ChunkExt,
    pub dts: bool,
    pub optimizer: OptimizerMode,
    pub thin_lto: ThinLtoMode,
    pub fast_dev: bool,
    pub dev_modules: bool,
    pub optimizer_passes: OptimizerPassMask,
    pub optimization_warnings: bool,
    pub optimization_report: Option<String>,
    pub workspace_root: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub lane_sidecar: bool,
    pub lane_report: Option<String>,
    pub lane_classes: ItemClass,
    pub flat_abi: bool,
    pub weight_alloc: u64,
    pub lane_only: Vec<String>,
    pub jir_dump_conflicts: Option<String>,
    pub str_repr: StrRepr,
    pub boundary_checks: bool,
    pub reexport_crates: Vec<String>,
    pub profile: Option<Profile>,
}

impl Default for RawOpts {
    fn default() -> Self {
        Self {
            names: NameStyle::Readable,
            roots: Vec::new(),
            structure: Structure::Regions,
            queue: true,
            comments: true,
            source_map: false,
            minify: MinifyMode::Off,
            ecma_target: EcmaTarget::Latest,
            modules: Modules::Script,
            runtime: RuntimeMode::External,
            shim_module: "./shim.js".to_owned(),
            entry_role: crate::artifact::EntryRole::Main,
            chunk_roles: Vec::new(),
            chunks: Vec::new(),
            dts: false,
            shared_chunk: "shared".to_owned(),
            chunk_registry: false,
            discover_chunks: DiscoverChunks::Auto,
            chunk_ext: ChunkExt::Js,
            optimizer: OptimizerMode::Off,
            thin_lto: ThinLtoMode::Auto,
            fast_dev: true,
            dev_modules: false,
            optimizer_passes: OptimizerPassMask::default(),
            optimization_warnings: true,
            optimization_report: None,
            workspace_root: None,
            cache_dir: None,
            lane_sidecar: false,
            lane_report: None,
            lane_classes: ItemClass::all(),
            flat_abi: true,
            weight_alloc: DEFAULT_WEIGHT_ALLOC,
            lane_only: Vec::new(),
            jir_dump_conflicts: None,
            str_repr: StrRepr::Bytes,
            boundary_checks: false,
            reexport_crates: Vec::new(),
            profile: None,
        }
    }
}

impl RawOpts {
    /// Writes `profile`'s settings into `self`, before any explicit option is read.
    pub fn apply_profile(&mut self, profile: Profile) {
        self.profile = Some(profile);
        match profile {
            Profile::Dev => {
                self.optimizer = OptimizerMode::Off;
                self.optimizer_passes = OptimizerPassMask::ALL;
                self.minify = MinifyMode::Off;
                self.ecma_target = EcmaTarget::Latest;
                self.str_repr = StrRepr::Bytes;
                self.comments = true;
            }
            Profile::ReleaseFast => {
                self.optimizer = OptimizerMode::On;
                self.optimizer_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
                self.minify = MinifyMode::Locals;
                self.ecma_target = EcmaTarget::Es2018;
                self.str_repr = StrRepr::Bytes;
                self.comments = false;
            }
            Profile::ReleaseSpeed => {
                self.optimizer = OptimizerMode::On;
                self.optimizer_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
                self.ecma_target = EcmaTarget::Latest;
                self.minify = MinifyMode::All;
                self.str_repr = StrRepr::Bytes;
            }
            Profile::ReleaseSize => {
                self.optimizer = OptimizerMode::On;
                self.optimizer_passes = OptimizerPassMask::ALL;
                self.ecma_target = EcmaTarget::Es2018;
                self.minify = MinifyMode::All;
                self.str_repr = StrRepr::Bytes;
            }
        }
    }

    /// Parses `-Cllvm-args` entries into an unvalidated [`RawOpts`], reporting per-flag syntax and
    /// value errors to `dcx`. Call [`RawOpts::validate`] to enforce cross-option invariants.
    pub fn parse_args(args: &[String], dcx: &dyn Diagnostics) -> Self {
        let mut raw = Self::default();
        apply_profiles(args, &mut raw, dcx);
        for arg in args {
            parse_flag(arg, &mut raw, dcx);
        }
        raw
    }

    /// Validates all cross-option invariants and consumes `self` into a validated [`Opts`].
    ///
    /// Returns `Err(errors)` containing every invariant violation if any check fails.
    pub fn validate(self) -> Result<Opts, Vec<String>> {
        let mut errors = Vec::new();
        self.collect_validation_errors(&mut errors);
        if !errors.is_empty() {
            return Err(errors);
        }
        Ok(self.into_validated_unchecked())
    }

    /// Validates `self`, reporting any cross-option errors to `dcx` and returning a structurally
    /// valid [`Opts`] (dropping invalid chunks/discovery settings if errors were reported).
    pub fn validate_with_diagnostics(self, dcx: &dyn Diagnostics) -> Opts {
        let mut errors = Vec::new();
        self.collect_validation_errors(&mut errors);
        for err in &errors {
            dcx.err(err);
        }
        self.into_validated_unchecked()
    }

    fn collect_validation_errors(&self, errors: &mut Vec<String>) {
        if !self.chunks.is_empty() {
            if self.modules != Modules::Esm {
                errors.push(
                    "`-Cllvm-args=js-chunk` needs `-Cllvm-args=js-modules=esm`: a chunk imports \
                     what the other chunks hold, and a plain script cannot"
                        .to_owned(),
                );
            }
            for (index, (name, _)) in self.chunks.iter().enumerate() {
                if name == &self.shared_chunk {
                    errors.push(format!(
                        "the chunk `{name}` has the same name as the shared chunk; rename it or \
                         pass `-Cllvm-args=js-chunk-shared=<other name>`"
                    ));
                }
                if self.chunks[..index]
                    .iter()
                    .any(|(earlier, _)| earlier == name)
                {
                    errors.push(format!("`-Cllvm-args=js-chunk={name}:..` was given twice"));
                }
            }
        }

        if self.discover_chunks == DiscoverChunks::On && self.modules != Modules::Esm {
            errors.push(
                "`-Cllvm-args=js-discover-chunks=on` needs `-Cllvm-args=js-modules=esm`: a chunk \
                 imports what the other chunks hold, and a plain script cannot"
                    .to_owned(),
            );
        }

        for (index, (name, _)) in self.chunk_roles.iter().enumerate() {
            if !self.chunks.iter().any(|(chunk, _)| chunk == name) {
                errors.push(format!("`js-chunk-role` names an undeclared chunk: {name}"));
            }
            if self.chunk_roles[..index]
                .iter()
                .any(|(earlier, _)| earlier == name)
            {
                errors.push(format!("`js-chunk-role` was given twice for {name}"));
            }
        }
    }

    fn into_validated_unchecked(self) -> Opts {
        let comments = if self.minify.is_enabled() {
            false
        } else {
            self.comments
        };
        let module = match self.modules {
            Modules::Script => ModuleConfig::Script,
            Modules::Esm => ModuleConfig::Esm(EsmConfig {
                chunk_roles: self.chunk_roles,
                chunks: self.chunks,
                shared_chunk: self.shared_chunk,
                chunk_registry: self.chunk_registry,
                discover_chunks: self.discover_chunks,
                chunk_ext: self.chunk_ext,
            }),
        };
        let runtime = match self.runtime {
            RuntimeMode::External => RuntimeDelivery::External {
                shim_module: self.shim_module,
            },
            RuntimeMode::Inline => RuntimeDelivery::Inline,
            RuntimeMode::None => RuntimeDelivery::None,
        };
        let optimizer = match self.optimizer {
            OptimizerMode::Off => OptimizerConfig::Off {
                requested_passes: self.optimizer_passes,
            },
            OptimizerMode::On => OptimizerConfig::On {
                passes: self.optimizer_passes,
                warnings: self.optimization_warnings,
                weight_alloc: self.weight_alloc,
            },
        };
        Opts {
            emit: EmitOpts { names: self.names },
            link: LinkOpts {
                roots: self.roots,
                structure: self.structure,
                queue: self.queue,
                comments,
                source_map: self.source_map,
                minify: self.minify,
                ecma_target: self.ecma_target,
                module,
                runtime,
                entry_role: self.entry_role,
                dts: self.dts,
                optimizer,
                thin_lto: self.thin_lto,
                fast_dev: self.fast_dev,
                dev_modules: self.dev_modules,
                optimization_report: self.optimization_report,
                workspace_root: self.workspace_root,
                cache_dir: self.cache_dir,
                lane_sidecar: self.lane_sidecar,
                lane_report: self.lane_report,
                lane_classes: self.lane_classes,
                flat_abi: self.flat_abi,
                lane_only: self.lane_only,
                jir_dump_conflicts: self.jir_dump_conflicts,
                str_repr: self.str_repr,
                boundary_checks: self.boundary_checks,
                reexport_crates: self.reexport_crates,
                profile: self.profile,
            },
        }
    }
}

/// Whether a rendered source file is inside `opts.link.workspace_root`.
pub fn is_workspace_source(opts: &Opts, file: &str) -> bool {
    opts.is_workspace_source(file)
}

pub fn is_source_within(root: &Path, file: &Path) -> bool {
    let root = lexical_path(root);
    let file = lexical_path(file);
    if root.as_os_str().is_empty() {
        return !matches!(
            file.components().next(),
            Some(Component::ParentDir | Component::RootDir | Component::Prefix(_))
        );
    }
    file.starts_with(root)
}

/// Resolves `.` and `..` without consulting the filesystem.
///
/// rustc preserves a `#[path = "../dependency.rs"]` spelling in diagnostics. `Path::starts_with`
/// compares that spelling component by component, so an outside file could otherwise look like a
/// child of the workspace. Canonicalizing is not suitable here: reports must not depend on whether
/// a source path still exists or which symlinks the build machine happens to expose.
fn lexical_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                let last = normalized.components().next_back();
                if matches!(last, Some(Component::Normal(_))) {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
            _ => normalized.push(component.as_os_str()),
        }
    }
    normalized
}

/// Where an option diagnostic goes.
///
/// A rustc `Session` in a real compilation, wrapped by the backend; a plain stderr sink in
/// `jsc-link`. The indirection is what makes the parser testable: a `Session` cannot be built
/// outside a running compiler, and every rule below is a rule about the *arguments* rather than
/// about rustc, so the tests hand it a collector instead.
pub trait Diagnostics {
    fn err(&self, message: &str);
    fn warn(&self, message: &str);
}

pub fn parse_args(args: &[String], dcx: &dyn Diagnostics) -> Opts {
    RawOpts::parse_args(args, dcx).validate_with_diagnostics(dcx)
}

fn split_arg(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((key, value)) => (key, Some(value)),
        None => (arg, None),
    }
}

/// Resolves the `js-profile` alias layer ahead of explicit flags.
///
/// Running profiles first ensures that an explicitly spelled option overrides whatever the
/// profile asked for regardless of which side of it the option was written on.
fn apply_profiles(args: &[String], opts: &mut RawOpts, dcx: &dyn Diagnostics) {
    for arg in args {
        let (key, value) = split_arg(arg);
        if key != "js-profile" {
            continue;
        }
        match value.and_then(Profile::parse) {
            Some(profile) => opts.apply_profile(profile),
            None => bad_value(
                dcx,
                key,
                value,
                "dev`, `release`, `release-fast`, `release-speed`, `release-size",
            ),
        }
    }
}

/// Parses and applies one `-Cllvm-args` item.
///
/// A typo silently changes what the backend emits, so every unknown key and every unusable
/// value gets a diagnostic rather than being ignored.
fn parse_flag(arg: &str, opts: &mut RawOpts, dcx: &dyn Diagnostics) {
    let (key, value) = split_arg(arg);
    match key {
        // Validated against the actual binary by the producer. Rustc tracks this argument;
        // it does not select a linker policy or belong in normalized emit options.
        "js-producer" => match value {
            Some(value) if is_sha256_hex(value) => {}
            other => bad_value(dcx, key, other, "a lowercase SHA-256 digest"),
        },
        "js-names" => match value {
            Some("readable") => opts.names = NameStyle::Readable,
            Some("mangled") => opts.names = NameStyle::Mangled,
            other => bad_value(dcx, key, other, "readable`, `mangled"),
        },
        "js-root" => match value {
            Some(name) if !name.is_empty() => opts.roots.push(name.to_owned()),
            other => bad_value(dcx, key, other, "a JavaScript identifier"),
        },
        "js-structure" => match value {
            Some("regions") => opts.structure = Structure::Regions,
            Some("trampoline") => opts.structure = Structure::Trampoline,
            other => bad_value(dcx, key, other, "regions`, `trampoline"),
        },
        "js-queue" => set_on_off(dcx, key, value, &mut opts.queue),
        "js-switch" => match value {
            Some("dtree" | "flat") => {}
            other => bad_value(dcx, key, other, "dtree`, `flat"),
        },
        "js-comments" => set_on_off(dcx, key, value, &mut opts.comments),
        "js-line-comments" | "js-scoped-lets" => {
            if on_off_flag(value).is_none() {
                bad_value(dcx, key, value, "on`, `off");
            }
        }
        "js-source-map" => match on_off_flag(value) {
            Some(on) => opts.source_map = on,
            None => bad_value(dcx, key, value, "on`, `off"),
        },
        "js-emit-skip" => match value {
            Some(prefix) if !prefix.is_empty() => {}
            other => bad_value(dcx, key, other, "a def path prefix"),
        },
        "js-minify" => match value {
            // Everything but the link-time item rename, so that the two halves of the win can
            // be told apart and a minified program can still be grepped for a def path.
            Some("locals") => opts.minify = MinifyMode::Locals,
            other => match on_off_flag(other) {
                Some(true) => opts.minify = MinifyMode::All,
                Some(false) => opts.minify = MinifyMode::Off,
                None => bad_value(dcx, key, other, "on`, `locals`, `off"),
            },
        },
        "js-ecma-target" => match value {
            Some("2018") => opts.ecma_target = EcmaTarget::Es2018,
            Some("latest") => opts.ecma_target = EcmaTarget::Latest,
            other => bad_value(dcx, key, other, "2018`, `latest"),
        },
        "js-dts" => set_on_off(dcx, key, value, &mut opts.dts),
        "js-hoist-consts" => {
            if on_off(value).is_none() {
                bad_value(dcx, key, value, "on`, `off");
            }
        }
        "js-modules" => match value {
            Some("esm") => opts.modules = Modules::Esm,
            Some("script") => opts.modules = Modules::Script,
            other => bad_value(dcx, key, other, "esm`, `script"),
        },
        "js-runtime" => match value.and_then(RuntimeMode::parse) {
            Some(mode) => opts.runtime = mode,
            None => bad_value(dcx, key, value, "external`, `inline`, `none"),
        },
        "js-shim-module" => match value {
            Some(spec) if !spec.is_empty() => opts.shim_module = spec.to_owned(),
            other => bad_value(dcx, key, other, "a module specifier"),
        },
        "js-entry-role" => match value.and_then(crate::artifact::EntryRole::parse) {
            Some(role) => opts.entry_role = role,
            None => bad_value(
                dcx,
                key,
                value,
                "main`, `worker`, `island`, `procedure`, `shared",
            ),
        },
        "js-chunk-role" => parse_chunk_role(dcx, key, value, opts),
        "js-dom-module" => match value {
            Some(spec) if !spec.is_empty() => {}
            other => bad_value(dcx, key, other, "a module specifier"),
        },
        "js-chunk" => match value.and_then(|value| value.split_once(':')) {
            Some((name, entry)) if is_chunk_name(name) && !entry.is_empty() => {
                opts.chunks.push((name.to_owned(), entry.to_owned()));
            }
            _ => bad_value(dcx, key, value, "<chunk name>:<entry point>"),
        },
        "js-chunk-shared" => match value {
            Some(name) if is_chunk_name(name) => opts.shared_chunk = name.to_owned(),
            other => bad_value(dcx, key, other, "a chunk name"),
        },
        "js-chunk-registry" => set_on_off(dcx, key, value, &mut opts.chunk_registry),
        "js-discover-chunks" => match value.and_then(DiscoverChunks::parse) {
            Some(mode) => opts.discover_chunks = mode,
            None => bad_value(dcx, key, value, "auto`, `on`, `off"),
        },
        "js-chunk-ext" => match value.and_then(ChunkExt::parse) {
            Some(ext) => opts.chunk_ext = ext,
            None => bad_value(dcx, key, value, "js`, `mjs"),
        },
        "js-opt" => match value.and_then(OptimizerMode::parse) {
            Some(mode) => opts.optimizer = mode,
            None => bad_value(dcx, key, value, "off`, `on"),
        },
        "js-thin-lto" => match value.and_then(ThinLtoMode::parse) {
            Some(mode) => opts.thin_lto = mode,
            None => bad_value(dcx, key, value, "auto`, `on`, `off"),
        },
        "js-fast-dev" => set_on_off(dcx, key, value, &mut opts.fast_dev),
        "js-dev-modules" => set_on_off(dcx, key, value, &mut opts.dev_modules),
        "js-opt-passes" => match value.and_then(|spec| opts.optimizer_passes.apply_spec(spec)) {
            Some(passes) => opts.optimizer_passes = passes,
            None => bad_value(
                dcx,
                key,
                value,
                "all`, `none`, a comma list of `sroa`, `ast-dce`, `future-poller`, \
                 `native-representations`, and `link-dedup`, or `+`/`-` deltas of them",
            ),
        },
        "js-opt-warnings" => set_on_off(dcx, key, value, &mut opts.optimization_warnings),
        "js-opt-report" => set_file_path(dcx, key, value, &mut opts.optimization_report),
        "js-workspace-root" => match value {
            Some(path) if !path.is_empty() => opts.workspace_root = Some(PathBuf::from(path)),
            other => bad_value(dcx, key, other, "a directory path"),
        },
        "js-cache-dir" => match value {
            Some(path) if !path.is_empty() => opts.cache_dir = Some(PathBuf::from(path)),
            other => bad_value(dcx, key, other, "a directory path"),
        },
        "js-cleanup" => {
            if on_off(value).is_none() {
                bad_value(dcx, key, value, "on`, `off");
            }
        }
        "js-jir" => match on_off(value) {
            Some(true) => {}
            _ => bad_value(dcx, key, value, "on"),
        },
        "js-lane" => match value {
            Some("jir") => {}
            other => bad_value(dcx, key, other, "jir"),
        },
        "js-lane-sidecar" => set_on_off(dcx, key, value, &mut opts.lane_sidecar),
        "js-lane-report" => set_file_path(dcx, key, value, &mut opts.lane_report),
        "js-lane-classes" => match value.and_then(ItemClass::parse) {
            Some(classes) => opts.lane_classes = classes,
            None => bad_value(
                dcx,
                key,
                value,
                "all`, `none`, or a comma list of `scalar-leaf`, `aggregate`, `refs`, \
                 `pointers`, `drops`, `unwind`, `host`, `coroutine`, `static`, `vtable",
            ),
        },
        "js-jir-flat-abi" => set_on_off(dcx, key, value, &mut opts.flat_abi),
        "js-jir-ready-futures" | "js-jir-typed-storage" => {
            if on_off(value).is_none() {
                bad_value(dcx, key, value, "on`, `off");
            }
        }
        "js-opt-weight-alloc" => match value.and_then(|value| value.parse().ok()) {
            Some(weight) => opts.weight_alloc = weight,
            None => bad_value(dcx, key, value, "a non-negative integer"),
        },
        "js-lane-only" => match value {
            Some(names) if !names.is_empty() => {
                for name in names.split(',').filter(|name| !name.is_empty()) {
                    opts.lane_only.push(name.to_owned());
                }
                opts.lane_only.sort();
                opts.lane_only.dedup();
            }
            other => bad_value(dcx, key, other, "a comma list of emitted item names"),
        },
        "js-jir-dump-conflicts" => set_file_path(dcx, key, value, &mut opts.jir_dump_conflicts),
        "js-str" => match value {
            Some("utf16") => opts.str_repr = StrRepr::Utf16,
            Some("bytes") => opts.str_repr = StrRepr::Bytes,
            other => bad_value(dcx, key, other, "utf16`, `bytes"),
        },
        "js-boundary-checks" => set_on_off(dcx, key, value, &mut opts.boundary_checks),
        "js-reexport-crate" => match value {
            Some(raw) if !raw.trim().is_empty() => {
                for entry in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let normalized = entry.replace('-', "_");
                    if !opts.reexport_crates.contains(&normalized) {
                        opts.reexport_crates.push(normalized);
                    }
                }
            }
            other => bad_value(dcx, key, other, "a non-empty crate name"),
        },
        // Already resolved ahead of this loop so that an explicit option wins.
        "js-profile" => {}
        _ => {
            dcx.warn(&format!(
                "`-Cllvm-args={arg}` is not understood by rustc_codegen_js"
            ));
        }
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn set_on_off(dcx: &dyn Diagnostics, key: &str, value: Option<&str>, target: &mut bool) {
    match on_off(value) {
        Some(on) => *target = on,
        None => bad_value(dcx, key, value, "on`, `off"),
    }
}

fn set_file_path(
    dcx: &dyn Diagnostics,
    key: &str,
    value: Option<&str>,
    target: &mut Option<String>,
) {
    match value {
        Some(path) if !path.is_empty() => *target = Some(path.to_owned()),
        other => bad_value(dcx, key, other, "a file path"),
    }
}

fn parse_chunk_role(dcx: &dyn Diagnostics, key: &str, value: Option<&str>, opts: &mut RawOpts) {
    const EXPECTED: &str = "<chunk name>:<main|worker|island|procedure|shared>";
    match value.and_then(|value| value.split_once(':')) {
        Some((name, role)) if is_chunk_name(name) => {
            match crate::artifact::EntryRole::parse(role) {
                Some(role) => opts.chunk_roles.push((name.to_owned(), role)),
                None => bad_value(dcx, key, value, EXPECTED),
            }
        }
        _ => bad_value(dcx, key, value, EXPECTED),
    }
}

/// Whether `name` can be both a chunk's file name and part of a module specifier.
///
/// The same rule mires-build checks the request against before it is ever passed here, so a name that
/// gets this far is one both sides agree on.
pub fn is_chunk_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '$'))
}

/// `on`/`off`, with no value at all meaning "not given".
fn on_off(value: Option<&str>) -> Option<bool> {
    match value {
        Some("on" | "true" | "yes") => Some(true),
        Some("off" | "false" | "no") => Some(false),
        _ => None,
    }
}

/// Like [`on_off`], but a bare `js-flag` with no `=value` means `on`.
fn on_off_flag(value: Option<&str>) -> Option<bool> {
    match value {
        None => Some(true),
        other => on_off(other),
    }
}

fn bad_value(dcx: &dyn Diagnostics, key: &str, value: Option<&str>, expected: &str) {
    match value {
        Some(value) => dcx.err(&format!(
            "`{value}` is not a valid `{key}` (expected `{expected}`)"
        )),
        None => dcx.err(&format!(
            "`-Cllvm-args={key}` needs a value (expected `{expected}`)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    /// A [`Diagnostics`] that keeps what was said, so a rule can be asserted on rather than
    /// watched for.
    #[derive(Default)]
    struct Collected {
        errors: RefCell<Vec<String>>,
        warnings: RefCell<Vec<String>>,
    }

    impl Diagnostics for Collected {
        fn err(&self, message: &str) {
            self.errors.borrow_mut().push(message.to_owned());
        }

        fn warn(&self, message: &str) {
            self.warnings.borrow_mut().push(message.to_owned());
        }
    }

    /// Parses a whitespace separated command line, as rustc splits `-Cllvm-args`.
    fn parse_line(line: &str) -> (Opts, Collected) {
        let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        let collected = Collected::default();
        let opts = parse_args(&args, &collected);
        (opts, collected)
    }

    fn opts_of(line: &str) -> Opts {
        let (opts, collected) = parse_line(line);
        assert_eq!(collected.errors.borrow().as_slice(), [] as [String; 0]);
        opts
    }

    #[test]
    fn producer_identity_is_validated_without_selecting_an_emission_policy() {
        let digest = "0123456789abcdef".repeat(4);
        let args = vec![
            "js-names=mangled".to_owned(),
            format!("js-producer={digest}"),
        ];
        let diagnostics = Collected::default();
        let opts = parse_args(&args, &diagnostics);
        assert!(diagnostics.errors.borrow().is_empty());
        assert!(diagnostics.warnings.borrow().is_empty());
        assert_eq!(
            format!("{opts:?}"),
            format!("{:?}", opts_of("js-names=mangled"))
        );
        assert_eq!(crate::item::normalized_emit_args(&args), "js-names=mangled");
        for value in ["", "00", &"A".repeat(64), &"g".repeat(64)] {
            let (_, diagnostics) = parse_line(&format!("js-producer={value}"));
            assert_eq!(diagnostics.errors.borrow().len(), 1, "{value}");
        }
    }

    #[test]
    fn default_options_match_the_cleaned_contract() {
        let opts = opts_of("");

        assert_eq!(StrRepr::default(), StrRepr::Bytes);
        assert_eq!(Opts::default().link.str_repr, StrRepr::Bytes);
        assert_eq!(opts.link.str_repr, StrRepr::Bytes);
        assert_eq!(opts.link.ecma_target, EcmaTarget::Latest);
        assert_eq!(opts.optimizer_mode(), OptimizerMode::Off);
        assert!(!opts.is_optimized());
        assert_eq!(ThinLtoMode::default(), ThinLtoMode::Auto);
        assert_eq!(opts.link.thin_lto, ThinLtoMode::Auto);
        assert!(!opts.use_thin_lto());
        assert!(opts.link.fast_dev);
        assert!(opts.use_fast_dev());
        assert!(!opts.link.dev_modules);
        assert!(!opts.use_dev_modules());
        assert!(!opts.link.lane_sidecar);
        assert_eq!(opts.link.lane_report, None);
        assert_eq!(opts.link.jir_dump_conflicts, None);
        assert_eq!(opts.link.profile, None);
    }

    #[test]
    fn every_lane_option_and_compat_noop_is_parsed_and_validated() {
        let opts = opts_of(
            "js-jir=on js-lane=jir js-cleanup=on js-cleanup=off \
             js-jir-typed-storage=on js-jir-typed-storage=off \
             js-jir-ready-futures=on js-jir-ready-futures=off \
             js-lane-sidecar=on js-lane-report=/out/lane.json \
             js-jir-dump-conflicts=/out/conflicts.json",
        );
        assert!(opts.link.lane_sidecar);
        assert!(opts.needs_lane_telemetry());
        assert_eq!(opts.link.lane_report.as_deref(), Some("/out/lane.json"));
        assert_eq!(
            opts.link.jir_dump_conflicts.as_deref(),
            Some("/out/conflicts.json")
        );

        assert!(!opts_of("js-lane-sidecar=off").link.lane_sidecar);
        assert!(opts_of("js-lane-report=/out/lane.json").needs_lane_telemetry());
        assert!(opts_of("js-opt-report=/out/opt.json").needs_lane_telemetry());
        if std::env::var_os("RCGJS_LANE_SIDECAR").as_deref() != Some(std::ffi::OsStr::new("1"))
            && std::env::var_os("RCGJS_COST_PROFILE").as_deref() != Some(std::ffi::OsStr::new("1"))
        {
            assert!(!opts_of("").needs_lane_telemetry());
        }

        // The promoted set defaults to every class and narrows to what a promotion round names.
        assert_eq!(Opts::default().link.lane_classes, ItemClass::all());
        assert!(Opts::default()
            .link
            .lane_classes
            .contains(ItemClass::VTABLE));
        assert_eq!(
            opts_of("js-lane-classes=scalar-leaf,aggregate")
                .link
                .lane_classes,
            ItemClass::SCALAR_LEAF.union(ItemClass::AGGREGATE)
        );
        assert_eq!(
            opts_of("js-lane-classes=none").link.lane_classes,
            ItemClass::empty()
        );
        assert_eq!(
            opts_of("js-lane-classes=all").link.lane_classes,
            ItemClass::all()
        );

        // Names are sorted and deduplicated, whether they arrive in one option or several.
        assert_eq!(
            opts_of("js-lane-only=b$h2,a$h1 js-lane-only=a$h1")
                .link
                .lane_only,
            vec!["a$h1".to_owned(), "b$h2".to_owned()]
        );
        assert!(Opts::default().link.lane_only.is_empty());

        for (line, expected) in [
            ("js-lane=fast", "`fast` is not a valid `js-lane`"),
            ("js-lane=baseline", "`baseline` is not a valid `js-lane`"),
            ("js-lane=shadow", "`shadow` is not a valid `js-lane`"),
            ("js-jir=off", "`off` is not a valid `js-jir`"),
            ("js-jir=maybe", "`maybe` is not a valid `js-jir`"),
            ("js-cleanup=maybe", "`maybe` is not a valid `js-cleanup`"),
            (
                "js-jir-typed-storage=maybe",
                "`maybe` is not a valid `js-jir-typed-storage`",
            ),
            (
                "js-jir-ready-futures=maybe",
                "`maybe` is not a valid `js-jir-ready-futures`",
            ),
            (
                "js-lane-sidecar=maybe",
                "`maybe` is not a valid `js-lane-sidecar`",
            ),
            (
                "js-lane-sidecar",
                "`-Cllvm-args=js-lane-sidecar` needs a value",
            ),
            (
                "js-lane-report",
                "`-Cllvm-args=js-lane-report` needs a value",
            ),
            (
                "js-jir-dump-conflicts",
                "`-Cllvm-args=js-jir-dump-conflicts` needs a value",
            ),
            (
                "js-lane-classes=scalars",
                "`scalars` is not a valid `js-lane-classes`",
            ),
            ("js-lane-only", "`-Cllvm-args=js-lane-only` needs a value"),
            ("js-opt=report", "`report` is not a valid `js-opt`"),
        ] {
            let (_, collected) = parse_line(line);
            let errors = collected.errors.borrow();
            assert_eq!(errors.len(), 1, "{line}: {errors:?}");
            assert!(errors[0].starts_with(expected), "{line}: {errors:?}");
        }
    }

    #[test]
    fn a_profile_expands_to_the_options_it_names() {
        assert!(!Profile::Dev.is_release());
        assert!(Profile::ReleaseFast.is_release());
        assert!(Profile::ReleaseSpeed.is_release());
        assert!(Profile::ReleaseSize.is_release());
        for profile in [
            Profile::Dev,
            Profile::ReleaseFast,
            Profile::ReleaseSpeed,
            Profile::ReleaseSize,
        ] {
            assert_eq!(profile.emit_args(), &[] as &[&str]);
        }

        let dev = opts_of("js-profile=dev");
        assert_eq!(dev.link.profile, Some(Profile::Dev));
        assert_eq!(dev.optimizer_mode(), OptimizerMode::Off);
        assert_eq!(dev.link.optimizer.pass_mask(), OptimizerPassMask::ALL);
        assert!(!dev.is_optimized());
        assert!(!dev.esm_var_statics());
        assert_eq!(dev.link.ecma_target, EcmaTarget::Latest);
        assert_eq!(dev.link.str_repr, StrRepr::Bytes);
        assert_eq!(dev.link.minify, MinifyMode::Off);

        // `release` and legacy `release-balanced` both alias `ReleaseSpeed`.
        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-speed"), Some(Profile::ReleaseSpeed));
        assert_eq!(
            Profile::parse("release-balanced"),
            Some(Profile::ReleaseSpeed)
        );
        assert_eq!(Profile::parse("release-size"), Some(Profile::ReleaseSize));
        assert_eq!(Profile::parse("report"), None);

        let speed_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
        for (name, expected_profile, expected_target, expected_passes, expected_var) in [
            (
                "release",
                Profile::ReleaseSpeed,
                EcmaTarget::Latest,
                speed_passes,
                true,
            ),
            (
                "release-speed",
                Profile::ReleaseSpeed,
                EcmaTarget::Latest,
                speed_passes,
                true,
            ),
            (
                "release-balanced",
                Profile::ReleaseSpeed,
                EcmaTarget::Latest,
                speed_passes,
                true,
            ),
            (
                "release-size",
                Profile::ReleaseSize,
                EcmaTarget::Es2018,
                OptimizerPassMask::ALL,
                false,
            ),
        ] {
            let opts = opts_of(&format!("js-profile={name}"));
            assert_eq!(opts.link.profile, Some(expected_profile), "{name}");
            assert_eq!(opts.link.ecma_target, expected_target, "{name}");
            assert_eq!(opts.link.optimizer.pass_mask(), expected_passes, "{name}");
            assert_eq!(opts.esm_var_statics(), expected_var, "{name}");
            assert_eq!(opts.link.str_repr, StrRepr::Bytes, "{name}");
            assert_eq!(opts.link.minify, MinifyMode::All, "{name}");
            assert!(opts.link.minify.is_enabled(), "{name}");
            assert!(opts.link.minify.renames_items(), "{name}");
            assert_eq!(opts.optimizer_mode(), OptimizerMode::On, "{name}");
            assert!(opts.is_optimized(), "{name}");
            // Minification decides the header comments, and it does so after the profile.
            assert!(!opts.link.comments, "{name}");
        }

        let (_, collected) = parse_line("js-profile=report");
        assert_eq!(collected.errors.borrow().len(), 1);
        let (_, collected) = parse_line("js-profile=bogus");
        assert_eq!(collected.errors.borrow().len(), 1);
        let (_, collected) = parse_line("js-profile");
        assert_eq!(collected.errors.borrow().len(), 1);
    }

    #[test]
    fn all_profiles_default_to_byte_strings_while_overrides_keep_utf16() {
        assert_eq!(opts_of("").link.str_repr, StrRepr::Bytes);
        assert_eq!(opts_of("js-lane=jir").link.str_repr, StrRepr::Bytes);
        assert_eq!(opts_of("js-str=utf16").link.str_repr, StrRepr::Utf16);
        assert_eq!(opts_of("js-str=bytes").link.str_repr, StrRepr::Bytes);

        for profile in [
            "dev",
            "release",
            "release-fast",
            "fast-release",
            "release-speed",
            "release-balanced",
            "release-size",
        ] {
            let default_opts = opts_of(&format!("js-profile={profile}"));
            assert_eq!(default_opts.link.str_repr, StrRepr::Bytes, "{profile}");

            for line in [
                format!("js-profile={profile} js-str=utf16"),
                format!("js-str=utf16 js-profile={profile}"),
            ] {
                let overridden = opts_of(&line);
                assert_eq!(overridden.link.str_repr, StrRepr::Utf16, "{line}");
            }
        }

        // `js-str` is link-only and never joins normalized emit args or sysroot keys.
        let with_bytes = [
            "js-profile=release-size".to_owned(),
            "js-str=bytes".to_owned(),
        ];
        let with_utf16 = [
            "js-profile=release-size".to_owned(),
            "js-str=utf16".to_owned(),
        ];
        assert_eq!(crate::item::normalized_emit_args(&with_bytes), "");
        assert_eq!(
            crate::item::normalized_emit_args(&with_bytes),
            crate::item::normalized_emit_args(&with_utf16)
        );
    }

    #[test]
    fn minification_preserves_source_maps() {
        let (opts, collected) = parse_line("js-minify=on js-source-map=on");

        assert_eq!(opts.link.minify, MinifyMode::All);
        assert!(opts.link.source_map);
        assert!(collected.errors.borrow().is_empty());
        assert!(collected.warnings.borrow().is_empty());
    }

    #[test]
    fn explicit_minify_overrides_release_profile_defaults() {
        for line in [
            "js-profile=release-speed js-minify=locals",
            "js-minify=locals js-profile=release-speed",
            "js-profile=release-size js-minify=locals",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.link.minify, MinifyMode::Locals, "{line}");
            assert!(opts.link.minify.is_enabled(), "{line}");
            assert!(!opts.link.minify.renames_items(), "{line}");
        }
        assert_eq!(
            opts_of("js-profile=release-speed js-minify=off")
                .link
                .minify,
            MinifyMode::Off
        );
        assert_eq!(
            opts_of("js-profile=release-size js-minify=off").link.minify,
            MinifyMode::Off
        );
    }

    #[test]
    fn an_explicit_option_beats_the_profile_on_either_side_of_it() {
        for line in [
            "js-profile=release-size js-minify=off js-ecma-target=latest",
            "js-minify=off js-ecma-target=latest js-profile=release-size",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.link.profile, Some(Profile::ReleaseSize), "{line}");
            assert_eq!(opts.link.minify, MinifyMode::Off, "{line}");
            assert_eq!(opts.link.ecma_target, EcmaTarget::Latest, "{line}");
            // Nothing the profile decided and the command line did not is disturbed.
            assert_eq!(opts.optimizer_mode(), OptimizerMode::On, "{line}");
            assert!(opts.is_optimized(), "{line}");
        }

        for line in [
            "js-profile=release-speed js-opt=off",
            "js-opt=off js-profile=release-speed",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.link.profile, Some(Profile::ReleaseSpeed), "{line}");
            assert_eq!(opts.optimizer_mode(), OptimizerMode::Off, "{line}");
            assert!(!opts.is_optimized(), "{line}");
        }

        let opts = opts_of("js-opt=on js-profile=dev");
        assert_eq!(opts.optimizer_mode(), OptimizerMode::On);
        assert!(opts.is_optimized());
        assert_eq!(opts.link.profile, Some(Profile::Dev));

        // Profiles are overlaid in order: a later `dev` or `release-size` resets every field it sets.
        let opts = opts_of("js-profile=release-speed js-profile=dev");
        assert_eq!(opts.link.profile, Some(Profile::Dev));
        assert_eq!(opts.optimizer_mode(), OptimizerMode::Off);
        assert_eq!(opts.link.optimizer.pass_mask(), OptimizerPassMask::ALL);
        assert_eq!(opts.link.minify, MinifyMode::Off);
        assert_eq!(opts.link.ecma_target, EcmaTarget::Latest);
        assert_eq!(opts.link.str_repr, StrRepr::Bytes);

        let opts = opts_of("js-profile=release-speed js-profile=release-size");
        assert_eq!(opts.link.profile, Some(Profile::ReleaseSize));
        assert_eq!(opts.link.ecma_target, EcmaTarget::Es2018);
        assert_eq!(opts.link.optimizer.pass_mask(), OptimizerPassMask::ALL);
        assert!(opts.applies(OptimizerPass::LinkDedup));
    }

    #[test]
    fn release_speed_vs_release_size_ecma_target_and_link_dedup_overrides() {
        // Default / unprofiled `Opts` keeps `Latest` and `LinkDedup` enabled when `js-opt=on`.
        let unprofiled_opt = opts_of("js-opt=on");
        assert_eq!(unprofiled_opt.link.profile, None);
        assert_eq!(unprofiled_opt.link.ecma_target, EcmaTarget::Latest);
        assert!(unprofiled_opt.applies(OptimizerPass::LinkDedup));
        assert!(!unprofiled_opt.esm_var_statics());

        // `ReleaseSpeed` defaults to `Latest` and disables `LinkDedup` while keeping all other
        // optimizer passes enabled.
        let speed = opts_of("js-profile=release-speed");
        assert_eq!(speed.link.ecma_target, EcmaTarget::Latest);
        assert!(!speed.applies(OptimizerPass::LinkDedup));
        for pass in [
            OptimizerPass::Sroa,
            OptimizerPass::AstDce,
            OptimizerPass::FuturePoller,
            OptimizerPass::NativeRepresentations,
        ] {
            assert!(speed.applies(pass), "{pass:?}");
        }
        assert!(speed.esm_var_statics());

        // `ReleaseSize` keeps `Es2018` and `LinkDedup` enabled.
        let size = opts_of("js-profile=release-size");
        assert_eq!(size.link.ecma_target, EcmaTarget::Es2018);
        for pass in OptimizerPass::ORDERED {
            assert!(size.applies(pass), "{pass:?}");
        }
        assert!(!size.esm_var_statics());

        // Explicit `js-ecma-target=2018` beats `release-speed` on either side.
        for line in [
            "js-profile=release-speed js-ecma-target=2018",
            "js-ecma-target=2018 js-profile=release-speed",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.link.ecma_target, EcmaTarget::Es2018, "{line}");
            assert!(!opts.applies(OptimizerPass::LinkDedup), "{line}");
        }

        // Explicit `js-opt-passes=link-dedup` selects only `LinkDedup` on either side.
        for line in [
            "js-profile=release-speed js-opt-passes=link-dedup",
            "js-opt-passes=link-dedup js-profile=release-speed",
        ] {
            let opts = opts_of(line);
            assert!(opts.applies(OptimizerPass::LinkDedup), "{line}");
            assert!(!opts.applies(OptimizerPass::Sroa), "{line}");
        }

        // Relative `+link-dedup` re-enables `LinkDedup` while preserving the rest of `release-speed`.
        for line in [
            "js-profile=release-speed js-opt-passes=+link-dedup",
            "js-opt-passes=+link-dedup js-profile=release-speed",
            "js-profile=release-speed js-opt-passes=all",
        ] {
            let opts = opts_of(line);
            assert_eq!(
                opts.link.optimizer.pass_mask(),
                OptimizerPassMask::ALL,
                "{line}"
            );
            assert!(opts.applies(OptimizerPass::LinkDedup), "{line}");
            assert!(opts.applies(OptimizerPass::Sroa), "{line}");
        }

        // Relative `-link-dedup` disables `LinkDedup` on top of `release-size`.
        for line in [
            "js-profile=release-size js-opt-passes=-link-dedup",
            "js-opt-passes=-link-dedup js-profile=release-size",
        ] {
            let opts = opts_of(line);
            assert!(!opts.applies(OptimizerPass::LinkDedup), "{line}");
            assert!(opts.applies(OptimizerPass::Sroa), "{line}");
        }

        // Disabling the optimizer turns off `esm_var_statics` too.
        assert!(!opts_of("js-profile=release-speed js-opt=off").esm_var_statics());

        // Malformed delta specs report an error.
        for bad in [
            "js-opt-passes=",
            "js-opt-passes=+",
            "js-opt-passes=-",
            "js-opt-passes=+bogus",
            "js-opt-passes=+link-dedup,sroa",
            "js-opt-passes=sroa,+link-dedup",
        ] {
            let (_, collected) = parse_line(bad);
            assert_eq!(collected.errors.borrow().len(), 1, "{bad}");
        }
    }

    #[test]
    fn the_ecma_target_is_validated() {
        assert_eq!(
            opts_of("js-ecma-target=2018").link.ecma_target,
            EcmaTarget::Es2018
        );
        assert_eq!(
            opts_of("js-ecma-target=latest").link.ecma_target,
            EcmaTarget::Latest
        );
        for line in ["js-ecma-target=2021", "js-ecma-target"] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
        }
    }

    #[test]
    fn chunk_entry_registration_is_explicit() {
        assert_eq!(opts_of("").esm(), None);
        assert!(!opts_of("js-modules=esm").esm().unwrap().chunk_registry);
        assert!(
            opts_of("js-modules=esm js-chunk-registry=on")
                .esm()
                .unwrap()
                .chunk_registry
        );
        assert!(
            !opts_of("js-modules=esm js-chunk-registry=off")
                .esm()
                .unwrap()
                .chunk_registry
        );
        let (_, collected) = parse_line("js-chunk-registry=maybe");
        assert_eq!(collected.errors.borrow().len(), 1);
    }

    #[test]
    fn the_jir_lane_runs_the_optimizer_itself() {
        for line in [
            "js-lane=jir js-opt=on",
            "js-profile=release-size js-opt=on",
            "js-opt=on js-profile=release-size js-opt=off",
        ] {
            let (_, collected) = parse_line(line);
            assert_eq!(
                collected.errors.borrow().as_slice(),
                [] as [String; 0],
                "{line}"
            );
        }
    }

    #[test]
    fn the_flat_call_abi_is_on_by_default_and_can_be_turned_off() {
        assert!(opts_of("").link.flat_abi);
        assert!(!opts_of("js-jir-flat-abi=off").link.flat_abi);
        let (_, collected) = parse_line("js-jir-flat-abi=maybe");
        assert_eq!(collected.errors.borrow().len(), 1);
    }

    #[test]
    fn the_alloc_weight_defaults_to_24_and_parses_an_integer() {
        assert_eq!(opts_of("").weight_alloc(), 24);
        assert_eq!(
            opts_of("js-opt=on js-opt-weight-alloc=40").weight_alloc(),
            40
        );
        assert_eq!(opts_of("js-opt=on js-opt-weight-alloc=0").weight_alloc(), 0);
        let (_, collected) = parse_line("js-opt-weight-alloc=heavy");
        assert_eq!(collected.errors.borrow().len(), 1);
        // Link-only: the cost model runs at link time, so the option must never join the
        // emit-args key two objects are held to agree on.
        let args = [
            "js-opt-weight-alloc=40".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(crate::item::normalized_emit_args(&args), "js-names=mangled");
    }

    #[test]
    fn jir_lane_and_chunks_work_together() {
        let (_, collected) = parse_line("js-lane=jir js-modules=esm js-chunk=main:rust_entry");
        assert!(collected.errors.borrow().is_empty());
        let (_, collected) = parse_line("js-lane-report=/out/lane.json");
        assert_eq!(collected.warnings.borrow().as_slice(), [] as [String; 0]);
    }

    #[test]
    fn an_unknown_key_still_warns_rather_than_being_ignored() {
        let (_, collected) = parse_line("js-jir-lane=on");
        let warnings = collected.warnings.borrow();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("is not understood"), "{warnings:?}");
    }

    #[test]
    fn workspace_sources_are_compared_after_lexical_normalization() {
        let root = Path::new("examples/optimizer-tests/workspace");
        let mut opts = Opts::default();
        opts.link.workspace_root = Some(root.to_path_buf());

        assert!(opts.is_workspace_source("./examples/optimizer-tests/workspace/diagnostics.rs"));
        assert!(is_workspace_source(
            &opts,
            "examples/optimizer-tests/workspace/nested/../diagnostics.rs"
        ));
        assert!(!opts.is_workspace_source("examples/optimizer-tests/workspace/../dependency.rs"));
        assert!(!Opts::default().is_workspace_source("examples/optimizer-tests/workspace/a.rs"));

        assert!(is_source_within(
            root,
            Path::new("./examples/optimizer-tests/workspace/diagnostics.rs")
        ));
        assert!(is_source_within(
            root,
            Path::new("examples/optimizer-tests/workspace/nested/../diagnostics.rs")
        ));
        assert!(!is_source_within(
            root,
            Path::new("examples/optimizer-tests/workspace/../dependency.rs")
        ));
        assert!(!is_source_within(
            root,
            Path::new("examples/optimizer-tests/workspace-other/source.rs")
        ));
    }

    #[test]
    fn current_directory_root_does_not_admit_a_parent_source() {
        assert!(is_source_within(Path::new("."), Path::new("src/lib.rs")));
        assert!(!is_source_within(
            Path::new("."),
            Path::new("../dependency/src/lib.rs")
        ));
        assert!(!is_source_within(
            Path::new("."),
            Path::new("/absolute/src/lib.rs")
        ));
    }

    #[test]
    fn optimizer_pass_masks_are_canonical_and_deduplicated() {
        let mask = OptimizerPassMask::parse(
            "link-dedup,native-representations,future-poller,ast-dce,sroa,future-poller",
        )
        .unwrap();
        let names: Vec<_> = mask.ordered().map(OptimizerPass::as_str).collect();

        assert_eq!(
            names,
            [
                "sroa",
                "ast-dce",
                "future-poller",
                "native-representations",
                "link-dedup"
            ]
        );
        assert_eq!(OptimizerPassMask::parse("all"), Some(mask));
        assert_eq!(
            OptimizerPassMask::parse("none"),
            Some(OptimizerPassMask::NONE)
        );
        assert_eq!(OptimizerPassMask::parse("unknown"), None);
    }

    #[test]
    fn optimizer_modes_control_pass_application() {
        let mask = OptimizerPassMask::parse("ast-dce").unwrap();
        let mut opts = Opts::default();
        opts.link.optimizer = OptimizerConfig::Off {
            requested_passes: mask,
        };
        assert!(!opts.is_optimized());
        assert!(!opts.applies(OptimizerPass::AstDce));
        assert_eq!(opts.enabled_passes().count(), 0);
        assert_eq!(
            opts.requested_passes().collect::<Vec<_>>(),
            vec![OptimizerPass::AstDce]
        );

        opts.link.optimizer = OptimizerConfig::On {
            passes: mask,
            warnings: true,
            weight_alloc: DEFAULT_WEIGHT_ALLOC,
        };
        assert!(opts.is_optimized());
        assert!(opts.applies(OptimizerPass::AstDce));
        assert!(!opts.applies(OptimizerPass::FuturePoller));
        assert_eq!(
            opts.enabled_passes().collect::<Vec<_>>(),
            vec![OptimizerPass::AstDce]
        );
    }

    #[test]
    fn runtime_mode_is_parsed_validated_and_link_only() {
        assert_eq!(opts_of("").runtime_mode(), RuntimeMode::External);
        assert_eq!(
            opts_of("js-runtime=external").runtime_mode(),
            RuntimeMode::External
        );
        assert_eq!(
            opts_of("js-runtime=inline").link.runtime,
            RuntimeDelivery::Inline
        );
        assert_eq!(
            opts_of("js-runtime=none").link.runtime,
            RuntimeDelivery::None
        );
        assert_eq!(opts_of("js-runtime=external").esm_shim_module(), None);
        assert_eq!(
            opts_of("js-modules=esm js-runtime=external js-shim-module=./rt.mjs").esm_shim_module(),
            Some("./rt.mjs")
        );

        assert_eq!(RuntimeMode::External.as_str(), "external");
        assert_eq!(RuntimeMode::Inline.as_str(), "inline");
        assert_eq!(RuntimeMode::None.as_str(), "none");
        assert_eq!(RuntimeMode::parse("external"), Some(RuntimeMode::External));
        assert_eq!(RuntimeMode::parse("inline"), Some(RuntimeMode::Inline));
        assert_eq!(RuntimeMode::parse("none"), Some(RuntimeMode::None));
        assert_eq!(RuntimeMode::parse("bundled"), None);

        for line in ["js-runtime=bundled", "js-runtime=", "js-runtime"] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
        }

        // Link-only: `js-runtime` must never join normalized emit args or sysroot keys.
        let args = [
            "js-runtime=inline".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(crate::item::normalized_emit_args(&args), "js-names=mangled");
    }

    #[test]
    fn discover_chunks_is_parsed_validated_and_link_only() {
        assert_eq!(opts_of("").link.module, ModuleConfig::Script);
        assert_eq!(
            opts_of("js-modules=esm").esm().unwrap().discover_chunks,
            DiscoverChunks::Auto
        );
        assert_eq!(
            opts_of("js-modules=esm js-discover-chunks=auto")
                .esm()
                .unwrap()
                .discover_chunks,
            DiscoverChunks::Auto
        );
        assert_eq!(
            opts_of("js-modules=esm js-discover-chunks=off")
                .esm()
                .unwrap()
                .discover_chunks,
            DiscoverChunks::Off
        );
        assert_eq!(
            opts_of("js-modules=esm js-discover-chunks=on")
                .esm()
                .unwrap()
                .discover_chunks,
            DiscoverChunks::On
        );

        assert_eq!(DiscoverChunks::Auto.as_str(), "auto");
        assert_eq!(DiscoverChunks::On.as_str(), "on");
        assert_eq!(DiscoverChunks::Off.as_str(), "off");
        assert_eq!(DiscoverChunks::parse("auto"), Some(DiscoverChunks::Auto));
        assert_eq!(DiscoverChunks::parse("on"), Some(DiscoverChunks::On));
        assert_eq!(DiscoverChunks::parse("off"), Some(DiscoverChunks::Off));
        assert_eq!(DiscoverChunks::parse("always"), None);

        // `on` requires `js-modules=esm`.
        let (_, collected) = parse_line("js-discover-chunks=on");
        let errors = collected.errors.borrow();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("js-modules=esm"), "{errors:?}");

        for line in [
            "js-discover-chunks=always",
            "js-discover-chunks=",
            "js-discover-chunks",
        ] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
        }

        // Link-only: `js-discover-chunks` must never join normalized emit args or sysroot keys.
        let args = [
            "js-discover-chunks=on".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(crate::item::normalized_emit_args(&args), "js-names=mangled");
    }

    #[test]
    fn raw_opts_validate_rejects_script_chunks_and_collisions() {
        let mut bad_script = RawOpts::default();
        bad_script
            .chunks
            .push(("main".to_owned(), "entry".to_owned()));
        let errs = bad_script.validate().unwrap_err();
        assert_eq!(errs.len(), 1);
        assert!(errs[0].contains("js-modules=esm"), "{errs:?}");

        let mut bad_collision = RawOpts {
            modules: Modules::Esm,
            ..RawOpts::default()
        };
        bad_collision
            .chunks
            .push(("shared".to_owned(), "entry".to_owned()));
        let errs = bad_collision.validate().unwrap_err();
        assert_eq!(errs.len(), 1);
        assert!(
            errs[0].contains("same name as the shared chunk"),
            "{errs:?}"
        );

        let mut valid_esm = RawOpts {
            modules: Modules::Esm,
            ..RawOpts::default()
        };
        valid_esm
            .chunks
            .push(("app".to_owned(), "entry".to_owned()));
        let opts = valid_esm.validate().expect("valid ESM chunk opts");
        assert!(opts.is_esm());
        assert_eq!(opts.chunks(), &[("app".to_owned(), "entry".to_owned())]);
    }

    #[test]
    fn cache_dir_is_parsed_validated_and_link_only() {
        assert_eq!(opts_of("").link.cache_dir, None);
        assert_eq!(
            opts_of("js-cache-dir=/tmp/cache").link.cache_dir,
            Some(PathBuf::from("/tmp/cache"))
        );
        for line in ["js-cache-dir=", "js-cache-dir"] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
        }
        // Strictly link-only: must never join normalized emit args or sysroot keys.
        let args = [
            "js-cache-dir=/tmp/cache".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(crate::item::normalized_emit_args(&args), "js-names=mangled");
    }

    #[test]
    fn release_fast_profile_and_thin_lto_flag_are_parsed_validated_and_link_only() {
        assert_eq!(ThinLtoMode::Auto.as_str(), "auto");
        assert_eq!(ThinLtoMode::On.as_str(), "on");
        assert_eq!(ThinLtoMode::Off.as_str(), "off");
        assert_eq!(ThinLtoMode::parse("auto"), Some(ThinLtoMode::Auto));
        assert_eq!(ThinLtoMode::parse("on"), Some(ThinLtoMode::On));
        assert_eq!(ThinLtoMode::parse("off"), Some(ThinLtoMode::Off));
        assert_eq!(ThinLtoMode::parse("maybe"), None);

        assert_eq!(Profile::parse("release-fast"), Some(Profile::ReleaseFast));
        assert_eq!(Profile::parse("fast-release"), Some(Profile::ReleaseFast));

        let expected_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
        for name in ["release-fast", "fast-release"] {
            let opts = opts_of(&format!("js-profile={name}"));
            assert_eq!(opts.link.profile, Some(Profile::ReleaseFast), "{name}");
            assert_eq!(opts.optimizer_mode(), OptimizerMode::On, "{name}");
            assert!(opts.is_optimized(), "{name}");
            assert_eq!(opts.link.optimizer.pass_mask(), expected_passes, "{name}");
            assert!(!opts.applies(OptimizerPass::LinkDedup), "{name}");
            assert_eq!(opts.link.minify, MinifyMode::Locals, "{name}");
            assert!(opts.link.minify.is_enabled(), "{name}");
            assert!(!opts.link.minify.renames_items(), "{name}");
            assert_eq!(opts.link.ecma_target, EcmaTarget::Es2018, "{name}");
            assert_eq!(opts.link.str_repr, StrRepr::Bytes, "{name}");
            assert!(!opts.link.comments, "{name}");
            assert!(!opts.esm_var_statics(), "{name}");
            assert_eq!(opts.link.thin_lto, ThinLtoMode::Auto, "{name}");
            assert!(opts.use_thin_lto(), "{name}");
        }

        // `release-fast` explicitly disables comments even if minification is overridden off,
        // while an explicit `js-comments=on` still wins.
        assert!(
            !opts_of("js-profile=release-fast js-minify=off")
                .link
                .comments
        );
        assert!(
            opts_of("js-profile=release-fast js-minify=off js-comments=on")
                .link
                .comments
        );
        assert!(
            opts_of("js-profile=release-fast js-profile=dev")
                .link
                .comments
        );

        // `use_thin_lto()` requires optimization to be active and respects `auto`/`on`/`off`.
        assert!(!opts_of("js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=dev js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=release-fast js-opt=off").use_thin_lto());
        assert!(!opts_of("js-profile=release-fast js-opt=off js-thin-lto=on").use_thin_lto());

        assert!(opts_of("js-opt=on js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-opt=on js-thin-lto=auto").use_thin_lto());
        assert!(!opts_of("js-opt=on js-thin-lto=off").use_thin_lto());

        assert!(!opts_of("js-profile=release-speed").use_thin_lto());
        assert!(opts_of("js-profile=release-speed js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=release-size").use_thin_lto());
        assert!(opts_of("js-profile=release-size js-thin-lto=on").use_thin_lto());

        for line in [
            "js-profile=release-fast js-thin-lto=off",
            "js-thin-lto=off js-profile=release-fast",
            "js-profile=fast-release js-thin-lto=off",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.link.thin_lto, ThinLtoMode::Off, "{line}");
            assert!(!opts.use_thin_lto(), "{line}");
        }

        for bad in ["js-thin-lto=maybe", "js-thin-lto=", "js-thin-lto"] {
            let (_, collected) = parse_line(bad);
            assert_eq!(collected.errors.borrow().len(), 1, "{bad}");
        }

        // Both `js-profile=release-fast`/`fast-release` and `js-thin-lto=...` are strictly
        // link-only and must never join normalized emit args or sysroot keys.
        for profile in ["release-fast", "fast-release"] {
            for mode in ["auto", "on", "off"] {
                let args = [
                    format!("js-profile={profile}"),
                    format!("js-thin-lto={mode}"),
                ];
                assert_eq!(
                    crate::item::normalized_emit_args(&args),
                    "",
                    "{profile}/{mode}"
                );
            }
        }
        let with_names = [
            "js-profile=release-fast".to_owned(),
            "js-thin-lto=on".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(
            crate::item::normalized_emit_args(&with_names),
            "js-names=mangled"
        );
    }

    #[test]
    fn fast_dev_and_dev_modules_flags_are_parsed_validated_and_link_only() {
        // Defaults: fast_dev=on, dev_modules=off.
        let default_opts = opts_of("");
        assert!(default_opts.link.fast_dev);
        assert!(default_opts.use_fast_dev());
        assert!(!default_opts.link.dev_modules);
        assert!(!default_opts.use_dev_modules());

        // `use_fast_dev()` requires optimization to be off.
        assert!(opts_of("js-profile=dev").use_fast_dev());
        assert!(opts_of("js-profile=dev js-fast-dev=on").use_fast_dev());
        assert!(!opts_of("js-profile=dev js-fast-dev=off").use_fast_dev());
        assert!(!opts_of("js-fast-dev=off").link.fast_dev);
        assert!(!opts_of("js-fast-dev=off").use_fast_dev());
        assert!(!opts_of("js-opt=on").use_fast_dev());
        assert!(!opts_of("js-opt=on js-fast-dev=on").use_fast_dev());
        assert!(!opts_of("js-profile=release-fast").use_fast_dev());
        assert!(!opts_of("js-profile=release-speed").use_fast_dev());
        assert!(!opts_of("js-profile=release-size").use_fast_dev());

        // `use_dev_modules()` requires unoptimized ESM mode plus `js-dev-modules=on`.
        assert!(!opts_of("js-dev-modules=on").use_dev_modules());
        assert!(opts_of("js-dev-modules=on").link.dev_modules);
        assert!(!opts_of("js-modules=script js-dev-modules=on").use_dev_modules());
        assert!(!opts_of("js-modules=esm js-dev-modules=off").use_dev_modules());
        assert!(opts_of("js-modules=esm js-dev-modules=on").use_dev_modules());
        assert!(opts_of("js-profile=dev js-modules=esm js-dev-modules=on").use_dev_modules());
        assert!(!opts_of("js-opt=on js-modules=esm js-dev-modules=on").use_dev_modules());
        assert!(
            !opts_of("js-profile=release-fast js-modules=esm js-dev-modules=on").use_dev_modules()
        );
        assert!(
            !opts_of("js-profile=release-speed js-modules=esm js-dev-modules=on").use_dev_modules()
        );

        for bad in [
            "js-fast-dev=auto",
            "js-fast-dev=",
            "js-fast-dev",
            "js-dev-modules=auto",
            "js-dev-modules=",
            "js-dev-modules",
        ] {
            let (_, collected) = parse_line(bad);
            assert_eq!(collected.errors.borrow().len(), 1, "{bad}");
        }

        // Both flags are strictly link-only and never join normalized emit args.
        for args in [
            vec!["js-fast-dev=on".to_owned(), "js-dev-modules=on".to_owned()],
            vec![
                "js-fast-dev=off".to_owned(),
                "js-dev-modules=off".to_owned(),
            ],
        ] {
            assert_eq!(crate::item::normalized_emit_args(&args), "");
        }
        let with_names = [
            "js-fast-dev=off".to_owned(),
            "js-dev-modules=on".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(
            crate::item::normalized_emit_args(&with_names),
            "js-names=mangled"
        );
    }
}
