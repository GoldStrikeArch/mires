//! rustc splits `-Cllvm-args` on whitespace. [`parse_args`] applies profiles
//! before individual flags so explicit overrides win regardless of argument order.
//! See [`RawOpts::apply_profile`] for the bundles.

use serde::{Deserialize, Deserializer, Serialize};

use std::borrow::Borrow;
use std::collections::BTreeSet;
use std::fmt;
use std::ops::Deref;
use std::path::{Path, PathBuf};

pub use mires_config::{
    ChunkExt, DiscoverChunks, EcmaTarget, Modules, Profile, RuntimeDelivery, RuntimeMode,
};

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
    /// Enable ThinLTO automatically for release profiles (`release-fast`, `release-speed`,
    /// `release-size`), and disable it otherwise.
    #[default]
    Auto,
    /// Enable ThinLTO whenever the optimizer is active (`js-opt=on`).
    On,
    /// Disable ThinLTO even under release profiles.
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

/// Writes `profile`'s settings into `opts`, before any explicit option is read.
pub fn apply_profile(profile: Profile, opts: &mut RawOpts) {
    opts.apply_profile(profile);
}

/// One independently selectable optimizer pass, in compiler execution order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum OptimizerPass {
    Sroa,
    AstDce,
    NativeRepresentations,
    LinkDedup,
}

impl OptimizerPass {
    pub const ORDERED: [Self; 4] = [
        Self::Sroa,
        Self::AstDce,
        Self::NativeRepresentations,
        Self::LinkDedup,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sroa => "sroa",
            Self::AstDce => "ast-dce",
            Self::NativeRepresentations => "native-representations",
            Self::LinkDedup => "link-dedup",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "sroa" => Some(Self::Sroa),
            "ast-dce" => Some(Self::AstDce),
            "native-representations" => Some(Self::NativeRepresentations),
            "link-dedup" => Some(Self::LinkDedup),
            _ => None,
        }
    }

    const fn bit(self) -> u8 {
        match self {
            Self::Sroa => 1 << 0,
            Self::AstDce => 1 << 1,
            Self::NativeRepresentations => 1 << 2,
            Self::LinkDedup => 1 << 3,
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

/// Default allocation-site weight in minified-byte equivalents for the representation cost model.
pub const DEFAULT_WEIGHT_ALLOC: u64 = 24;

/// A validated code-split chunk name usable as both a file stem and part of a module specifier.
///
/// The inner string is private so invalid chunk names can never be constructed directly or
/// smuggled across serialization boundaries:
///
/// ```compile_fail
/// use mires_object::opts::ChunkName;
/// let _ = ChunkName("bad/name".to_owned());
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub struct ChunkName(String);

impl ChunkName {
    /// Parses and validates `name` as a chunk name (`[A-Za-z0-9_-$]+`).
    pub fn parse(name: &str) -> Result<Self, String> {
        if is_chunk_name(name) {
            Ok(Self(name.to_owned()))
        } else {
            Err(format!("`{name}` is not a valid chunk name"))
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl Default for ChunkName {
    fn default() -> Self {
        Self("shared".to_owned())
    }
}

impl AsRef<str> for ChunkName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for ChunkName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl Deref for ChunkName {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for ChunkName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl PartialEq<str> for ChunkName {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for ChunkName {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for ChunkName {
    fn eq(&self, other: &String) -> bool {
        &self.0 == other
    }
}

impl<'de> Deserialize<'de> for ChunkName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Validated ES module code-splitting and chunking configuration.
///
/// Fields are private so duplicate chunk names, empty entry points, and collisions with
/// `shared_chunk` cannot be introduced by mutation or deserialization:
///
/// ```compile_fail
/// use mires_object::opts::{ChunkName, EsmConfig};
/// let mut cfg = EsmConfig::default();
/// cfg.shared_chunk = ChunkName::default();
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct EsmConfig {
    /// Explicit split chunks as `(name, entry)` pairs in request order. Empty means one file.
    chunks: Vec<(ChunkName, String)>,
    /// The name of the chunk holding what two or more chunks both reach.
    shared_chunk: ChunkName,
    /// Whether the linker auto-discovers `#[js_export(chunk = "...")]` splits.
    discover_chunks: DiscoverChunks,
    /// File extension for emitted code-split chunks (`.js`/`.d.ts` vs `.mjs`/`.d.mts`).
    chunk_ext: ChunkExt,
}

impl Default for EsmConfig {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            shared_chunk: ChunkName::default(),
            discover_chunks: DiscoverChunks::Auto,
            chunk_ext: ChunkExt::Js,
        }
    }
}

impl EsmConfig {
    /// Constructs a validated [`EsmConfig`], rejecting empty entry names, duplicate chunk names,
    /// and any chunk colliding with `shared_chunk`.
    pub fn try_new(
        chunks: Vec<(ChunkName, String)>,
        shared_chunk: ChunkName,
        discover_chunks: DiscoverChunks,
        chunk_ext: ChunkExt,
    ) -> Result<Self, Vec<String>> {
        let mut errors = Vec::new();
        let mut seen = BTreeSet::new();
        for (name, entry) in &chunks {
            if entry.is_empty() {
                errors.push(format!(
                    "`{name}:{entry}` is not a valid `js-chunk` \
                     (expected `<chunk name>:<entry point>`)"
                ));
                continue;
            }
            if name == &shared_chunk {
                errors.push(format!(
                    "the chunk `{name}` has the same name as the shared chunk; rename it or \
                     pass `-Cllvm-args=js-chunk-shared=<other name>`"
                ));
            }
            if !seen.insert(name.as_str()) {
                errors.push(format!("`-Cllvm-args=js-chunk={name}:..` was given twice"));
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        Ok(Self {
            chunks,
            shared_chunk,
            discover_chunks,
            chunk_ext,
        })
    }

    #[must_use]
    pub fn chunks(&self) -> &[(ChunkName, String)] {
        self.chunks.as_slice()
    }

    #[must_use]
    pub const fn shared_chunk(&self) -> &ChunkName {
        &self.shared_chunk
    }

    #[must_use]
    pub const fn discover_chunks(&self) -> DiscoverChunks {
        self.discover_chunks
    }

    #[must_use]
    pub const fn chunk_ext(&self) -> ChunkExt {
        self.chunk_ext
    }

    #[must_use]
    pub const fn with_discover_chunks(mut self, discover_chunks: DiscoverChunks) -> Self {
        self.discover_chunks = discover_chunks;
        self
    }

    #[must_use]
    pub const fn with_chunk_ext(mut self, chunk_ext: ChunkExt) -> Self {
        self.chunk_ext = chunk_ext;
        self
    }

    pub fn try_with_chunks(self, chunks: Vec<(ChunkName, String)>) -> Result<Self, Vec<String>> {
        Self::try_new(
            chunks,
            self.shared_chunk,
            self.discover_chunks,
            self.chunk_ext,
        )
    }

    pub fn try_with_shared_chunk(self, shared_chunk: ChunkName) -> Result<Self, Vec<String>> {
        Self::try_new(
            self.chunks,
            shared_chunk,
            self.discover_chunks,
            self.chunk_ext,
        )
    }
}

impl<'de> Deserialize<'de> for EsmConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawEsmConfig {
            chunks: Vec<(ChunkName, String)>,
            shared_chunk: ChunkName,
            #[serde(default)]
            discover_chunks: DiscoverChunks,
            #[serde(default)]
            chunk_ext: ChunkExt,
        }
        let raw = RawEsmConfig::deserialize(deserializer)?;
        Self::try_new(
            raw.chunks,
            raw.shared_chunk,
            raw.discover_chunks,
            raw.chunk_ext,
        )
        .map_err(|errs| serde::de::Error::custom(errs.join("; ")))
    }
}

/// Output formatting and minification mode.
///
/// Makes contradictory `minify != Off && comments == true` unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum EmitFormatting {
    /// Readable output with original names, optionally preceded by `// <def path>` comments.
    Readable { comments: bool },
    /// Compact printing and shortened local names (comments always omitted).
    MinifiedLocals,
    /// Compact printing, shortened local names, and link-time item renaming (comments always
    /// omitted).
    MinifiedAll,
}

impl Default for EmitFormatting {
    fn default() -> Self {
        Self::Readable { comments: true }
    }
}

impl EmitFormatting {
    #[must_use]
    pub const fn comments(self) -> bool {
        match self {
            Self::Readable { comments } => comments,
            Self::MinifiedLocals | Self::MinifiedAll => false,
        }
    }

    #[must_use]
    pub const fn minify(self) -> MinifyMode {
        match self {
            Self::Readable { .. } => MinifyMode::Off,
            Self::MinifiedLocals => MinifyMode::Locals,
            Self::MinifiedAll => MinifyMode::All,
        }
    }

    #[must_use]
    pub const fn from_parts(comments: bool, minify: MinifyMode) -> Self {
        match minify {
            MinifyMode::Off => Self::Readable { comments },
            MinifyMode::Locals => Self::MinifiedLocals,
            MinifyMode::All => Self::MinifiedAll,
        }
    }
}

/// Whole-program optimizer state: either disabled (keeping dev-only lowering flags and the
/// requested pass mask for reports) or enabled with active pass mask, allocation cost weight, and
/// ThinLTO mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OptimizerConfig {
    /// Whole-program optimizer disabled (`js-opt=off`).
    Off {
        /// Pass mask requested on the command line (retained for optimizer report metadata).
        requested_passes: OptimizerPassMask,
        /// Whether the fast unoptimized dev lowering path is enabled (`js-fast-dev=on|off`).
        fast_dev: bool,
        /// Whether unoptimized ESM builds emit unbundled per-partition ES modules
        /// (`js-dev-modules=on|off`).
        dev_modules: bool,
    },
    /// Whole-program optimizer enabled (`js-opt=on`).
    On {
        /// Developer-only mask used to attribute optimizer passes independently.
        passes: OptimizerPassMask,
        /// What the representation planner's cost model charges per allocation site, in
        /// minified-byte equivalents: a site inside `depth` nested loops costs
        /// `weight_alloc · 4^min(depth, 3)`.
        weight_alloc: u64,
        /// Partitioned ThinLTO linker mode (`auto`, `on`, or `off`).
        thin_lto: ThinLtoMode,
    },
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self::Off {
            requested_passes: OptimizerPassMask::default(),
            fast_dev: true,
            dev_modules: false,
        }
    }
}

impl OptimizerConfig {
    /// Whole-program optimizer enabled with all passes, default allocation weight, and automatic
    /// ThinLTO selection.
    #[must_use]
    pub const fn on() -> Self {
        Self::On {
            passes: OptimizerPassMask::ALL,
            weight_alloc: DEFAULT_WEIGHT_ALLOC,
            thin_lto: ThinLtoMode::Auto,
        }
    }

    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::On { .. })
    }

    #[must_use]
    pub const fn mode(self) -> OptimizerMode {
        match self {
            Self::Off { .. } => OptimizerMode::Off,
            Self::On { .. } => OptimizerMode::On,
        }
    }

    #[must_use]
    pub const fn pass_mask(self) -> OptimizerPassMask {
        match self {
            Self::Off {
                requested_passes, ..
            } => requested_passes,
            Self::On { passes, .. } => passes,
        }
    }

    #[must_use]
    pub const fn weight_alloc(self) -> u64 {
        match self {
            Self::Off { .. } => DEFAULT_WEIGHT_ALLOC,
            Self::On { weight_alloc, .. } => weight_alloc,
        }
    }

    #[must_use]
    pub const fn thin_lto(self) -> ThinLtoMode {
        match self {
            Self::On { thin_lto, .. } => thin_lto,
            Self::Off { .. } => ThinLtoMode::Off,
        }
    }

    #[must_use]
    pub const fn fast_dev(self) -> bool {
        match self {
            Self::Off { fast_dev, .. } => fast_dev,
            Self::On { .. } => false,
        }
    }

    #[must_use]
    pub const fn dev_modules(self) -> bool {
        match self {
            Self::Off { dev_modules, .. } => dev_modules,
            Self::On { .. } => false,
        }
    }

    /// Returns an enabled [`OptimizerConfig::On`], preserving `requested_passes` if currently `Off`.
    #[must_use]
    pub const fn enabled(self) -> Self {
        match self {
            Self::On { .. } => self,
            Self::Off {
                requested_passes, ..
            } => Self::On {
                passes: requested_passes,
                weight_alloc: DEFAULT_WEIGHT_ALLOC,
                thin_lto: ThinLtoMode::Auto,
            },
        }
    }

    /// Returns a disabled [`OptimizerConfig::Off`], preserving the active pass mask.
    #[must_use]
    pub const fn disabled(self) -> Self {
        match self {
            Self::Off { .. } => self,
            Self::On { passes, .. } => Self::Off {
                requested_passes: passes,
                fast_dev: true,
                dev_modules: false,
            },
        }
    }

    #[must_use]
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

/// Validated linker options.
///
/// Construct via [`Opts::default`], [`Opts::for_profile`], [`RawOpts::validate`], or
/// [`parse_args`]. Unvalidated [`RawOpts`] values cannot be passed where `Opts` is required:
///
/// ```compile_fail
/// use mires_object::opts::{Opts, RawOpts};
/// fn take_opts(_opts: Opts) {}
/// let raw = RawOpts::default();
/// take_opts(raw);
/// ```
///
/// All fields are private so validated invariants ([`EmitFormatting`], [`EsmConfig`],
/// [`OptimizerConfig`]) cannot be bypassed by direct mutation or struct-literal construction:
///
/// ```compile_fail
/// use mires_object::opts::{MinifyMode, Opts};
/// let mut opts = Opts::default();
/// opts.minify = MinifyMode::All;
/// ```
#[expect(
    clippy::struct_excessive_bools,
    reason = "serialized linker option struct with orthogonal source_map, dts, flat_abi, and boundary_checks flags"
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Opts {
    /// Extra dead-code-elimination roots, named by their emitted JS name.
    roots: Vec<String>,
    /// Output formatting and minification mode.
    formatting: EmitFormatting,
    /// Whether the finished program gets a `.map` and a `sourceMappingURL` comment.
    source_map: bool,
    /// The syntax ceiling the item printer must satisfy.
    #[serde(default)]
    ecma_target: EcmaTarget,
    /// Validated ES module code-splitting configuration.
    module: EsmConfig,
    /// How the runtime shim is supplied to the linked program.
    #[serde(default)]
    runtime: RuntimeDelivery,
    /// Whether the link step writes a `.d.ts` beside each output file.
    dts: bool,
    /// Whole-program optimizer configuration (`Off` with dev flags or `On` with passes, weight,
    /// and ThinLTO mode).
    optimizer: OptimizerConfig,
    /// Where the link step writes its deterministic optimization and size report.
    optimization_report: Option<String>,
    /// Persistent linker cache directory across incremental links.
    #[serde(default)]
    cache_dir: Option<PathBuf>,
    /// Whether the JIR lane plans the flat direct-call ABI.
    flat_abi: bool,
    /// Where the link step writes the autopsy of the items two objects defined differently.
    jir_dump_conflicts: Option<String>,
    /// Whether `#[js_export]` JS→Rust boundary wrappers emit runtime type-validation checks.
    #[serde(default = "default_true")]
    boundary_checks: bool,
    /// Dependency crate names (normalized `-` -> `_`) whose `.rlib` `#[js_export]` items should
    /// be preserved as program exports instead of demoted.
    #[serde(default)]
    reexport_crates: Vec<String>,
    /// The alias bundle this compilation named, if any. See [`Profile`].
    profile: Option<Profile>,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            formatting: EmitFormatting::default(),
            source_map: false,
            ecma_target: EcmaTarget::Latest,
            module: EsmConfig::default(),
            runtime: RuntimeDelivery::default(),
            dts: false,
            optimizer: OptimizerConfig::default(),
            optimization_report: None,
            cache_dir: None,
            flat_abi: true,
            jir_dump_conflicts: None,
            boundary_checks: true,
            reexport_crates: Vec::new(),
            profile: None,
        }
    }
}

impl Opts {
    /// Builds validated default options for `profile`.
    pub fn for_profile(profile: Profile) -> Self {
        let mut raw = RawOpts::default();
        raw.apply_profile(profile);
        raw.validate().expect("profile defaults are always valid")
    }

    // -- Read-only getters --

    #[must_use]
    pub fn roots(&self) -> &[String] {
        self.roots.as_slice()
    }

    #[must_use]
    pub const fn comments(&self) -> bool {
        self.formatting.comments()
    }

    #[must_use]
    pub const fn formatting(&self) -> EmitFormatting {
        self.formatting
    }

    #[must_use]
    pub const fn source_map(&self) -> bool {
        self.source_map
    }

    #[must_use]
    pub const fn minify(&self) -> MinifyMode {
        self.formatting.minify()
    }

    #[must_use]
    pub const fn ecma_target(&self) -> EcmaTarget {
        self.ecma_target
    }

    #[must_use]
    pub const fn module(&self) -> &EsmConfig {
        &self.module
    }

    #[must_use]
    pub const fn runtime(&self) -> &RuntimeDelivery {
        &self.runtime
    }

    #[must_use]
    pub const fn dts(&self) -> bool {
        self.dts
    }

    #[must_use]
    pub const fn optimizer(&self) -> OptimizerConfig {
        self.optimizer
    }

    #[must_use]
    pub const fn thin_lto(&self) -> ThinLtoMode {
        self.optimizer.thin_lto()
    }

    #[must_use]
    pub const fn fast_dev(&self) -> bool {
        self.optimizer.fast_dev()
    }

    #[must_use]
    pub const fn dev_modules(&self) -> bool {
        self.optimizer.dev_modules()
    }

    #[must_use]
    pub fn optimization_report(&self) -> Option<&str> {
        self.optimization_report.as_deref()
    }

    #[must_use]
    pub fn cache_dir(&self) -> Option<&Path> {
        self.cache_dir.as_deref()
    }

    #[must_use]
    pub const fn flat_abi(&self) -> bool {
        self.flat_abi
    }

    #[must_use]
    pub fn jir_dump_conflicts(&self) -> Option<&str> {
        self.jir_dump_conflicts.as_deref()
    }

    #[must_use]
    pub const fn boundary_checks(&self) -> bool {
        self.boundary_checks
    }

    #[must_use]
    pub fn reexport_crates(&self) -> &[String] {
        self.reexport_crates.as_slice()
    }

    #[must_use]
    pub const fn profile(&self) -> Option<Profile> {
        self.profile
    }

    /// Explicit split chunks.
    #[must_use]
    pub fn chunks(&self) -> &[(ChunkName, String)] {
        self.module.chunks()
    }

    /// The name of the chunk holding code shared across two or more entry chunks.
    #[must_use]
    pub const fn shared_chunk(&self) -> &ChunkName {
        self.module.shared_chunk()
    }

    /// Whether the linker auto-discovers `#[js_export(chunk = "...")]` splits.
    #[must_use]
    pub const fn discover_chunks(&self) -> DiscoverChunks {
        self.module.discover_chunks()
    }

    /// File extension for emitted chunks.
    #[must_use]
    pub const fn chunk_ext(&self) -> ChunkExt {
        self.module.chunk_ext()
    }

    /// Whether whole-program optimization is enabled.
    #[must_use]
    pub const fn is_optimized(&self) -> bool {
        self.optimizer.is_enabled()
    }

    /// Whether partitioned ThinLTO linking is active for this compilation.
    #[must_use]
    pub const fn use_thin_lto(&self) -> bool {
        match self.optimizer {
            OptimizerConfig::Off { .. } => false,
            OptimizerConfig::On { thin_lto, .. } => match thin_lto {
                ThinLtoMode::On => true,
                ThinLtoMode::Off => false,
                ThinLtoMode::Auto => matches!(
                    self.profile,
                    Some(Profile::ReleaseFast | Profile::ReleaseSpeed | Profile::ReleaseSize)
                ),
            },
        }
    }

    /// Whether the fast unoptimized dev lowering path is active for this compilation.
    #[must_use]
    pub const fn use_fast_dev(&self) -> bool {
        self.optimizer.fast_dev()
    }

    /// Whether unbundled per-partition ES module output is active for this compilation.
    #[must_use]
    pub const fn use_dev_modules(&self) -> bool {
        self.optimizer.dev_modules()
    }

    /// The optimizer mode (`Off` or `On`).
    #[must_use]
    pub const fn optimizer_mode(&self) -> OptimizerMode {
        self.optimizer.mode()
    }

    /// The representation cost model's per-allocation weight.
    #[must_use]
    pub const fn weight_alloc(&self) -> u64 {
        self.optimizer.weight_alloc()
    }

    /// The runtime delivery mode (`External`, `Inline`, or `None`).
    #[must_use]
    pub const fn runtime_mode(&self) -> RuntimeMode {
        self.runtime.mode()
    }

    /// The external shim module specifier when emitting with an external runtime.
    #[must_use]
    pub fn esm_shim_module(&self) -> Option<&str> {
        self.runtime.shim_module()
    }

    /// Whether module-level ESM `ItemKind::Static` `let` bindings should be rewritten to `var`.
    ///
    /// Active under optimized [`Profile::ReleaseSpeed`] builds to eliminate cross-function ESM
    /// Module Environment Record TDZ checks on mutable statics while preserving `let` in `dev`,
    /// `release-size`, and unprofiled builds.
    #[must_use]
    pub const fn esm_var_statics(&self) -> bool {
        self.is_optimized() && matches!(self.profile, Some(Profile::ReleaseSpeed))
    }

    /// Whether per-item compile/lane telemetry should be collected for `js-opt-report`.
    #[must_use]
    pub const fn needs_lane_telemetry(&self) -> bool {
        self.optimization_report.is_some()
    }

    /// Whether `pass` is enabled in this compilation.
    #[must_use]
    pub const fn applies(&self, pass: OptimizerPass) -> bool {
        self.optimizer.applies(pass)
    }

    pub fn requested_passes(&self) -> impl Iterator<Item = OptimizerPass> {
        self.optimizer.pass_mask().ordered()
    }

    /// Passes enabled in this compilation.
    ///
    /// This is not the set that actually changed a reachable item. The final linker derives that
    /// set from emitted optimization evidence for the report.
    pub fn enabled_passes(&self) -> impl Iterator<Item = OptimizerPass> {
        let enabled = self.is_optimized();
        self.optimizer
            .pass_mask()
            .ordered()
            .filter(move |_| enabled)
    }

    // -- Conversion to RawOpts for bulk edits + revalidation --

    /// Converts `self` back into an unvalidated [`RawOpts`] for bulk editing and re-validation via
    /// [`RawOpts::validate`].
    #[must_use]
    pub fn into_raw(self) -> RawOpts {
        let (optimizer, optimizer_passes, weight_alloc, thin_lto, fast_dev, dev_modules) =
            match self.optimizer {
                OptimizerConfig::Off {
                    requested_passes,
                    fast_dev,
                    dev_modules,
                } => (
                    OptimizerMode::Off,
                    requested_passes,
                    DEFAULT_WEIGHT_ALLOC,
                    ThinLtoMode::Auto,
                    fast_dev,
                    dev_modules,
                ),
                OptimizerConfig::On {
                    passes,
                    weight_alloc,
                    thin_lto,
                } => (
                    OptimizerMode::On,
                    passes,
                    weight_alloc,
                    thin_lto,
                    true,
                    false,
                ),
            };
        let (runtime, shim_module) = match self.runtime {
            RuntimeDelivery::External { shim_module } => (RuntimeMode::External, shim_module),
            RuntimeDelivery::Inline => (RuntimeMode::Inline, "./shim.js".to_owned()),
            RuntimeDelivery::None => (RuntimeMode::None, "./shim.js".to_owned()),
        };
        RawOpts {
            roots: self.roots,
            comments: self.formatting.comments(),
            source_map: self.source_map,
            minify: self.formatting.minify(),
            ecma_target: self.ecma_target,
            runtime,
            shim_module,
            chunks: self
                .module
                .chunks
                .into_iter()
                .map(|(name, entry)| (name.into_string(), entry))
                .collect(),
            shared_chunk: self.module.shared_chunk.into_string(),
            discover_chunks: self.module.discover_chunks,
            chunk_ext: self.module.chunk_ext,
            dts: self.dts,
            optimizer,
            thin_lto,
            fast_dev,
            dev_modules,
            optimizer_passes,
            optimization_report: self.optimization_report,
            cache_dir: self.cache_dir,
            flat_abi: self.flat_abi,
            weight_alloc,
            jir_dump_conflicts: self.jir_dump_conflicts,
            boundary_checks: self.boundary_checks,
            reexport_crates: self.reexport_crates,
            profile: self.profile,
        }
    }

    /// Clones `self` into an unvalidated [`RawOpts`].
    #[must_use]
    pub fn to_raw(&self) -> RawOpts {
        self.clone().into_raw()
    }

    // -- Checked invariant-preserving builders --

    #[must_use]
    pub fn with_roots(mut self, roots: Vec<String>) -> Self {
        self.roots = roots;
        self
    }

    #[must_use]
    pub const fn with_comments(mut self, comments: bool) -> Self {
        self.formatting = EmitFormatting::from_parts(comments, self.formatting.minify());
        self
    }

    #[must_use]
    pub const fn with_minify(mut self, minify: MinifyMode) -> Self {
        self.formatting = EmitFormatting::from_parts(self.formatting.comments(), minify);
        self
    }

    #[must_use]
    pub const fn with_formatting(mut self, formatting: EmitFormatting) -> Self {
        self.formatting = formatting;
        self
    }

    #[must_use]
    pub const fn with_source_map(mut self, source_map: bool) -> Self {
        self.source_map = source_map;
        self
    }

    #[must_use]
    pub const fn with_ecma_target(mut self, ecma_target: EcmaTarget) -> Self {
        self.ecma_target = ecma_target;
        self
    }

    #[must_use]
    pub fn with_runtime(mut self, runtime: RuntimeDelivery) -> Self {
        self.runtime = runtime;
        self
    }

    #[must_use]
    pub const fn with_dts(mut self, dts: bool) -> Self {
        self.dts = dts;
        self
    }

    #[must_use]
    pub const fn with_optimizer(mut self, optimizer: OptimizerConfig) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Switches `optimizer` to [`OptimizerConfig::on`].
    #[must_use]
    pub const fn with_optimized(mut self) -> Self {
        self.optimizer = OptimizerConfig::on();
        self
    }

    #[must_use]
    pub const fn with_thin_lto(mut self, thin_lto: ThinLtoMode) -> Self {
        if let OptimizerConfig::On { thin_lto: slot, .. } = &mut self.optimizer {
            *slot = thin_lto;
        }
        self
    }

    #[must_use]
    pub const fn with_fast_dev(mut self, fast_dev: bool) -> Self {
        if let OptimizerConfig::Off { fast_dev: slot, .. } = &mut self.optimizer {
            *slot = fast_dev;
        }
        self
    }

    #[must_use]
    pub const fn with_dev_modules(mut self, dev_modules: bool) -> Self {
        if let OptimizerConfig::Off {
            dev_modules: slot, ..
        } = &mut self.optimizer
        {
            *slot = dev_modules;
        }
        self
    }

    #[must_use]
    pub fn with_optimization_report(mut self, optimization_report: Option<String>) -> Self {
        self.optimization_report = optimization_report;
        self
    }

    #[must_use]
    pub fn with_cache_dir(mut self, cache_dir: Option<PathBuf>) -> Self {
        self.cache_dir = cache_dir;
        self
    }

    #[must_use]
    pub const fn with_flat_abi(mut self, flat_abi: bool) -> Self {
        self.flat_abi = flat_abi;
        self
    }

    #[must_use]
    pub fn with_jir_dump_conflicts(mut self, jir_dump_conflicts: Option<String>) -> Self {
        self.jir_dump_conflicts = jir_dump_conflicts;
        self
    }

    #[must_use]
    pub const fn with_boundary_checks(mut self, boundary_checks: bool) -> Self {
        self.boundary_checks = boundary_checks;
        self
    }

    #[must_use]
    pub fn with_reexport_crates(mut self, reexport_crates: Vec<String>) -> Self {
        self.reexport_crates = reexport_crates;
        self
    }

    #[must_use]
    pub const fn with_profile(mut self, profile: Option<Profile>) -> Self {
        self.profile = profile;
        self
    }

    #[must_use]
    pub fn with_module(mut self, module: EsmConfig) -> Self {
        self.module = module;
        self
    }

    #[must_use]
    pub const fn with_discover_chunks(mut self, discover_chunks: DiscoverChunks) -> Self {
        self.module.discover_chunks = discover_chunks;
        self
    }

    #[must_use]
    pub const fn with_chunk_ext(mut self, chunk_ext: ChunkExt) -> Self {
        self.module.chunk_ext = chunk_ext;
        self
    }

    pub fn try_with_chunks(
        mut self,
        chunks: Vec<(ChunkName, String)>,
    ) -> Result<Self, Vec<String>> {
        self.module = self.module.try_with_chunks(chunks)?;
        Ok(self)
    }

    pub fn try_with_shared_chunk(mut self, shared_chunk: ChunkName) -> Result<Self, Vec<String>> {
        self.module = self.module.try_with_shared_chunk(shared_chunk)?;
        Ok(self)
    }
}

/// Unvalidated options collected while parsing `-Cllvm-args` or `--link` CLI flags.
///
/// Cross-option invariants (such as rejecting invalid/duplicate chunks, chunk names colliding
/// with `shared_chunk`, and clearing comments when minification is enabled) are checked by
/// [`RawOpts::validate`], which consumes `RawOpts` and produces a validated [`Opts`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "unvalidated CLI flag staging struct with orthogonal boolean flags before Opts validation"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawOpts {
    pub roots: Vec<String>,
    pub comments: bool,
    pub source_map: bool,
    pub minify: MinifyMode,
    pub ecma_target: EcmaTarget,
    pub runtime: RuntimeMode,
    pub shim_module: String,
    pub chunks: Vec<(String, String)>,
    pub shared_chunk: String,
    pub discover_chunks: DiscoverChunks,
    pub chunk_ext: ChunkExt,
    pub dts: bool,
    pub optimizer: OptimizerMode,
    pub thin_lto: ThinLtoMode,
    pub fast_dev: bool,
    pub dev_modules: bool,
    pub optimizer_passes: OptimizerPassMask,
    pub optimization_report: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub flat_abi: bool,
    pub weight_alloc: u64,
    pub jir_dump_conflicts: Option<String>,
    pub boundary_checks: bool,
    pub reexport_crates: Vec<String>,
    pub profile: Option<Profile>,
}

impl Default for RawOpts {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            comments: true,
            source_map: false,
            minify: MinifyMode::Off,
            ecma_target: EcmaTarget::Latest,
            runtime: RuntimeMode::External,
            shim_module: "./shim.js".to_owned(),
            chunks: Vec::new(),
            dts: false,
            shared_chunk: "shared".to_owned(),
            discover_chunks: DiscoverChunks::Auto,
            chunk_ext: ChunkExt::Js,
            optimizer: OptimizerMode::Off,
            thin_lto: ThinLtoMode::Auto,
            fast_dev: true,
            dev_modules: false,
            optimizer_passes: OptimizerPassMask::default(),
            optimization_report: None,
            cache_dir: None,
            flat_abi: true,
            weight_alloc: DEFAULT_WEIGHT_ALLOC,
            jir_dump_conflicts: None,
            boundary_checks: true,
            reexport_crates: Vec::new(),
            profile: None,
        }
    }
}

impl RawOpts {
    /// Writes `profile`'s settings into `self`, before any explicit option is read.
    pub fn apply_profile(&mut self, profile: Profile) {
        self.profile = Some(profile);
        self.ecma_target = EcmaTarget::default_for_profile(profile);
        match profile {
            Profile::Dev => {
                self.optimizer = OptimizerMode::Off;
                self.optimizer_passes = OptimizerPassMask::ALL;
                self.minify = MinifyMode::Off;
                self.comments = true;
            }
            Profile::ReleaseFast => {
                self.optimizer = OptimizerMode::On;
                self.optimizer_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
                self.minify = MinifyMode::Locals;
                self.comments = false;
            }
            Profile::ReleaseSpeed => {
                self.optimizer = OptimizerMode::On;
                self.optimizer_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
                self.minify = MinifyMode::All;
            }
            Profile::ReleaseSize => {
                self.optimizer = OptimizerMode::On;
                self.optimizer_passes = OptimizerPassMask::ALL;
                self.minify = MinifyMode::All;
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
        self.build_validated()
    }

    /// Validates `self`, reporting any cross-option errors to `dcx` and returning a structurally
    /// valid [`Opts`] (dropping invalid, duplicate, or colliding chunk entries and resetting an
    /// invalid `shared_chunk` if errors were reported).
    pub fn validate_with_diagnostics(mut self, dcx: &dyn Diagnostics) -> Opts {
        let mut errors = Vec::new();
        self.collect_validation_errors(&mut errors);
        for err in &errors {
            dcx.err(err);
        }
        if !errors.is_empty() {
            if !is_chunk_name(&self.shared_chunk) {
                self.shared_chunk = "shared".to_owned();
            }
            let shared_chunk = &self.shared_chunk;
            let mut seen = BTreeSet::new();
            self.chunks.retain(|(name, entry)| {
                is_chunk_name(name)
                    && !entry.is_empty()
                    && name != shared_chunk
                    && seen.insert(name.clone())
            });
        }
        self.build_validated()
            .expect("sanitized RawOpts must satisfy EsmConfig invariants")
    }

    fn collect_validation_errors(&self, errors: &mut Vec<String>) {
        if !is_chunk_name(&self.shared_chunk) {
            errors.push(format!(
                "`{}` is not a valid `js-chunk-shared` (expected `a chunk name`)",
                self.shared_chunk
            ));
        }
        let mut seen = BTreeSet::new();
        for (name, entry) in &self.chunks {
            if !is_chunk_name(name) || entry.is_empty() {
                errors.push(format!(
                    "`{name}:{entry}` is not a valid `js-chunk` \
                     (expected `<chunk name>:<entry point>`)"
                ));
                continue;
            }
            if name == &self.shared_chunk {
                errors.push(format!(
                    "the chunk `{name}` has the same name as the shared chunk; rename it or \
                     pass `-Cllvm-args=js-chunk-shared=<other name>`"
                ));
            }
            if !seen.insert(name.as_str()) {
                errors.push(format!("`-Cllvm-args=js-chunk={name}:..` was given twice"));
            }
        }
    }

    fn build_validated(self) -> Result<Opts, Vec<String>> {
        let shared_chunk = ChunkName::parse(&self.shared_chunk).map_err(|err| vec![err])?;
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for (name, entry) in self.chunks {
            let chunk_name = ChunkName::parse(&name).map_err(|err| vec![err])?;
            chunks.push((chunk_name, entry));
        }
        let module =
            EsmConfig::try_new(chunks, shared_chunk, self.discover_chunks, self.chunk_ext)?;
        let formatting = EmitFormatting::from_parts(self.comments, self.minify);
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
                fast_dev: self.fast_dev,
                dev_modules: self.dev_modules,
            },
            OptimizerMode::On => OptimizerConfig::On {
                passes: self.optimizer_passes,
                weight_alloc: self.weight_alloc,
                thin_lto: self.thin_lto,
            },
        };
        Ok(Opts {
            roots: self.roots,
            formatting,
            source_map: self.source_map,
            ecma_target: self.ecma_target,
            module,
            runtime,
            dts: self.dts,
            optimizer,
            optimization_report: self.optimization_report,
            cache_dir: self.cache_dir,
            flat_abi: self.flat_abi,
            jir_dump_conflicts: self.jir_dump_conflicts,
            boundary_checks: self.boundary_checks,
            reexport_crates: self.reexport_crates,
            profile: self.profile,
        })
    }
}

/// Where an option diagnostic goes.
///
/// A rustc `Session` in a real compilation, wrapped by the backend; a plain stderr sink in
/// `mires-link`. The indirection is what makes the parser testable: a `Session` cannot be built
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
            Some(value) if mires_config::Sha256Hex::parse(value).is_ok() => {}
            other => bad_value(dcx, key, other, "a lowercase SHA-256 digest"),
        },
        "js-root" => match value {
            Some(name) if !name.is_empty() => opts.roots.push(name.to_owned()),
            other => bad_value(dcx, key, other, "a JavaScript identifier"),
        },
        "js-comments" => set_on_off(dcx, key, value, &mut opts.comments),
        "js-source-map" => match on_off_flag(value) {
            Some(on) => opts.source_map = on,
            None => bad_value(dcx, key, value, "on`, `off"),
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
        "js-ecma-target" => match value.and_then(EcmaTarget::parse) {
            Some(target) => opts.ecma_target = target,
            None => bad_value(dcx, key, value, "2018`, `2020`, `latest"),
        },
        "js-dts" => set_on_off(dcx, key, value, &mut opts.dts),
        "js-modules" => match value {
            Some("esm") => {}
            Some("script") => dcx.err(
                "`-Cllvm-args=js-modules=script` was retired; Mires emits ES modules universally",
            ),
            other => bad_value(dcx, key, other, "esm"),
        },
        "js-runtime" => match value.and_then(RuntimeMode::parse) {
            Some(mode) => opts.runtime = mode,
            None => bad_value(dcx, key, value, "external`, `inline`, `none"),
        },
        "js-shim-module" => match value {
            Some(spec) if !spec.is_empty() => opts.shim_module = spec.to_owned(),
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
                "all`, `none`, a comma list of `sroa`, `ast-dce`, \
                 `native-representations`, and `link-dedup`, or `+`/`-` deltas of them",
            ),
        },
        "js-opt-report" => set_file_path(dcx, key, value, &mut opts.optimization_report),
        "js-cache-dir" => match value {
            Some(path) if !path.is_empty() => opts.cache_dir = Some(PathBuf::from(path)),
            other => bad_value(dcx, key, other, "a directory path"),
        },
        "js-jir-flat-abi" => set_on_off(dcx, key, value, &mut opts.flat_abi),
        "js-opt-weight-alloc" => match value.and_then(|value| value.parse().ok()) {
            Some(weight) => opts.weight_alloc = weight,
            None => bad_value(dcx, key, value, "a non-negative integer"),
        },
        "js-jir-dump-conflicts" => set_file_path(dcx, key, value, &mut opts.jir_dump_conflicts),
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
            dcx.warn(&format!("`-Cllvm-args={arg}` is not understood by mires"));
        }
    }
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

/// Whether `name` can be both a chunk's file name and part of a module specifier.
///
/// The same rule mires-build checks the request against before it is ever passed here, so a name that
/// gets this far is one both sides agree on.
pub fn is_chunk_name(name: &str) -> bool {
    mires_config::is_valid_chunk_name(name)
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
        let args = vec![format!("js-producer={digest}")];
        let diagnostics = Collected::default();
        let opts = parse_args(&args, &diagnostics);
        assert!(diagnostics.errors.borrow().is_empty());
        assert!(diagnostics.warnings.borrow().is_empty());
        assert_eq!(format!("{opts:?}"), format!("{:?}", opts_of("")));
        assert_eq!(mires_config::normalized_emit_args(&args), "");
        for value in ["", "00", &"A".repeat(64), &"g".repeat(64)] {
            let (_, diagnostics) = parse_line(&format!("js-producer={value}"));
            assert_eq!(diagnostics.errors.borrow().len(), 1, "{value}");
        }
    }

    #[test]
    fn default_options_match_the_cleaned_contract() {
        let opts = opts_of("");

        assert_eq!(opts.ecma_target(), EcmaTarget::Latest);
        assert_eq!(opts.optimizer_mode(), OptimizerMode::Off);
        assert!(!opts.is_optimized());
        assert_eq!(ThinLtoMode::default(), ThinLtoMode::Auto);
        assert_eq!(opts.thin_lto(), ThinLtoMode::Off);
        assert!(!opts.use_thin_lto());
        assert!(opts.fast_dev());
        assert!(opts.use_fast_dev());
        assert!(!opts.dev_modules());
        assert!(!opts.use_dev_modules());
        assert!(!opts.needs_lane_telemetry());
        assert_eq!(opts.jir_dump_conflicts(), None);
        assert!(opts.boundary_checks());
        assert!(Opts::for_profile(Profile::Dev).boundary_checks());
        assert!(Opts::for_profile(Profile::ReleaseFast).boundary_checks());
        assert!(Opts::for_profile(Profile::ReleaseSize).boundary_checks());
        assert!(!opts_of("js-boundary-checks=off").boundary_checks());
        assert_eq!(opts.profile(), None);
        assert_eq!(opts.to_raw(), RawOpts::default());
        assert_eq!(opts.clone().into_raw().validate().unwrap(), opts);
    }

    #[test]
    fn every_lane_option_is_parsed_and_validated() {
        let opts = opts_of("js-opt-report=/out/opt.json js-jir-dump-conflicts=/out/conflicts.json");
        assert!(opts.needs_lane_telemetry());
        assert_eq!(opts.optimization_report(), Some("/out/opt.json"));
        assert_eq!(opts.jir_dump_conflicts(), Some("/out/conflicts.json"));
        assert!(!opts_of("").needs_lane_telemetry());

        for (line, expected) in [
            ("js-opt-report", "`-Cllvm-args=js-opt-report` needs a value"),
            (
                "js-jir-dump-conflicts",
                "`-Cllvm-args=js-jir-dump-conflicts` needs a value",
            ),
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

        let dev = opts_of("js-profile=dev");
        assert_eq!(dev.profile(), Some(Profile::Dev));
        assert_eq!(dev.optimizer_mode(), OptimizerMode::Off);
        assert_eq!(dev.optimizer().pass_mask(), OptimizerPassMask::ALL);
        assert!(!dev.is_optimized());
        assert!(!dev.esm_var_statics());
        assert_eq!(dev.ecma_target(), EcmaTarget::Latest);
        assert_eq!(dev.minify(), MinifyMode::Off);

        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-speed"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-balanced"), None);
        assert_eq!(Profile::parse("release-size"), Some(Profile::ReleaseSize));
        assert_eq!(Profile::parse("report"), None);

        let speed_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
        for (name, expected_profile, expected_target, expected_passes, expected_var) in [
            (
                "release",
                Profile::ReleaseSpeed,
                EcmaTarget::Es2020,
                speed_passes,
                true,
            ),
            (
                "release-speed",
                Profile::ReleaseSpeed,
                EcmaTarget::Es2020,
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
            assert_eq!(opts.profile(), Some(expected_profile), "{name}");
            assert_eq!(opts.ecma_target(), expected_target, "{name}");
            assert_eq!(opts.optimizer().pass_mask(), expected_passes, "{name}");
            assert_eq!(opts.esm_var_statics(), expected_var, "{name}");
            assert_eq!(opts.minify(), MinifyMode::All, "{name}");
            assert!(opts.minify().is_enabled(), "{name}");
            assert!(opts.minify().renames_items(), "{name}");
            assert_eq!(opts.optimizer_mode(), OptimizerMode::On, "{name}");
            assert!(opts.is_optimized(), "{name}");
            // Minification decides the header comments, and it does so after the profile.
            assert!(!opts.comments(), "{name}");
            assert_eq!(opts.formatting(), EmitFormatting::MinifiedAll, "{name}");
        }

        let (_, collected) = parse_line("js-profile=report");
        assert_eq!(collected.errors.borrow().len(), 1);
        let (_, collected) = parse_line("js-profile=bogus");
        assert_eq!(collected.errors.borrow().len(), 1);
        let (_, collected) = parse_line("js-profile");
        assert_eq!(collected.errors.borrow().len(), 1);
    }

    #[test]
    fn minification_preserves_source_maps() {
        let (opts, collected) = parse_line("js-minify=on js-source-map=on");

        assert_eq!(opts.minify(), MinifyMode::All);
        assert!(opts.source_map());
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
            assert_eq!(opts.minify(), MinifyMode::Locals, "{line}");
            assert!(opts.minify().is_enabled(), "{line}");
            assert!(!opts.minify().renames_items(), "{line}");
        }
        assert_eq!(
            opts_of("js-profile=release-speed js-minify=off").minify(),
            MinifyMode::Off
        );
        assert_eq!(
            opts_of("js-profile=release-size js-minify=off").minify(),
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
            assert_eq!(opts.profile(), Some(Profile::ReleaseSize), "{line}");
            assert_eq!(opts.minify(), MinifyMode::Off, "{line}");
            assert_eq!(opts.ecma_target(), EcmaTarget::Latest, "{line}");
            // Nothing the profile decided and the command line did not is disturbed.
            assert_eq!(opts.optimizer_mode(), OptimizerMode::On, "{line}");
            assert!(opts.is_optimized(), "{line}");
        }

        for line in [
            "js-profile=release-speed js-opt=off",
            "js-opt=off js-profile=release-speed",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.profile(), Some(Profile::ReleaseSpeed), "{line}");
            assert_eq!(opts.optimizer_mode(), OptimizerMode::Off, "{line}");
            assert!(!opts.is_optimized(), "{line}");
        }

        let opts = opts_of("js-opt=on js-profile=dev");
        assert_eq!(opts.optimizer_mode(), OptimizerMode::On);
        assert!(opts.is_optimized());
        assert_eq!(opts.profile(), Some(Profile::Dev));

        // Profiles are overlaid in order: a later `dev` or `release-size` resets every field it sets.
        let opts = opts_of("js-profile=release-speed js-profile=dev");
        assert_eq!(opts.profile(), Some(Profile::Dev));
        assert_eq!(opts.optimizer_mode(), OptimizerMode::Off);
        assert_eq!(opts.optimizer().pass_mask(), OptimizerPassMask::ALL);
        assert_eq!(opts.minify(), MinifyMode::Off);
        assert_eq!(opts.ecma_target(), EcmaTarget::Latest);

        let opts = opts_of("js-profile=release-speed js-profile=release-size");
        assert_eq!(opts.profile(), Some(Profile::ReleaseSize));
        assert_eq!(opts.ecma_target(), EcmaTarget::Es2018);
        assert_eq!(opts.optimizer().pass_mask(), OptimizerPassMask::ALL);
        assert!(opts.applies(OptimizerPass::LinkDedup));
    }

    #[test]
    fn release_speed_vs_release_size_ecma_target_and_link_dedup_overrides() {
        // Default / unprofiled `Opts` keeps `Latest` and `LinkDedup` enabled when `js-opt=on`.
        let unprofiled_opt = opts_of("js-opt=on");
        assert_eq!(unprofiled_opt.profile(), None);
        assert_eq!(unprofiled_opt.ecma_target(), EcmaTarget::Latest);
        assert!(unprofiled_opt.applies(OptimizerPass::LinkDedup));
        assert!(!unprofiled_opt.esm_var_statics());

        // `ReleaseSpeed` defaults to `Es2020` and disables `LinkDedup` while keeping all other
        // optimizer passes enabled.
        let speed = opts_of("js-profile=release-speed");
        assert_eq!(speed.ecma_target(), EcmaTarget::Es2020);
        assert!(!speed.applies(OptimizerPass::LinkDedup));
        for pass in [
            OptimizerPass::Sroa,
            OptimizerPass::AstDce,
            OptimizerPass::NativeRepresentations,
        ] {
            assert!(speed.applies(pass), "{pass:?}");
        }
        assert!(speed.esm_var_statics());

        // `ReleaseSize` keeps `Es2018` and `LinkDedup` enabled.
        let size = opts_of("js-profile=release-size");
        assert_eq!(size.ecma_target(), EcmaTarget::Es2018);
        for pass in OptimizerPass::ORDERED {
            assert!(size.applies(pass), "{pass:?}");
        }
        assert!(!size.esm_var_statics());

        // Explicit `js-ecma-target` overrides beat profile defaults on either side.
        for (line, expected_target, expect_dedup) in [
            (
                "js-profile=release-speed js-ecma-target=2018",
                EcmaTarget::Es2018,
                false,
            ),
            (
                "js-ecma-target=2018 js-profile=release-speed",
                EcmaTarget::Es2018,
                false,
            ),
            (
                "js-profile=release-speed js-ecma-target=latest",
                EcmaTarget::Latest,
                false,
            ),
            (
                "js-ecma-target=latest js-profile=release-speed",
                EcmaTarget::Latest,
                false,
            ),
            (
                "js-profile=release-size js-ecma-target=2020",
                EcmaTarget::Es2020,
                true,
            ),
            (
                "js-ecma-target=2020 js-profile=release-size",
                EcmaTarget::Es2020,
                true,
            ),
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.ecma_target(), expected_target, "{line}");
            assert_eq!(
                opts.applies(OptimizerPass::LinkDedup),
                expect_dedup,
                "{line}"
            );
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
                opts.optimizer().pass_mask(),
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
            opts_of("js-ecma-target=2018").ecma_target(),
            EcmaTarget::Es2018
        );
        assert_eq!(
            opts_of("js-ecma-target=es2018").ecma_target(),
            EcmaTarget::Es2018
        );
        assert_eq!(
            opts_of("js-ecma-target=2020").ecma_target(),
            EcmaTarget::Es2020
        );
        assert_eq!(
            opts_of("js-ecma-target=es2020").ecma_target(),
            EcmaTarget::Es2020
        );
        assert_eq!(
            opts_of("js-ecma-target=latest").ecma_target(),
            EcmaTarget::Latest
        );
        for line in ["js-ecma-target=2021", "js-ecma-target=", "js-ecma-target"] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
            assert!(
                collected.errors.borrow()[0].contains("`2018`, `2020`, `latest`"),
                "{line}: {:?}",
                collected.errors.borrow()
            );
        }
        assert_eq!(
            mires_config::normalized_emit_args(&["js-ecma-target=2020".to_owned()]),
            ""
        );
    }

    #[test]
    fn the_jir_lane_runs_the_optimizer_itself() {
        for line in [
            "js-opt=on",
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
        assert!(opts_of("").flat_abi());
        assert!(!opts_of("js-jir-flat-abi=off").flat_abi());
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
        assert_eq!(
            mires_config::normalized_emit_args(&["js-opt-weight-alloc=40".to_owned()]),
            ""
        );
    }

    #[test]
    fn jir_lane_and_chunks_work_together() {
        let (_, collected) = parse_line("js-modules=esm js-chunk=main:rust_entry");
        assert!(collected.errors.borrow().is_empty());
        let (_, collected) = parse_line("js-opt-report=/out/opt.json");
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
    fn optimizer_pass_masks_are_canonical_and_deduplicated() {
        let mask =
            OptimizerPassMask::parse("link-dedup,native-representations,ast-dce,sroa,ast-dce")
                .unwrap();
        let names: Vec<_> = mask.ordered().map(OptimizerPass::as_str).collect();

        assert_eq!(
            names,
            ["sroa", "ast-dce", "native-representations", "link-dedup"]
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
        let opts = Opts::default().with_optimizer(OptimizerConfig::Off {
            requested_passes: mask,
            fast_dev: true,
            dev_modules: false,
        });
        assert!(!opts.is_optimized());
        assert!(!opts.applies(OptimizerPass::AstDce));
        assert_eq!(opts.enabled_passes().count(), 0);
        assert_eq!(
            opts.requested_passes().collect::<Vec<_>>(),
            vec![OptimizerPass::AstDce]
        );

        let opts = opts.with_optimizer(OptimizerConfig::On {
            passes: mask,
            weight_alloc: DEFAULT_WEIGHT_ALLOC,
            thin_lto: ThinLtoMode::Auto,
        });
        assert!(opts.is_optimized());
        assert!(opts.applies(OptimizerPass::AstDce));
        assert!(!opts.applies(OptimizerPass::Sroa));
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
            opts_of("js-runtime=inline").runtime(),
            &RuntimeDelivery::Inline
        );
        assert_eq!(opts_of("js-runtime=none").runtime(), &RuntimeDelivery::None);
        assert_eq!(
            opts_of("js-runtime=external").esm_shim_module(),
            Some("./shim.js")
        );
        assert_eq!(
            opts_of("js-modules=esm js-runtime=external js-shim-module=./rt.mjs").esm_shim_module(),
            Some("./rt.mjs")
        );
        assert_eq!(opts_of("js-runtime=inline").esm_shim_module(), None);
        assert_eq!(opts_of("js-runtime=none").esm_shim_module(), None);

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

        assert_eq!(
            mires_config::normalized_emit_args(&["js-runtime=inline".to_owned()]),
            ""
        );
    }

    #[test]
    fn discover_chunks_is_parsed_validated_and_link_only() {
        assert_eq!(opts_of("").discover_chunks(), DiscoverChunks::Auto);
        assert_eq!(
            opts_of("js-modules=esm").discover_chunks(),
            DiscoverChunks::Auto
        );
        assert_eq!(
            opts_of("js-discover-chunks=auto").discover_chunks(),
            DiscoverChunks::Auto
        );
        assert_eq!(
            opts_of("js-discover-chunks=off").discover_chunks(),
            DiscoverChunks::Off
        );
        assert_eq!(
            opts_of("js-discover-chunks=on").discover_chunks(),
            DiscoverChunks::On
        );

        assert_eq!(DiscoverChunks::Auto.as_str(), "auto");
        assert_eq!(DiscoverChunks::On.as_str(), "on");
        assert_eq!(DiscoverChunks::Off.as_str(), "off");
        assert_eq!(DiscoverChunks::parse("auto"), Some(DiscoverChunks::Auto));
        assert_eq!(DiscoverChunks::parse("on"), Some(DiscoverChunks::On));
        assert_eq!(DiscoverChunks::parse("off"), Some(DiscoverChunks::Off));
        assert_eq!(DiscoverChunks::parse("always"), None);

        // `js-modules=script` is retired and rejected.
        let (_, collected) = parse_line("js-modules=script");
        let errors = collected.errors.borrow();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("retired"), "{errors:?}");

        for line in [
            "js-discover-chunks=always",
            "js-discover-chunks=",
            "js-discover-chunks",
        ] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
        }

        assert_eq!(
            mires_config::normalized_emit_args(&["js-discover-chunks=on".to_owned()]),
            ""
        );
    }

    #[test]
    fn raw_opts_validate_rejects_chunk_collisions() {
        let mut bad_collision = RawOpts::default();
        bad_collision
            .chunks
            .push(("shared".to_owned(), "entry".to_owned()));
        let errs = bad_collision.validate().unwrap_err();
        assert_eq!(errs.len(), 1);
        assert!(
            errs[0].contains("same name as the shared chunk"),
            "{errs:?}"
        );

        let mut valid_esm = RawOpts::default();
        valid_esm
            .chunks
            .push(("app".to_owned(), "entry".to_owned()));
        let opts = valid_esm.validate().expect("valid ESM chunk opts");
        assert_eq!(
            opts.chunks(),
            &[(ChunkName::parse("app").unwrap(), "entry".to_owned())]
        );
    }

    #[test]
    fn validate_with_diagnostics_strips_invalid_duplicate_and_colliding_chunks() {
        let (opts, collected) =
            parse_line("js-chunk=shared:bad js-chunk=app:first js-chunk=app:dup js-chunk=other:ok");
        let errors = collected.errors.borrow();
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(
            errors[0].contains("same name as the shared chunk"),
            "{errors:?}"
        );
        assert!(errors[1].contains("was given twice"), "{errors:?}");
        assert_eq!(
            opts.chunks(),
            &[
                (ChunkName::parse("app").unwrap(), "first".to_owned()),
                (ChunkName::parse("other").unwrap(), "ok".to_owned()),
            ]
        );

        let (opts, collected) =
            parse_line("js-chunk-shared=common js-chunk=common:bad js-chunk=main:entry");
        let errors = collected.errors.borrow();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(
            errors[0].contains("same name as the shared chunk"),
            "{errors:?}"
        );
        assert_eq!(opts.shared_chunk(), "common");
        assert_eq!(
            opts.chunks(),
            &[(ChunkName::parse("main").unwrap(), "entry".to_owned())]
        );

        // Manual `RawOpts` with malformed chunk names, empty entries, and invalid `shared_chunk`:
        // `validate()` rejects all violations and `validate_with_diagnostics()` sanitizes them.
        let raw = RawOpts {
            shared_chunk: "bad/shared".to_owned(),
            chunks: vec![
                ("bad/name".to_owned(), "e".to_owned()),
                ("empty".to_owned(), String::new()),
                ("shared".to_owned(), "clash".to_owned()),
                ("ok".to_owned(), "first".to_owned()),
                ("ok".to_owned(), "second".to_owned()),
            ],
            ..RawOpts::default()
        };

        let errs = raw.clone().validate().unwrap_err();
        assert_eq!(errs.len(), 4, "{errs:?}");

        let dcx = Collected::default();
        let sanitized = raw.validate_with_diagnostics(&dcx);
        assert_eq!(dcx.errors.borrow().as_slice(), errs.as_slice());
        assert_eq!(sanitized.shared_chunk(), "shared");
        assert_eq!(
            sanitized.chunks(),
            &[(ChunkName::parse("ok").unwrap(), "first".to_owned())]
        );
    }

    #[test]
    fn cache_dir_is_parsed_validated_and_link_only() {
        assert_eq!(opts_of("").cache_dir(), None);
        assert_eq!(
            opts_of("js-cache-dir=/tmp/cache").cache_dir(),
            Some(Path::new("/tmp/cache"))
        );
        for line in ["js-cache-dir=", "js-cache-dir"] {
            let (_, collected) = parse_line(line);
            assert_eq!(collected.errors.borrow().len(), 1, "{line}");
        }
        assert_eq!(
            mires_config::normalized_emit_args(&["js-cache-dir=/tmp/cache".to_owned()]),
            ""
        );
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
        assert_eq!(Profile::parse("fast-release"), None);

        let expected_passes = OptimizerPassMask::ALL.without(OptimizerPass::LinkDedup);
        let opts = opts_of("js-profile=release-fast");
        assert_eq!(opts.profile(), Some(Profile::ReleaseFast));
        assert_eq!(opts.optimizer_mode(), OptimizerMode::On);
        assert!(opts.is_optimized());
        assert_eq!(opts.optimizer().pass_mask(), expected_passes);
        assert!(!opts.applies(OptimizerPass::LinkDedup));
        assert_eq!(opts.minify(), MinifyMode::Locals);
        assert!(opts.minify().is_enabled());
        assert!(!opts.minify().renames_items());
        assert_eq!(opts.ecma_target(), EcmaTarget::Es2020);
        assert!(!opts.comments());
        assert!(!opts.esm_var_statics());
        assert_eq!(opts.thin_lto(), ThinLtoMode::Auto);
        assert!(opts.use_thin_lto());

        // `release-fast` explicitly disables comments even if minification is overridden off,
        // while an explicit `js-comments=on` still wins.
        assert!(!opts_of("js-profile=release-fast js-minify=off").comments());
        assert!(opts_of("js-profile=release-fast js-minify=off js-comments=on").comments());
        assert!(opts_of("js-profile=release-fast js-profile=dev").comments());

        // `use_thin_lto()` requires optimization to be active and respects `auto`/`on`/`off`.
        assert!(!opts_of("js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=dev js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=release-fast js-opt=off").use_thin_lto());
        assert!(!opts_of("js-profile=release-fast js-opt=off js-thin-lto=on").use_thin_lto());

        assert!(opts_of("js-opt=on js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-opt=on js-thin-lto=auto").use_thin_lto());
        assert!(!opts_of("js-opt=on js-thin-lto=off").use_thin_lto());

        assert!(opts_of("js-profile=release-speed").use_thin_lto());
        assert!(opts_of("js-profile=release-speed js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=release-speed js-thin-lto=off").use_thin_lto());
        assert!(opts_of("js-profile=release-size").use_thin_lto());
        assert!(opts_of("js-profile=release-size js-thin-lto=on").use_thin_lto());
        assert!(!opts_of("js-profile=release-size js-thin-lto=off").use_thin_lto());

        for line in [
            "js-profile=release-fast js-thin-lto=off",
            "js-thin-lto=off js-profile=release-fast",
        ] {
            let opts = opts_of(line);
            assert_eq!(opts.thin_lto(), ThinLtoMode::Off, "{line}");
            assert!(!opts.use_thin_lto(), "{line}");
        }

        for bad in ["js-thin-lto=maybe", "js-thin-lto=", "js-thin-lto"] {
            let (_, collected) = parse_line(bad);
            assert_eq!(collected.errors.borrow().len(), 1, "{bad}");
        }

        // Both `js-profile=release-fast` and `js-thin-lto=...` are strictly
        // link-only and must never join normalized emit args or sysroot keys.
        for mode in ["auto", "on", "off"] {
            let args = [
                "js-profile=release-fast".to_owned(),
                format!("js-thin-lto={mode}"),
            ];
            assert_eq!(mires_config::normalized_emit_args(&args), "", "{mode}");
        }
    }

    #[test]
    fn fast_dev_and_dev_modules_flags_are_parsed_validated_and_link_only() {
        // Defaults: fast_dev=on, dev_modules=off.
        let default_opts = opts_of("");
        assert!(default_opts.fast_dev());
        assert!(default_opts.use_fast_dev());
        assert!(!default_opts.dev_modules());
        assert!(!default_opts.use_dev_modules());

        // `use_fast_dev()` requires optimization to be off.
        assert!(opts_of("js-profile=dev").use_fast_dev());
        assert!(opts_of("js-profile=dev js-fast-dev=on").use_fast_dev());
        assert!(!opts_of("js-profile=dev js-fast-dev=off").use_fast_dev());
        assert!(!opts_of("js-fast-dev=off").fast_dev());
        assert!(!opts_of("js-fast-dev=off").use_fast_dev());
        assert!(!opts_of("js-opt=on").use_fast_dev());
        assert!(!opts_of("js-opt=on js-fast-dev=on").use_fast_dev());
        assert!(!opts_of("js-profile=release-fast").use_fast_dev());
        assert!(!opts_of("js-profile=release-speed").use_fast_dev());
        assert!(!opts_of("js-profile=release-size").use_fast_dev());

        // `use_dev_modules()` requires unoptimized builds plus `js-dev-modules=on`.
        assert!(opts_of("js-dev-modules=on").use_dev_modules());
        assert!(opts_of("js-dev-modules=on").dev_modules());
        assert!(!opts_of("js-dev-modules=off").use_dev_modules());
        assert!(opts_of("js-modules=esm js-dev-modules=on").use_dev_modules());
        assert!(opts_of("js-profile=dev js-dev-modules=on").use_dev_modules());
        assert!(!opts_of("js-opt=on js-dev-modules=on").use_dev_modules());
        assert!(!opts_of("js-profile=release-fast js-dev-modules=on").use_dev_modules());
        assert!(!opts_of("js-profile=release-speed js-dev-modules=on").use_dev_modules());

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
            assert_eq!(mires_config::normalized_emit_args(&args), "");
        }
    }

    #[test]
    fn chunk_name_esm_config_and_opts_enforce_invariants_on_builders_and_deserialization() {
        assert_eq!(ChunkName::default(), "shared");
        assert_eq!(ChunkName::parse("app_1-2$3").unwrap().as_str(), "app_1-2$3");
        assert!(ChunkName::parse("").is_err());
        assert!(ChunkName::parse("bad/name").is_err());

        // Checked Deserialize rejects invalid ChunkName bytes.
        let bad_chunk_bytes = postcard::to_allocvec(&"bad/name".to_owned()).unwrap();
        assert!(postcard::from_bytes::<ChunkName>(&bad_chunk_bytes).is_err());

        // Checked Deserialize rejects EsmConfig with duplicate or colliding chunk names.
        #[derive(Serialize)]
        struct ForgedEsm {
            chunks: Vec<(String, String)>,
            shared_chunk: String,
            discover_chunks: DiscoverChunks,
            chunk_ext: ChunkExt,
        }
        for forged in [
            ForgedEsm {
                chunks: vec![("shared".to_owned(), "entry".to_owned())],
                shared_chunk: "shared".to_owned(),
                discover_chunks: DiscoverChunks::Auto,
                chunk_ext: ChunkExt::Js,
            },
            ForgedEsm {
                chunks: vec![
                    ("app".to_owned(), "e1".to_owned()),
                    ("app".to_owned(), "e2".to_owned()),
                ],
                shared_chunk: "shared".to_owned(),
                discover_chunks: DiscoverChunks::Auto,
                chunk_ext: ChunkExt::Js,
            },
            ForgedEsm {
                chunks: vec![("app".to_owned(), String::new())],
                shared_chunk: "shared".to_owned(),
                discover_chunks: DiscoverChunks::Auto,
                chunk_ext: ChunkExt::Js,
            },
        ] {
            let bytes = postcard::to_allocvec(&forged).unwrap();
            assert!(postcard::from_bytes::<EsmConfig>(&bytes).is_err());
        }

        // Valid Opts roundtrips through postcard and RawOpts cleanly.
        let built = Opts::default()
            .with_optimized()
            .with_thin_lto(ThinLtoMode::On)
            .with_minify(MinifyMode::All)
            .with_comments(true) // Minification wins: invariant preserved
            .with_discover_chunks(DiscoverChunks::On)
            .with_chunk_ext(ChunkExt::Mjs)
            .try_with_chunks(vec![(ChunkName::parse("app").unwrap(), "main".to_owned())])
            .unwrap();
        assert!(!built.comments());
        assert_eq!(built.formatting(), EmitFormatting::MinifiedAll);
        assert!(built.use_thin_lto());
        assert!(!built.use_fast_dev());
        assert_eq!(built.chunk_ext(), ChunkExt::Mjs);

        let bytes = postcard::to_allocvec(&built).unwrap();
        let decoded: Opts = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, built);
        assert_eq!(built.to_raw().validate().unwrap(), built);
    }
}
