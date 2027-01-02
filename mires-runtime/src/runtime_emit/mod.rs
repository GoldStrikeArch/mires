//! Trim the runtime to the dependencies of the requested helpers. Keep the
//! dependency walk shared across [`RuntimeFormat`] variants so changing packaging
//! cannot leave a referenced helper undefined.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::Path;

use crate::rt_helper::ShimHelper;
use crate::runtime_shim;

mod bundle;
mod elide;
mod mangle;
#[cfg(test)]
mod tests;

/// Output shape for [`emit_minimal_shim`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeFormat {
    /// Plain script setting members on `globalThis.__rt`.
    Script,
    /// Lexical ES module exporting `$rt_<name> as <name>` with dead-feature elisions.
    EsmModule,
    /// Private ES module exporting only helpers imported by the split program.
    SharedModule,
    /// Lexical inline prelude ending with `const __rt = { ... };` for directly referenced members.
    InlinePrelude,
}

/// Lexical output variant for [`ShimMode::Lexical`], partitioning the non-script layouts so
/// rendering and minification dispatch exhaustively with zero unreachable branches.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalFormat {
    /// Standalone ES module exporting `$rt_<name> as <name>`.
    EsmModule,
    /// Shared ES module keeping transitive dependencies private.
    SharedModule,
    /// Inline prelude terminating in `const __rt = { <direct>: $rt_<direct>, ... };`.
    InlineNamespace,
    /// Inline prelude exposing direct mangled lexical bindings with no `const __rt` object.
    InlineDirect,
}

/// Complete rendering mode for a generated runtime shim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShimMode {
    /// Plain script installing members on `globalThis.__rt`.
    Script,
    /// Lexical mode with dead-feature elisions and zero global mutation.
    Lexical(LexicalFormat),
}

impl From<RuntimeFormat> for ShimMode {
    fn from(format: RuntimeFormat) -> Self {
        match format {
            RuntimeFormat::Script => Self::Script,
            RuntimeFormat::EsmModule => Self::Lexical(LexicalFormat::EsmModule),
            RuntimeFormat::SharedModule => Self::Lexical(LexicalFormat::SharedModule),
            RuntimeFormat::InlinePrelude => Self::Lexical(LexicalFormat::InlineNamespace),
        }
    }
}

/// Structured error produced by runtime shim trimming and manifest-driven runtime emission.
#[derive(Debug)]
pub enum RuntimeEmitError {
    /// One or more directly or transitively reached runtime members are absent from `runtime/shim.js`.
    MissingMembers(Vec<String>),
    /// Reading, verifying, or traversing the artifact manifest failed.
    Manifest(String),
    /// Filesystem I/O failure with human-readable context.
    Io {
        /// Optional operation prefix (empty for bare canonicalize errors).
        context: String,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// The requested runtime output path is invalid or outside the artifact package directory.
    InvalidOutputPath(&'static str),
    /// The runtime output path collides with a non-runtime compiler artifact.
    OutputCollision,
    /// A program artifact's scanned `__rt.*` references disagree with its manifest declaration.
    MembersDisagree {
        /// Program artifact name.
        artifact: String,
    },
    /// The manifest's recorded `runtime/shim.js` SHA-256 differs from the bundled shim.
    SourceHashMismatch,
    /// `--module` disagrees with a program artifact's manifest runtime module specifier.
    ModuleModeMismatch {
        /// Program artifact name.
        artifact: String,
    },
    /// Module mode was requested for a program artifact that declares external host `__rt.*`
    /// members not present in the canonical shim.
    ExternalInModuleMode {
        /// Program artifact name.
        artifact: String,
        /// Sorted external member names.
        members: Vec<String>,
    },
    /// A canonical `runtime/shim.js` helper was declared under `runtime.external`.
    CanonicalDeclaredExternal {
        /// Program artifact name.
        artifact: String,
    },
    /// The output path does not resolve to the relative runtime module specifier declared in the
    /// program artifact.
    OutputDoesNotSupplyModule {
        /// Program artifact name.
        artifact: String,
        /// Declared module specifier (e.g. `"./shim.js"`).
        specifier: String,
    },
    /// Recomputed transitive closure differs from the manifest's `runtime.closure`.
    ClosureMismatch {
        /// Program artifact name.
        artifact: String,
    },
    /// Re-reading and verifying the updated manifest on disk failed.
    VerificationFailed(String),
}

impl RuntimeEmitError {
    fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl fmt::Display for RuntimeEmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingMembers(missing) => write!(
                f,
                "the program reaches missing runtime members: {}",
                missing.join(", ")
            ),
            Self::Manifest(msg) => f.write_str(msg),
            Self::Io { context, source } => {
                if context.is_empty() {
                    write!(f, "{source}")
                } else {
                    write!(f, "{context}: {source}")
                }
            }
            Self::InvalidOutputPath(msg) => f.write_str(msg),
            Self::OutputCollision => {
                f.write_str("runtime output collides with a compiler artifact")
            }
            Self::MembersDisagree { artifact } => {
                write!(
                    f,
                    "{artifact}: runtime members disagree with linker manifest"
                )
            }
            Self::SourceHashMismatch => {
                f.write_str("canonical runtime source differs from compiler manifest")
            }
            Self::ModuleModeMismatch { artifact } => {
                write!(f, "{artifact}: runtime module mode disagrees with manifest")
            }
            Self::ExternalInModuleMode { artifact, members } => write!(
                f,
                "{artifact}: canonical runtime cannot supply external host members ({}); \
                 use an application provider with shim(false)",
                members.join(", ")
            ),
            Self::CanonicalDeclaredExternal { artifact } => {
                write!(
                    f,
                    "{artifact}: canonical runtime helper declared as external"
                )
            }
            Self::OutputDoesNotSupplyModule {
                artifact,
                specifier,
            } => write!(
                f,
                "{artifact}: output does not supply declared runtime {specifier}"
            ),
            Self::ClosureMismatch { artifact } => {
                write!(f, "{artifact}: runtime closure differs from manifest")
            }
            Self::VerificationFailed(msg) => {
                write!(
                    f,
                    "artifact verification after runtime emission failed: {msg}"
                )
            }
        }
    }
}

impl std::error::Error for RuntimeEmitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Minified inline runtime prelude with direct lexical helper bindings (no `const __rt = { ... }`
/// namespace object).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DirectInlinePrelude {
    /// Minified, mangled JavaScript prelude defining every reachable runtime helper directly at
    /// module/script top level.
    pub source: String,
    /// Map from each requested direct runtime helper name (e.g. `"bstr_bytes_const"`) to its final
    /// lexical identifier in [`Self::source`] (e.g. `"$_a"`).
    pub member_idents: BTreeMap<String, String>,
}

/// Symbol property definition mode for `_boxes` and `_offset0_of` runtime tables.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BoxSymMode {
    /// Define non-enumerable symbol properties via `Object.defineProperty` so boxed aggregates
    /// stay invisible to `Object.assign`, `{ ...obj }`, and `assert.deepStrictEqual`.
    #[default]
    NonEnumerable,
    /// Assign symbol properties directly (`k[_sym] = v`) inside strict mode with `WeakMap`
    /// fallback for frozen/sealed/non-extensible objects (~28x faster when no identity-exported
    /// aggregate can be boxed).
    FastDirect,
}

macro_rules! define_runtime_knobs {
    (
        $( $(#[$meta:meta])* $var:ident => ($name:literal, $default:literal) ),* $(,)?
    ) => {
        /// Compile-time boolean configuration knobs defined in `runtime/shim.js`
        /// (`globalThis.__rt.*`) and folded by dead-feature elision.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum RuntimeKnob {
            $( $(#[$meta])* $var, )*
        }

        impl RuntimeKnob {
            /// Every canonical [`RuntimeKnob`] variant in declaration order.
            pub const ALL: &'static [Self] = &[$( Self::$var, )*];

            /// The JavaScript member name under `globalThis.__rt.<name>`.
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    $( Self::$var => $name, )*
                }
            }

            /// Decodes a `runtime/shim.js` knob member name into its canonical [`RuntimeKnob`]
            /// variant.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Some(match name {
                    $( $name => Self::$var, )*
                    _ => return None,
                })
            }

            /// Default boolean value declared for this knob in `runtime/shim.js`.
            #[must_use]
            pub const fn default_value(self) -> bool {
                match self {
                    $( Self::$var => $default, )*
                }
            }
        }

        impl fmt::Display for RuntimeKnob {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.js_name())
            }
        }
    };
}

define_runtime_knobs! {
    /// `_fast_sym`: direct symbol property assignment for `_boxes` and `_offset0_of`.
    FastSym => ("_fast_sym", false),
    /// `_box_child_proxy_guard`: WeakSet guard in `_boxes.peek_child` / `_box_set_obj` preventing
    /// `Proxy` `get` traps on untracked child objects during `__rt.overwrite`.
    BoxChildProxyGuard => ("_box_child_proxy_guard", true),
    /// `_has_w`: `$w` array-window slot dispatch.
    HasW => ("_has_w", true),
    /// `_wb_has_agg`: multi-byte/aggregate `write_bytes` pattern & clone/overwrite dispatch.
    WbHasAgg => ("_wb_has_agg", true),
    /// `_wa_has_indirect`: indirect non-plain `write_array` `_put` / `overwrite` dispatch.
    WaHasIndirect => ("_wa_has_indirect", true),
    /// `_bv_has_sk`: wide-byte-view scalar/POD-byte view support.
    BvHasSk => ("_bv_has_sk", true),
    /// `_bv_has_scale`: wide-byte-view `scale` hook.
    BvHasScale => ("_bv_has_scale", true),
    /// `_bv_has_fb`: wide-byte-view `_extract_field_back` hook.
    BvHasFb => ("_bv_has_fb", true),
    /// `_bv_has_slice`: wide-byte-view `slice_from_parts` hook.
    BvHasSlice => ("_bv_has_slice", true),
    /// `_bv_has_bsr`: wide-byte-view `byte_slice_ref` hook.
    BvHasBsr => ("_bv_has_bsr", true),
    /// `_bv_has_copy`: wide-byte-view `_copy_slow` hook.
    BvHasCopy => ("_bv_has_copy", true),
    /// `_bv_has_wb`: wide-byte-view `write_bytes` hook.
    BvHasWb => ("_bv_has_wb", true),
    /// `_bv_has_bytes`: wide-byte-view `_bytes` hook.
    BvHasBytes => ("_bv_has_bytes", true),
    /// `_bv_has_raw_buf`: wide-byte-view raw-buffer array/slice hooks.
    BvHasRawBuf => ("_bv_has_raw_buf", true),
    /// `_bv_has_us`: wide-byte-view `unscale_scalar` hook.
    BvHasUs => ("_bv_has_us", true),
    /// `_bv_has_thin`: wide-byte-view `thin` hook.
    BvHasThin => ("_bv_has_thin", true),
    /// `_bv_has_sign`: wide-byte-view signed-byte (`byte_sign`) hook.
    BvHasSign => ("_bv_has_sign", true),
}

/// Canonical private runtime helper that installs Chrome DevTools / Node Inspector custom
/// formatters on `globalThis.devtoolsFormatters`.
pub const DEVTOOLS_FORMATTERS_MEMBER: &str = ShimHelper::InstallDevtoolsFormatters.js_name();

/// Code-generation and specialization options for emitted runtime shims.
#[expect(
    clippy::struct_excessive_bools,
    reason = "public runtime bundle options with orthogonal minification, elision, and devtools flags"
)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RuntimeBundleOptions {
    /// Strip comments, mangle internal bindings, prune dead branches, and minify whitespace.
    pub minify: bool,
    /// Symbol property definition mode for `_boxes` and `_offset0_of`.
    pub box_sym_mode: BoxSymMode,
    /// Elide `$w` array-window dispatch (`_copy_window`, `$w` branches in `copy`/`write_bytes`/
    /// `unwindow`) when whole-program analysis proves no `{ ..., $w: ... }` window slot can be
    /// constructed. Defaults to `false` (conservative).
    pub elide_window_slots: bool,
    /// Elide `byte_sign` / `_sign_views` / `_sign_view_of` / `_bv.sign_slice` inside `_bv_enable`
    /// when whole-program analysis proves no signed-byte view (`byte_sign`, `pod_byte_*`,
    /// `slice_from_parts(..., -1)`, `byte_slice_ref(..., true)`, `thin(..., true)`, or
    /// `scale_scalar(..., true)`) can be requested. Defaults to `false` (conservative).
    pub elide_signed_byte_views: bool,
    /// Elide the `_box_tracked` `WeakSet` guard in `_box_set_obj` and `_boxes.peek_child` when
    /// whole-program analysis proves no external host JS object or user `Proxy` can enter Rust
    /// storage. Defaults to `false` (conservative).
    pub elide_box_child_proxy_guard: bool,
    /// Elide aggregate/multi-byte `write_bytes` pattern synthesis, cloning, and `overwrite`
    /// dispatch when whole-program analysis proves every `write_bytes` call is 1-byte
    /// (`zero === undefined`). Defaults to `false` (conservative).
    pub elide_write_bytes_agg: bool,
    /// Elide indirect non-plain `_put` / `overwrite` dispatch inside `write_array` when
    /// whole-program analysis proves no caller passes a truthy `indirect` without `plain = true`
    /// (and `_copy_window` is not reachable). Defaults to `false` (conservative).
    pub elide_write_array_indirect: bool,
    /// Include [`DEVTOOLS_FORMATTERS_MEMBER`] to install Mires custom formatters on
    /// `globalThis.devtoolsFormatters` at runtime load. Defaults to `false` so release and
    /// minimal shims emit 0 bytes of DevTools formatter code.
    pub include_devtools_formatters: bool,
}

/// Options controlling manifest-driven runtime emission (`--emit-runtime`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EmitRuntimeOptions {
    /// Emit an ES module (`export { ... }`) instead of a plain `globalThis.__rt` script.
    pub module: bool,
    /// Emit every canonical helper in `runtime/shim.js` instead of only the reachable subset.
    pub full: bool,
    /// Strip comments and unnecessary whitespace from the emitted JavaScript runtime.
    pub minify: bool,
}

/// Emits the smallest closed subset of the bundled `runtime/shim.js` needed by `direct`.
///
/// Member statements are emitted in original `runtime/shim.js` declaration order. Returns a
/// [`RuntimeEmitError`] if any directly or transitively reached member is absent from
/// `runtime/shim.js`.
pub fn emit_minimal_shim(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
) -> Result<String, RuntimeEmitError> {
    emit_minimal_shim_with_options(direct, format, RuntimeBundleOptions::default())
}

/// Like [`emit_minimal_shim`], with explicit [`RuntimeBundleOptions`] (minification and
/// [`BoxSymMode`]).
pub fn emit_minimal_shim_with_options(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
) -> Result<String, RuntimeEmitError> {
    bundle::emit_minimal_shim_from_with_options(runtime_shim::shim(), direct, format, options)
        .map(|emitted| emitted.source)
}

/// Emits a minified inline prelude with direct lexical runtime bindings (omitting
/// `const __rt = { ... };`) with explicit [`RuntimeBundleOptions`], returning the mapping from
/// each direct helper name to its final collision-free identifier avoiding every name in
/// `forbidden_idents`.
pub fn emit_inline_direct_prelude_with_options(
    direct: &BTreeSet<String>,
    forbidden_idents: &BTreeSet<String>,
    options: RuntimeBundleOptions,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    bundle::emit_inline_direct_prelude_from_with_options(
        runtime_shim::shim(),
        direct,
        forbidden_idents,
        options,
    )
}

/// Emits a minified inline prelude with direct lexical runtime bindings (omitting
/// `const __rt = { ... };`) with an explicit [`BoxSymMode`] toggle for `_boxes` and `_offset0_of`,
/// returning the mapping from each direct helper name to its final collision-free identifier
/// avoiding every name in `forbidden_idents`.
pub fn emit_inline_direct_prelude_with_box_sym(
    direct: &BTreeSet<String>,
    forbidden_idents: &BTreeSet<String>,
    box_sym_mode: BoxSymMode,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    emit_inline_direct_prelude_with_options(
        direct,
        forbidden_idents,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode,
            ..RuntimeBundleOptions::default()
        },
    )
}

/// Result of standalone runtime shim extraction (`--emit-runtime` with `--full` or `--members`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StandaloneShim {
    /// Emitted canonical member names in `runtime/shim.js` declaration order.
    pub names: Vec<String>,
    /// Rendered JavaScript source.
    pub source: String,
}

/// Emits a standalone runtime shim (full when `direct == None`, or the minimal transitive closure
/// of `direct`) from either the bundled `runtime/shim.js` (`source_override == None`) or an
/// explicit on-disk shim source.
pub fn emit_standalone_shim(
    source_override: Option<&str>,
    direct: Option<&BTreeSet<String>>,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
) -> Result<StandaloneShim, RuntimeEmitError> {
    let owned_index;
    let index = match source_override {
        Some(source) => {
            owned_index = runtime_shim::ShimIndex::of(source);
            &owned_index
        }
        None => runtime_shim::shim(),
    };
    let emitted = match direct {
        None => bundle::emit_full_shim_from_with_options(
            index,
            matches!(
                format,
                RuntimeFormat::EsmModule | RuntimeFormat::SharedModule
            ),
            options,
        ),
        Some(members) => {
            bundle::emit_minimal_shim_from_with_options(index, members, format, options)?
        }
    };
    Ok(StandaloneShim {
        names: emitted.names,
        source: emitted.source,
    })
}

/// Emits every member of the bundled `runtime/shim.js` as either an ES module (`module == true`)
/// or a plain script (`module == false`).
pub fn emit_full_shim(module: bool) -> String {
    emit_full_shim_with_options(module, RuntimeBundleOptions::default())
}

/// Emits every member of the bundled `runtime/shim.js` with explicit [`RuntimeBundleOptions`].
pub fn emit_full_shim_with_options(module: bool, options: RuntimeBundleOptions) -> String {
    bundle::emit_full_shim_from_with_options(runtime_shim::shim(), module, options).source
}

/// Manifest-driven runtime emission with explicit [`EmitRuntimeOptions`].
///
/// Verifies the artifact manifest and all referenced program files, computes the union of direct
/// runtime helpers across reachable program entries (or all helpers when `full` is set), writes
/// `<out.js>`, binds `runtime.artifact` (and ESM runtime import edges) in `<manifest.json>`, and
/// re-verifies the updated manifest on disk.
pub fn emit_runtime_from_manifest_with_options(
    manifest_path: &Path,
    out_path: &Path,
    options: EmitRuntimeOptions,
) -> Result<(), RuntimeEmitError> {
    bundle::try_emit_runtime_from_manifest(manifest_path, out_path, options)
}

/// Evaluation rule combining an [`ElidableTable`]'s `kept_by` list with cross-table dependencies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TableKeepRule {
    /// Kept iff at least one member in `kept_by` is present in `needed`.
    AnyPresent,
    /// Kept iff at least one member in `kept_by` is directly referenced by user code (`direct`).
    DirectPresent,
    /// Kept iff `_addr_mint` is reachable in `needed` AND at least one member in `kept_by` is
    /// directly referenced by user code (`direct`).
    AddrMintAndDirectPresent,
    /// Kept iff `_blocks` is live AND at least one member in `kept_by` is present in `needed`.
    BlocksAndAnyPresent,
    /// Kept iff `scale` or `_bv_enable` is present in `needed`, OR `_live_addrs` is kept live
    /// (`_addr_mint` reachable AND `resolve_addr` directly referenced).
    OpaqueTable,
    /// Kept iff at least one member in `kept_by` is present, OR `tail_ref` is present with a live
    /// `_boxes` reader, OR `tail_slice` is present alongside `retype_rc`.
    BoxesTable,
}

/// Single-source declarative description of a dead-feature runtime table in `runtime/shim.js`
/// that collapses to `null` whenever none of its writer/trigger members are reachable.
struct ElidableTable {
    table_member: ShimHelper,
    kept_by: &'static [ShimHelper],
    rule: TableKeepRule,
    /// Whether unpruned lexical emission explicitly replaces this table's declaration with `null`.
    replace_with_null: bool,
}

/// Members whose presence requires `tail_ref` to keep registering records in `_boxes`.
const TAIL_REF_BOXES_READERS: &[ShimHelper] = &[
    ShimHelper::RetypeRc,
    ShimHelper::Box,
    ShimHelper::Addr,
    ShimHelper::PtrAlignMask,
    ShimHelper::AddrResolve,
    ShimHelper::ResolveAddr,
    ShimHelper::PtrEq,
    ShimHelper::DynFromRaw,
    ShimHelper::EraseIndirect,
    ShimHelper::EraseArray,
    ShimHelper::ExtractFieldBack,
    ShimHelper::UnprojectField,
    ShimHelper::UnprojectFieldOr,
];

/// Canonical declarative table of all elidable dead-feature runtime tables in `runtime/shim.js`.
///
/// Every `table_member` and `kept_by` entry is typed via [`ShimHelper`] and verified against
/// `runtime/shim.js` by unit tests.
const ELIDABLE_TABLES: &[ElidableTable] = &[
    ElidableTable {
        table_member: ShimHelper::AddrOnGrow,
        kept_by: &[ShimHelper::AddrMint],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::AddrOnTransfer,
        kept_by: &[ShimHelper::AddrMint],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::UnwindPanic,
        kept_by: &[
            ShimHelper::IsPanic,
            ShimHelper::JsPanicError,
            ShimHelper::JsCatchUnwind,
            ShimHelper::UnwindEnter,
            ShimHelper::UnwindExit,
            ShimHelper::JsUnwindDepth,
            ShimHelper::JsSetUnwindDepth,
        ],
        rule: TableKeepRule::DirectPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::Blocks,
        kept_by: &[
            ShimHelper::Register,
            ShimHelper::TBoxNewBlk,
            ShimHelper::TBoxNewBlkTracked,
            ShimHelper::TAllocTaBlk,
            ShimHelper::TAllocArrBlk,
        ],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::Boxes,
        kept_by: &[
            ShimHelper::Box,
            ShimHelper::EraseIndirect,
            ShimHelper::EraseArray,
            ShimHelper::FieldPtr,
            ShimHelper::NvBoxTrackSlot,
            ShimHelper::NvBoxTrackArr,
            ShimHelper::NvZeroedArrFnTracked,
            ShimHelper::NvZeroedArrFnTrackedP,
            ShimHelper::TAllocArr,
            ShimHelper::TAllocZ,
            ShimHelper::PutTracked,
            ShimHelper::RcBind,
            ShimHelper::RcDetachClone,
            ShimHelper::RcTryTake,
        ],
        rule: TableKeepRule::BoxesTable,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::Bv,
        kept_by: &[ShimHelper::BvEnable],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::W2State,
        kept_by: &[
            ShimHelper::W2Enable,
            ShimHelper::W2U8,
            ShimHelper::W2I8,
            ShimHelper::W2I16,
            ShimHelper::W2U16,
            ShimHelper::W2I32,
            ShimHelper::W2U32,
            ShimHelper::W2F32,
            ShimHelper::W2F64,
            ShimHelper::W2Dv,
            ShimHelper::W2Live,
        ],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::ElementViewOf,
        kept_by: &[ShimHelper::ElementView, ShimHelper::ChunkSlice],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::FlattenViewOf,
        kept_by: &[ShimHelper::FlattenView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::ChunkViewOf,
        kept_by: &[ShimHelper::ChunkSlice],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::FieldViewOf,
        kept_by: &[ShimHelper::FieldView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::FmOf,
        kept_by: &[ShimHelper::Scale],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::LiveAddrs,
        kept_by: &[ShimHelper::ResolveAddr],
        rule: TableKeepRule::AddrMintAndDirectPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::FnAddrs,
        kept_by: &[ShimHelper::ResolveFnAddr],
        rule: TableKeepRule::AddrMintAndDirectPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::Offset0Of,
        kept_by: &[ShimHelper::NotePrefix],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::PodByteViews,
        kept_by: &[ShimHelper::PodByteView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::PodElemViewOf,
        kept_by: &[ShimHelper::PodElemViewInternal],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::PodUnbyteOf,
        kept_by: &[ShimHelper::PodUnbyteView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::UnbyteElemOf,
        kept_by: &[ShimHelper::PodUnbyteView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::PodUnelemOf,
        kept_by: &[ShimHelper::PodUnelemView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::UnelemElemOf,
        kept_by: &[ShimHelper::PodUnelemView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::PodViewOf,
        kept_by: &[
            ShimHelper::PodView,
            ShimHelper::PodStrideView,
            ShimHelper::PodByteArrayView,
            ShimHelper::PodElemArrayView,
        ],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::SignViewOf,
        kept_by: &[ShimHelper::ByteSign],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::ScalarViewOf,
        kept_by: &[ShimHelper::ScalarView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::UnscaleRefuseOf,
        kept_by: &[ShimHelper::UnscaleRefuseView],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::UninitBlocks,
        kept_by: &[ShimHelper::UnscaleUninit],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::FreshBlks,
        kept_by: &[
            ShimHelper::Alloc,
            ShimHelper::AllocZeroed,
            ShimHelper::UnscaleUninit,
        ],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::SplitOf,
        kept_by: &[ShimHelper::SplitInit],
        rule: TableKeepRule::BlocksAndAnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::Rg,
        kept_by: &[
            ShimHelper::RetypeInternal,
            ShimHelper::Unscale1Ind,
            ShimHelper::BvEnable,
        ],
        rule: TableKeepRule::BlocksAndAnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::RegionOf,
        kept_by: &[
            ShimHelper::RetypeInternal,
            ShimHelper::Unscale1Ind,
            ShimHelper::BvEnable,
        ],
        rule: TableKeepRule::BlocksAndAnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::Op,
        kept_by: &[
            ShimHelper::Scale,
            ShimHelper::ResolveAddr,
            ShimHelper::BvEnable,
        ],
        rule: TableKeepRule::OpaqueTable,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::OpaqueBytes,
        kept_by: &[ShimHelper::OpaqueCopy],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::UninitOwner,
        kept_by: &[ShimHelper::UninitCast],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::BsubProp,
        kept_by: &[ShimHelper::BstrBytes],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::BsubOf,
        kept_by: &[ShimHelper::BstrBytes],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: ShimHelper::StrMemoTag,
        kept_by: &[ShimHelper::DetachStrMemo],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: ShimHelper::NvAliasOf,
        kept_by: &[ShimHelper::NvFromRawTa, ShimHelper::NvFromRawArr],
        rule: TableKeepRule::AnyPresent,
        replace_with_null: false,
    },
];
