//! Pure-Rust runtime shim trimmer and emitter.
//!
//! Replaces `scripts/minimal-shim.mjs` with an in-process implementation over the bundled
//! `runtime/shim.js` index (`crate::runtime_shim::shim()`). Supports three output formats:
//!
//! * [`RuntimeFormat::Script`] — plain script assigning `globalThis.__rt.<name> = ...`.
//! * [`RuntimeFormat::EsmModule`] — lexical `$rt_<name>` ES module with dead-feature elisions and
//!   `export { $rt_<name> as <name>, ... };`.
//! * [`RuntimeFormat::InlinePrelude`] — compact lexical `$rt_<name>` prelude with the same
//!   dead-feature elisions, ending in `const __rt = { <direct>: $rt_<direct>, ... };` so a
//!   self-contained module resolves `__rt.<name>` lexically with zero global mutation.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::io;
use std::path::Path;

use crate::runtime_shim;

mod bundle;
mod elide;
mod mangle;
#[cfg(test)]
mod tests;

pub use mangle::minify_shim_js;

/// Output shape for [`emit_minimal_shim`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeFormat {
    /// Plain script setting members on `globalThis.__rt`.
    Script,
    /// Lexical ES module exporting `$rt_<name> as <name>` with dead-feature elisions.
    EsmModule,
    /// Lexical inline prelude ending with `const __rt = { ... };` for directly referenced members.
    InlinePrelude,
}

/// Lexical output variant for [`ShimMode::Lexical`], partitioning the three non-script layouts so
/// rendering and minification dispatch exhaustively with zero unreachable branches.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalFormat {
    /// Standalone ES module exporting `$rt_<name> as <name>`.
    EsmModule,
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

/// Code-generation and specialization options for emitted runtime shims.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RuntimeBundleOptions {
    /// Strip comments, mangle internal bindings, prune dead branches, and minify whitespace.
    pub minify: bool,
    /// Symbol property definition mode for `_boxes` and `_offset0_of`.
    pub box_sym_mode: BoxSymMode,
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

/// Typed variant of [`emit_minimal_shim_with_minify`] returning [`RuntimeEmitError`].
pub fn try_emit_minimal_shim(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    minify: bool,
) -> Result<String, RuntimeEmitError> {
    try_emit_minimal_shim_with_options(
        direct,
        format,
        RuntimeBundleOptions {
            minify,
            box_sym_mode: BoxSymMode::NonEnumerable,
        },
    )
}

/// Typed variant of [`emit_minimal_shim_with_options`] returning [`RuntimeEmitError`].
pub fn try_emit_minimal_shim_with_options(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
) -> Result<String, RuntimeEmitError> {
    bundle::emit_minimal_shim_from_with_options(runtime_shim::shim(), direct, format, options)
        .map(|emitted| emitted.source)
}

/// Emits the smallest closed subset of the bundled `runtime/shim.js` needed by `direct`.
///
/// Member statements are emitted in original `runtime/shim.js` declaration order. Returns an error
/// if any directly or transitively reached member is absent from `runtime/shim.js`.
pub fn emit_minimal_shim(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
) -> Result<String, String> {
    emit_minimal_shim_with_minify(direct, format, false)
}

/// Like [`emit_minimal_shim`], with optional comment/whitespace minification for release builds.
pub fn emit_minimal_shim_with_minify(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    minify: bool,
) -> Result<String, String> {
    try_emit_minimal_shim(direct, format, minify).map_err(|err| err.to_string())
}

/// Like [`emit_minimal_shim`], with explicit [`RuntimeBundleOptions`] (minification and
/// [`BoxSymMode`]).
pub fn emit_minimal_shim_with_options(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
) -> Result<String, String> {
    try_emit_minimal_shim_with_options(direct, format, options).map_err(|err| err.to_string())
}

/// Typed variant of [`emit_inline_direct_prelude`] returning [`RuntimeEmitError`].
pub fn try_emit_inline_direct_prelude(
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    try_emit_inline_direct_prelude_with_box_sym(direct, forbidden_idents, BoxSymMode::NonEnumerable)
}

/// Typed variant of [`emit_inline_direct_prelude_with_box_sym`] returning [`RuntimeEmitError`].
pub fn try_emit_inline_direct_prelude_with_box_sym(
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
    box_sym_mode: BoxSymMode,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    bundle::emit_inline_direct_prelude_from_with_box_sym(
        runtime_shim::shim(),
        direct,
        forbidden_idents,
        box_sym_mode,
    )
}

/// Emits a minified inline prelude with direct lexical runtime bindings (omitting
/// `const __rt = { ... };`) and returns the mapping from each direct helper name to its final
/// collision-free identifier avoiding every name in `forbidden_idents`.
pub fn emit_inline_direct_prelude(
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
) -> Result<DirectInlinePrelude, String> {
    try_emit_inline_direct_prelude(direct, forbidden_idents).map_err(|err| err.to_string())
}

/// Like [`emit_inline_direct_prelude`], with an explicit [`BoxSymMode`] toggle for `_boxes` and
/// `_offset0_of`.
pub fn emit_inline_direct_prelude_with_box_sym(
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
    box_sym_mode: BoxSymMode,
) -> Result<DirectInlinePrelude, String> {
    try_emit_inline_direct_prelude_with_box_sym(direct, forbidden_idents, box_sym_mode)
        .map_err(|err| err.to_string())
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

/// Pure-Rust equivalent of `scripts/minimal-shim.mjs --manifest <manifest.json> <out.js>`.
///
/// Verifies the artifact manifest and all referenced program files, computes the union of direct
/// runtime helpers across reachable program entries (or all helpers when `full` is set), writes
/// `<out.js>`, binds `runtime.artifact` (and ESM runtime import edges) in `<manifest.json>`, and
/// re-verifies the updated manifest on disk.
pub fn emit_runtime_from_manifest(
    manifest_path: &Path,
    out_path: &Path,
    module: bool,
    full: bool,
) -> Result<(), String> {
    emit_runtime_from_manifest_with_options(
        manifest_path,
        out_path,
        EmitRuntimeOptions {
            module,
            full,
            minify: false,
        },
    )
}

/// Manifest-driven runtime emission with explicit [`EmitRuntimeOptions`].
pub fn emit_runtime_from_manifest_with_options(
    manifest_path: &Path,
    out_path: &Path,
    options: EmitRuntimeOptions,
) -> Result<(), String> {
    try_emit_runtime_from_manifest(manifest_path, out_path, options).map_err(|err| err.to_string())
}

/// Typed variant of [`emit_runtime_from_manifest_with_options`] returning [`RuntimeEmitError`].
pub fn try_emit_runtime_from_manifest(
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
    /// Kept iff `_blocks` is live AND at least one member in `kept_by` is present in `needed`.
    BlocksAndAnyPresent,
    /// Kept iff at least one member in `kept_by` is present, OR `tail_ref` is present with a live
    /// `_boxes` reader, OR `tail_slice` is present alongside `retype_rc`.
    BoxesTable,
}

/// Single-source declarative description of a dead-feature runtime table in `runtime/shim.js`
/// that collapses to `null` whenever none of its writer/trigger members are reachable.
struct ElidableTable {
    table_member: &'static str,
    kept_by: &'static [&'static str],
    rule: TableKeepRule,
    /// Whether `table_member === null` / `!== null` checks are eligible for dead-branch pruning.
    prune_null_checks: bool,
    /// Whether unpruned lexical emission explicitly replaces this table's declaration with `null`.
    replace_with_null: bool,
}

/// Members whose presence requires `tail_ref` to keep registering records in `_boxes`.
const TAIL_REF_BOXES_READERS: &[&str] = &[
    "retype_rc",
    "box",
    "_addr_resolve",
    "resolve_addr",
    "ptr_eq",
    "dyn_from_raw",
    "erase_indirect",
    "erase_array",
    "_bv_enable",
    "_extract_field_back",
    "unproject_field",
    "unproject_field_or",
];

/// Canonical declarative table of all elidable dead-feature runtime tables in `runtime/shim.js`.
///
/// Every `table_member` and `kept_by` entry is verified against `runtime/shim.js` by unit tests.
const ELIDABLE_TABLES: &[ElidableTable] = &[
    ElidableTable {
        table_member: "_blocks",
        kept_by: &[
            "_register",
            "t_box_new_blk",
            "t_box_new_blk_tracked",
            "t_alloc_ta_blk",
            "t_alloc_arr_blk",
        ],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: "_boxes",
        kept_by: &[
            "box",
            "erase_indirect",
            "erase_array",
            "field_ptr",
            "nv_box_track_slot",
            "nv_box_track_arr",
            "nv_zeroed_arr_fn_tracked",
            "nv_zeroed_arr_fn_tracked_p",
            "t_box_new_tracked",
            "t_box_new_blk_tracked",
            "t_alloc_arr",
            "t_alloc_z",
            "_put_tracked",
        ],
        rule: TableKeepRule::BoxesTable,
        prune_null_checks: true,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: "_bv",
        kept_by: &["_bv_enable"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: "_element_view_of",
        kept_by: &["_element_view", "chunk_slice"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: "_flatten_view_of",
        kept_by: &["_flatten_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: true,
    },
    ElidableTable {
        table_member: "_chunk_view_of",
        kept_by: &["chunk_slice"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_field_view_of",
        kept_by: &["_field_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_fm_of",
        kept_by: &["scale"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_live_addrs",
        kept_by: &["resolve_addr"],
        rule: TableKeepRule::DirectPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_offset0_of",
        kept_by: &["note_prefix"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_pod_byte_views",
        kept_by: &["pod_byte_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_pod_elem_view_of",
        kept_by: &["_pod_elem_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_pod_unbyte_of",
        kept_by: &["pod_unbyte_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_unbyte_elem_of",
        kept_by: &["pod_unbyte_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_pod_unelem_of",
        kept_by: &["pod_unelem_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_unelem_elem_of",
        kept_by: &["pod_unelem_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_pod_view_of",
        kept_by: &[
            "pod_view",
            "pod_stride_view",
            "pod_byte_array_view",
            "pod_elem_array_view",
        ],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_sign_view_of",
        kept_by: &["byte_sign"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_scalar_view_of",
        kept_by: &["_scalar_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_unscale_refuse_of",
        kept_by: &["_unscale_refuse_view"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_split_of",
        kept_by: &["_split_init"],
        rule: TableKeepRule::BlocksAndAnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_bsub_prop",
        kept_by: &["bstr_bytes"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: false,
    },
    ElidableTable {
        table_member: "_str_memo_tag",
        kept_by: &["detach_str_memo"],
        rule: TableKeepRule::AnyPresent,
        prune_null_checks: true,
        replace_with_null: true,
    },
];
