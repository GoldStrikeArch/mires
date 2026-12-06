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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use mires_jsast::artifact::{Artifact, ArtifactKind, ArtifactManifest, VerifiedManifest};
use rcgjs_object::ident;
use rcgjs_object::jslex::{self, TokenKind};

use crate::runtime_shim::{self, ShimIndex};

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

struct EmittedShim {
    names: Vec<String>,
    source: String,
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
    emit_minimal_shim_from(runtime_shim::shim(), direct, format, minify)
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

/// Typed variant of [`emit_inline_direct_prelude`] returning [`RuntimeEmitError`].
pub fn try_emit_inline_direct_prelude(
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    emit_inline_direct_prelude_from(runtime_shim::shim(), direct, forbidden_idents)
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

/// Emits every member of the bundled `runtime/shim.js` as either an ES module (`module == true`)
/// or a plain script (`module == false`).
pub fn emit_full_shim(module: bool) -> String {
    emit_full_shim_from(runtime_shim::shim(), module, false).source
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
    let EmitRuntimeOptions {
        module,
        full,
        minify,
    } = options;
    let manifest_dir = manifest_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let verified = VerifiedManifest::read_and_verify(manifest_path, manifest_dir)
        .map_err(|err| RuntimeEmitError::Manifest(err.to_string()))?;
    let directory = verified.directory().to_path_buf();
    let mut manifest = verified.into_inner();

    let (output_identity, provider_name) =
        resolve_provider_output(&directory, out_path, &manifest)?;

    let mut resources = BTreeSet::new();
    for entry_name in manifest.entries.keys() {
        let reachable = manifest
            .reachable(entry_name)
            .map_err(|err| RuntimeEmitError::Manifest(err.to_string()))?;
        resources.extend(reachable);
    }
    // Include every `ArtifactKind::Program` artifact present in the manifest (for example, the
    // unsplit entry module alongside attribute-discovered chunks when `split == true`) so the
    // emitted shared runtime shim satisfies every program artifact in the package.
    for (name, artifact) in &manifest.artifacts {
        if artifact.kind == ArtifactKind::Program {
            resources.insert(name.clone());
        }
    }

    let index = runtime_shim::shim();
    let canonical_sha256 = runtime_shim::runtime_source_sha256();
    let (direct, requirements) = collect_manifest_requirements(
        &manifest,
        &directory,
        &resources,
        index,
        &canonical_sha256,
        &output_identity,
        module,
    )?;

    let emitted = if full {
        emit_full_shim_from(index, module, minify)
    } else {
        let format = if module {
            RuntimeFormat::EsmModule
        } else {
            RuntimeFormat::Script
        };
        emit_minimal_shim_from(index, &direct, format, minify)?
    };

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            RuntimeEmitError::io(format!("error creating `{}`", parent.display()), err)
        })?;
    }
    fs::write(out_path, emitted.source.as_bytes()).map_err(|err| {
        RuntimeEmitError::io(format!("error writing `{}`", out_path.display()), err)
    })?;

    for name in &requirements {
        if let Some(artifact) = manifest.artifacts.get_mut(name) {
            if let Some(runtime) = artifact.runtime.as_mut() {
                runtime.artifact = Some(provider_name.clone());
                if let Some(mod_spec) = &runtime.module {
                    artifact
                        .imports
                        .insert(mod_spec.clone(), Some(provider_name.clone()));
                }
            }
        }
    }

    let mut runtime_artifact = Artifact::new(ArtifactKind::Runtime, emitted.source.as_bytes());
    if module {
        runtime_artifact.exports = emitted.names.into_iter().collect();
    }
    manifest.artifacts.insert(provider_name, runtime_artifact);

    manifest.write(manifest_path).map_err(|err| {
        RuntimeEmitError::Manifest(format!(
            "error writing `{}`: {err}",
            manifest_path.display()
        ))
    })?;
    VerifiedManifest::read_and_verify(manifest_path, manifest_dir)
        .map_err(|err| RuntimeEmitError::VerificationFailed(err.to_string()))?;
    Ok(())
}

fn resolve_provider_output(
    directory: &Path,
    out_path: &Path,
    manifest: &ArtifactManifest,
) -> Result<(PathBuf, String), RuntimeEmitError> {
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            RuntimeEmitError::io(format!("error creating `{}`", parent.display()), err)
        })?;
    }
    let output_identity = if out_path.exists() {
        fs::canonicalize(out_path).map_err(|err| RuntimeEmitError::io("", err))?
    } else {
        let out_parent = out_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = out_path
            .file_name()
            .ok_or(RuntimeEmitError::InvalidOutputPath(
                "runtime output must name a file",
            ))?;
        fs::canonicalize(out_parent)
            .map_err(|err| RuntimeEmitError::io("", err))?
            .join(file_name)
    };

    let rel = output_identity.strip_prefix(directory).map_err(|_| {
        RuntimeEmitError::InvalidOutputPath("runtime output must be inside the artifact package")
    })?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                let text = part.to_str().ok_or(RuntimeEmitError::InvalidOutputPath(
                    "runtime output path must be valid UTF-8",
                ))?;
                if text.is_empty() || text.contains('\\') {
                    return Err(RuntimeEmitError::InvalidOutputPath(
                        "runtime output must be inside the artifact package",
                    ));
                }
                parts.push(text);
            }
            _ => {
                return Err(RuntimeEmitError::InvalidOutputPath(
                    "runtime output must be inside the artifact package",
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err(RuntimeEmitError::InvalidOutputPath(
            "runtime output must be inside the artifact package",
        ));
    }
    let provider_name = parts.join("/");

    if manifest
        .artifacts
        .get(&provider_name)
        .is_some_and(|existing| existing.kind != ArtifactKind::Runtime)
    {
        return Err(RuntimeEmitError::OutputCollision);
    }

    Ok((output_identity, provider_name))
}

fn collect_manifest_requirements(
    manifest: &ArtifactManifest,
    directory: &Path,
    resources: &BTreeSet<String>,
    index: &ShimIndex,
    canonical_sha256: &str,
    output_identity: &Path,
    module: bool,
) -> Result<(BTreeSet<String>, Vec<String>), RuntimeEmitError> {
    let mut direct = BTreeSet::new();
    let mut requirements = Vec::new();

    for name in resources {
        let Some(artifact) = manifest.artifacts.get(name) else {
            continue;
        };
        if artifact.kind != ArtifactKind::Program {
            continue;
        }
        let program_text = fs::read_to_string(directory.join(name)).map_err(|err| {
            RuntimeEmitError::io(format!("{name}: error reading program artifact"), err)
        })?;
        let observed = runtime_shim::runtime_members(&program_text);
        let declared: BTreeSet<String> = artifact
            .runtime
            .as_ref()
            .map(|rt| {
                rt.direct
                    .iter()
                    .chain(rt.external.iter())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if observed != declared {
            return Err(RuntimeEmitError::MembersDisagree {
                artifact: name.clone(),
            });
        }
        let Some(runtime) = &artifact.runtime else {
            continue;
        };
        if runtime.source_sha256 != canonical_sha256 {
            return Err(RuntimeEmitError::SourceHashMismatch);
        }
        if module != runtime.module.is_some() {
            return Err(RuntimeEmitError::ModuleModeMismatch {
                artifact: name.clone(),
            });
        }
        if module && !runtime.external.is_empty() {
            return Err(RuntimeEmitError::ExternalInModuleMode {
                artifact: name.clone(),
                members: runtime.external.iter().cloned().collect(),
            });
        }
        if runtime
            .external
            .iter()
            .any(|member| index.members.contains_key(member))
        {
            return Err(RuntimeEmitError::CanonicalDeclaredExternal {
                artifact: name.clone(),
            });
        }
        if let Some(mod_spec) = &runtime.module {
            if !mod_spec.starts_with("./")
                || lexical_join(directory, Path::new(mod_spec)) != output_identity
            {
                return Err(RuntimeEmitError::OutputDoesNotSupplyModule {
                    artifact: name.clone(),
                    specifier: mod_spec.clone(),
                });
            }
        }
        let closed = index
            .try_closure(&runtime.direct)
            .map_err(RuntimeEmitError::MissingMembers)?;
        if closed != runtime.closure {
            return Err(RuntimeEmitError::ClosureMismatch {
                artifact: name.clone(),
            });
        }
        direct.extend(runtime.direct.iter().cloned());
        requirements.push(name.clone());
    }

    Ok((direct, requirements))
}

fn lexical_join(base: &Path, relative: &Path) -> PathBuf {
    let mut normalized = base.to_path_buf();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
            Component::RootDir | Component::Prefix(_) => {
                normalized = PathBuf::from(component.as_os_str());
            }
        }
    }
    normalized
}

type MinimalShimSubset = (Vec<String>, BTreeSet<String>, BTreeMap<String, String>);

fn resolve_minimal_subset(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    prune_dead_branches: bool,
) -> Result<MinimalShimSubset, RuntimeEmitError> {
    let mut needed = index
        .try_closure(direct)
        .map_err(RuntimeEmitError::MissingMembers)?;

    let mut pruned_stmts: BTreeMap<String, String> = BTreeMap::new();
    if prune_dead_branches {
        let mut all_false_flags: BTreeSet<String> = BTreeSet::new();
        for _ in 0..6 {
            let plan = ElisionPlan::from_needed(&needed);
            let round_false_flags = collect_dead_false_flags(needed.iter().map(|name| {
                pruned_stmts
                    .get(name)
                    .unwrap_or(&index.members[name])
                    .as_str()
            }));
            all_false_flags.extend(round_false_flags);
            let mut next_pruned: BTreeMap<String, String> = BTreeMap::new();
            for name in &needed {
                let raw = prepare_member_stmt(index, name, &plan, &all_false_flags, true);
                next_pruned.insert(name.clone(), raw);
            }
            let changed = next_pruned != pruned_stmts;
            pruned_stmts = next_pruned;
            let reachable = reachable_after_pruning(index, direct, &pruned_stmts);
            if reachable.len() >= needed.len() && !changed {
                break;
            }
            needed = reachable;
        }
    }

    let names: Vec<String> = index
        .order
        .iter()
        .filter(|name| needed.contains(*name))
        .cloned()
        .collect();
    Ok((names, needed, pruned_stmts))
}

fn emit_minimal_shim_from(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    minify: bool,
) -> Result<EmittedShim, RuntimeEmitError> {
    if format == RuntimeFormat::InlinePrelude && direct.is_empty() {
        return Ok(EmittedShim {
            names: Vec::new(),
            source: String::new(),
        });
    }

    let mode = ShimMode::from(format);
    let prune_dead_branches = minify && matches!(mode, ShimMode::Lexical(_));
    let (names, needed, pruned_stmts) = resolve_minimal_subset(index, direct, prune_dead_branches)?;
    let raw_source = render_shim(
        index,
        &names,
        &needed,
        direct,
        mode,
        if prune_dead_branches {
            Some(&pruned_stmts)
        } else {
            None
        },
    );
    let source = finalize_shim(raw_source, mode, minify);
    Ok(EmittedShim { names, source })
}

fn finalize_shim(raw_source: String, mode: ShimMode, minify: bool) -> String {
    if !minify {
        return raw_source;
    }
    let mangled = match mode {
        ShimMode::Script => raw_source,
        ShimMode::Lexical(LexicalFormat::EsmModule) => {
            mangle_shim_js(&raw_source, MangleScope::Module)
        }
        ShimMode::Lexical(LexicalFormat::InlineNamespace | LexicalFormat::InlineDirect) => {
            mangle_shim_js(&raw_source, MangleScope::InlinePrelude)
        }
    };
    minify_shim_js(&mangled)
}

fn emit_inline_direct_prelude_from(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    if direct.is_empty() {
        return Ok(DirectInlinePrelude {
            source: String::new(),
            member_idents: BTreeMap::new(),
        });
    }

    let (names, needed, pruned_stmts) = resolve_minimal_subset(index, direct, true)?;
    let raw_source = render_lexical_shim(
        index,
        &names,
        &needed,
        direct,
        LexicalFormat::InlineDirect,
        Some(&pruned_stmts),
    );
    let mangled = mangle_shim_js_with_options(
        &raw_source,
        MangleScope::InlinePrelude,
        Some(forbidden_idents),
        Some(direct),
    );
    let mut member_idents = BTreeMap::new();
    for name in direct {
        let rt_ident = format!("$rt_{name}");
        let final_ident = mangled.renames.get(&rt_ident).cloned().unwrap_or(rt_ident);
        member_idents.insert(name.clone(), final_ident);
    }
    let source = minify_shim_js(&mangled.source);
    Ok(DirectInlinePrelude {
        source,
        member_idents,
    })
}

fn emit_full_shim_from(index: &ShimIndex, module: bool, minify: bool) -> EmittedShim {
    let names = index.order.clone();
    let needed: BTreeSet<String> = names.iter().cloned().collect();
    let mode = if module {
        ShimMode::Lexical(LexicalFormat::EsmModule)
    } else {
        ShimMode::Script
    };
    let raw_source = render_shim(index, &names, &needed, &needed, mode, None);
    let source = finalize_shim(raw_source, mode, minify);
    EmittedShim { names, source }
}

/// Evaluation rule combining an [`ElidableTable`]'s `kept_by` list with cross-table dependencies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TableKeepRule {
    /// Kept iff at least one member in `kept_by` is present in `needed`.
    AnyPresent,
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
        prune_null_checks: false,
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
        kept_by: &["_addr_mint"],
        rule: TableKeepRule::AnyPresent,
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

#[derive(Clone, Copy)]
enum ElidedMember {
    Null,
    BlockFn {
        params: &'static str,
        body: &'static str,
    },
    ExprFn {
        params: &'static str,
        expr: &'static str,
        paren_in_arrow: bool,
    },
}

impl ElidedMember {
    fn to_global_stmt(self, name: &str) -> String {
        match self {
            Self::Null => format!("globalThis.__rt.{name} = null;"),
            Self::BlockFn { params, body } => {
                format!("globalThis.__rt.{name} = {params} => {{ {body} }};")
            }
            Self::ExprFn {
                params,
                expr,
                paren_in_arrow,
            } => {
                if paren_in_arrow {
                    format!("globalThis.__rt.{name} = {params} => ({expr});")
                } else {
                    format!("globalThis.__rt.{name} = {params} => {expr};")
                }
            }
        }
    }

    fn to_lexical_stmt(self, name: &str) -> String {
        match self {
            Self::Null => format!("const $rt_{name} = null;"),
            Self::BlockFn { params, body } => format!("function $rt_{name}{params} {{ {body} }}"),
            Self::ExprFn { params, expr, .. } => {
                format!("function $rt_{name}{params} {{ return {expr}; }}")
            }
        }
    }
}

#[derive(Clone, Copy)]
enum SpecializationGuard {
    TailRefBoxes,
    Rc,
    Blocks,
}

struct ElidedSpecialization {
    member: &'static str,
    guard: SpecializationGuard,
    replacement: ElidedMember,
}

const ELIDED_SPECIALIZATIONS: &[ElidedSpecialization] = &[
    ElidedSpecialization {
        member: "tail_ref",
        guard: SpecializationGuard::TailRefBoxes,
        replacement: ElidedMember::BlockFn {
            params: "(p)",
            body: "const slot = p.$p; if (slot === null || typeof slot !== \"object\") return { $p: slot, $m: p.$m }; let record = slot.$b[slot.$o]; if (record === undefined) { record = {}; slot.$b[slot.$o] = record; } return { $p: record, $m: p.$m };",
        },
    },
    ElidedSpecialization {
        member: "tail_slice",
        guard: SpecializationGuard::Rc,
        replacement: ElidedMember::ExprFn {
            params: "(record, key, len)",
            expr: "{ $b: record !== null && typeof record === \"object\" ? record[key] : record, $o: 0, $l: len }",
            paren_in_arrow: true,
        },
    },
    ElidedSpecialization {
        member: "tail_slice_raw",
        guard: SpecializationGuard::Rc,
        replacement: ElidedMember::BlockFn {
            params: "(p, key)",
            body: "const s = p.$p, r = s !== null && typeof s === \"object\" ? s.$b[s.$o] : s; return { $b: r !== null && typeof r === \"object\" ? r[key] : r, $o: 0, $l: p.$m };",
        },
    },
    ElidedSpecialization {
        member: "_blk_get",
        guard: SpecializationGuard::Blocks,
        replacement: ElidedMember::ExprFn {
            params: "()",
            expr: "undefined",
            paren_in_arrow: false,
        },
    },
];

struct ElisionPlan {
    elide_rc: bool,
    elide_tail_ref_boxes: bool,
    elide_boxes: bool,
    elide_blocks: bool,
    null_flags: BTreeSet<&'static str>,
    null_replacements: BTreeSet<&'static str>,
}

impl ElisionPlan {
    fn from_needed(needed: &BTreeSet<String>) -> Self {
        let has = |name: &str| needed.contains(name);
        let elide_rc = !has("retype_rc");
        let elide_tail_ref_boxes = !TAIL_REF_BOXES_READERS.iter().any(|name| has(name));

        let mut elide_blocks = true;
        let mut elide_boxes = true;
        let mut null_flags = BTreeSet::new();
        let mut null_replacements = BTreeSet::new();

        for table in ELIDABLE_TABLES {
            let any_kept_by = table.kept_by.iter().any(|name| has(name));
            let kept = match table.rule {
                TableKeepRule::AnyPresent => any_kept_by,
                TableKeepRule::BlocksAndAnyPresent => !elide_blocks && any_kept_by,
                TableKeepRule::BoxesTable => {
                    any_kept_by
                        || (has("tail_ref") && !elide_tail_ref_boxes)
                        || (has("tail_slice") && !elide_rc)
                }
            };
            let elided = !kept;
            if table.table_member == "_blocks" {
                elide_blocks = elided;
            } else if table.table_member == "_boxes" {
                elide_boxes = elided;
            }
            if elided {
                if table.prune_null_checks {
                    null_flags.insert(table.table_member);
                }
                if table.replace_with_null {
                    null_replacements.insert(table.table_member);
                }
            }
        }

        Self {
            elide_rc,
            elide_tail_ref_boxes,
            elide_boxes,
            elide_blocks,
            null_flags,
            null_replacements,
        }
    }

    fn guard_active(&self, guard: SpecializationGuard) -> bool {
        match guard {
            SpecializationGuard::TailRefBoxes => self.elide_tail_ref_boxes,
            SpecializationGuard::Rc => self.elide_rc,
            SpecializationGuard::Blocks => self.elide_blocks,
        }
    }

    /// Canonical dead-feature replacement lookup shared by pruning (`prepare_member_stmt`) and
    /// lexical rendering (`render_lexical_shim`).
    fn replacement(&self, name: &str) -> Option<ElidedMember> {
        if self.null_replacements.contains(name) {
            return Some(ElidedMember::Null);
        }
        ELIDED_SPECIALIZATIONS
            .iter()
            .find(|spec| spec.member == name && self.guard_active(spec.guard))
            .map(|spec| spec.replacement)
    }
}

fn prepare_member_stmt(
    index: &ShimIndex,
    name: &str,
    plan: &ElisionPlan,
    false_flags: &BTreeSet<String>,
    prune_branches: bool,
) -> String {
    if let Some(elided) = plan.replacement(name) {
        return elided.to_global_stmt(name);
    }
    let mut stmt = index.members[name].clone();
    if plan.elide_boxes && name == "_put" {
        stmt = strip_put_boxes_block(&stmt);
    }
    if prune_branches && (!plan.null_flags.is_empty() || !false_flags.is_empty()) {
        stmt = prune_elided_branches(&stmt, &plan.null_flags, false_flags);
    } else if !false_flags.is_empty() {
        stmt = prune_elided_branches(&stmt, &BTreeSet::new(), false_flags);
    }
    if !false_flags.is_empty() {
        stmt = rewrite_false_flag_decls_to_const(&stmt, false_flags);
    }
    stmt
}

fn reachable_after_pruning(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    pruned_stmts: &BTreeMap<String, String>,
) -> BTreeSet<String> {
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut queue: Vec<String> = Vec::new();
    for name in direct {
        if pruned_stmts.contains_key(name) && visited.insert(name.clone()) {
            queue.push(name.clone());
        }
    }
    while let Some(cur) = queue.pop() {
        let Some(stmt) = pruned_stmts.get(&cur) else {
            continue;
        };
        for dep in index.statement_dependencies(stmt) {
            if dep != cur && pruned_stmts.contains_key(&dep) && visited.insert(dep.clone()) {
                queue.push(dep);
            }
        }
    }
    visited
}

trait HasToken {
    fn token(&self) -> jslex::Token;
}

impl HasToken for jslex::Token {
    #[inline]
    fn token(&self) -> jslex::Token {
        *self
    }
}

impl HasToken for MangleTok {
    #[inline]
    fn token(&self) -> jslex::Token {
        self.token
    }
}

#[derive(Default)]
struct DelimDepth {
    paren: usize,
    bracket: usize,
    brace: usize,
}

impl DelimDepth {
    #[inline]
    const fn is_zero(&self) -> bool {
        self.paren == 0 && self.bracket == 0 && self.brace == 0
    }

    fn step(&mut self, kind: TokenKind, text: &str) {
        match kind {
            TokenKind::TemplateHead => self.brace += 1,
            TokenKind::TemplateTail => self.brace = self.brace.saturating_sub(1),
            TokenKind::Punct => match text {
                "(" => self.paren += 1,
                ")" => self.paren = self.paren.saturating_sub(1),
                "[" => self.bracket += 1,
                "]" => self.bracket = self.bracket.saturating_sub(1),
                "{" => self.brace += 1,
                "}" => self.brace = self.brace.saturating_sub(1),
                _ => {}
            },
            _ => {}
        }
    }

    fn try_step(&mut self, kind: TokenKind, text: &str) -> bool {
        match kind {
            TokenKind::TemplateHead => self.brace += 1,
            TokenKind::TemplateTail => {
                if self.brace == 0 {
                    return false;
                }
                self.brace -= 1;
            }
            TokenKind::Punct => match text {
                "(" => self.paren += 1,
                ")" => {
                    if self.paren == 0 {
                        return false;
                    }
                    self.paren -= 1;
                }
                "[" => self.bracket += 1,
                "]" => {
                    if self.bracket == 0 {
                        return false;
                    }
                    self.bracket -= 1;
                }
                "{" => self.brace += 1,
                "}" => {
                    if self.brace == 0 {
                        return false;
                    }
                    self.brace -= 1;
                }
                _ => {}
            },
            _ => {}
        }
        true
    }
}

fn step_flat_depth(depth: &mut usize, kind: TokenKind, text: &str) {
    match kind {
        TokenKind::TemplateHead => *depth += 1,
        TokenKind::TemplateTail => *depth = depth.saturating_sub(1),
        TokenKind::Punct => match text {
            "(" | "[" | "{" => *depth += 1,
            ")" | "]" | "}" => *depth = depth.saturating_sub(1),
            _ => {}
        },
        _ => {}
    }
}

fn apply_span_edits<R: AsRef<str>>(
    source: &str,
    edits: impl IntoIterator<Item = (usize, usize, R)>,
) -> String {
    let mut out = String::with_capacity(source.len());
    let mut pos = 0usize;
    for (start, end, replacement) in edits {
        out.push_str(&source[pos..start]);
        out.push_str(replacement.as_ref());
        pos = end;
    }
    out.push_str(&source[pos..]);
    out
}

fn scan_non_trivia_tokens(source: &str) -> Vec<jslex::Token> {
    let mut tokens = Vec::with_capacity(source.len() / 6);
    jslex::for_each_non_trivia_token(source, |token, _| {
        tokens.push(token);
    });
    tokens
}

/// Collects top-level `let _has_* = false;` (or already-folded `const _has_* = false;`) capability
/// flags that are never reassigned, updated, or shadowed anywhere in `sources`.
fn collect_dead_false_flags<'a>(sources: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    let srcs: Vec<&'a str> = sources
        .into_iter()
        .filter(|src| src.contains("_has_"))
        .collect();
    if srcs.is_empty() {
        return BTreeSet::new();
    }

    let tokenized: Vec<(&'a str, Vec<MangleTok>)> = srcs
        .into_iter()
        .map(|src| (src, collect_mangle_tokens(src)))
        .collect();

    let mut candidates: BTreeSet<String> = BTreeSet::new();
    for (src, tokens) in &tokenized {
        for (idx, tok) in tokens.iter().enumerate() {
            if tok.brace_depth != 0
                || tok.enclosing_delim.is_some()
                || tok.token.kind != TokenKind::Ident
                || !matches!(tok.token.text(src), "let" | "const")
            {
                continue;
            }
            if is_false_flag_decl_at(src, tokens, idx) {
                candidates.insert(tokens[idx + 1].token.text(src).to_owned());
            }
        }
    }
    if candidates.is_empty() {
        return candidates;
    }

    let mut live: HashSet<String> = HashSet::new();
    for (src, tokens) in &tokenized {
        for (idx, tok) in tokens.iter().enumerate() {
            if tok.token.kind != TokenKind::Ident {
                continue;
            }
            let word = tok.token.text(src);
            if !candidates.contains(word) {
                continue;
            }
            let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(src));
            if matches!(prev, Some("." | "?.")) {
                continue;
            }
            if idx > 0
                && tokens[idx - 1].brace_depth == 0
                && tokens[idx - 1].enclosing_delim.is_none()
                && matches!(prev, Some("let" | "const"))
                && is_false_flag_decl_at(src, tokens, idx - 1)
            {
                continue;
            }
            let is_shadow = matches!(prev, Some("let" | "const" | "var" | "function"));
            let prev_is_update = matches!(prev, Some("++" | "--"));
            let next_is_assign = tokens.get(idx + 1).is_some_and(|n| {
                n.token.kind == TokenKind::Punct && is_assign_or_update_punct(n.token.text(src))
            });
            if is_shadow || prev_is_update || next_is_assign {
                live.insert(word.to_owned());
            }
        }
    }
    for flag in live {
        candidates.remove(&flag);
    }
    candidates
}

fn is_false_flag_decl_at(source: &str, tokens: &[MangleTok], kw_idx: usize) -> bool {
    kw_idx + 4 < tokens.len()
        && tokens[kw_idx + 1].token.kind == TokenKind::Ident
        && tokens[kw_idx + 1].token.text(source).starts_with("_has_")
        && tokens[kw_idx + 2].token.kind == TokenKind::Punct
        && tokens[kw_idx + 2].token.text(source) == "="
        && tokens[kw_idx + 3].token.kind == TokenKind::Ident
        && tokens[kw_idx + 3].token.text(source) == "false"
        && tokens[kw_idx + 4].token.kind == TokenKind::Punct
        && tokens[kw_idx + 4].token.text(source) == ";"
}

/// Rewrites top-level `let <flag> = false;` declarations for dead capability flags to
/// `const <flag> = false;`.
fn rewrite_false_flag_decls_to_const(source: &str, false_flags: &BTreeSet<String>) -> String {
    if false_flags.is_empty() || !source.contains("_has_") {
        return source.to_owned();
    }
    let tokens = collect_mangle_tokens(source);
    let mut edits: Vec<(usize, usize)> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.brace_depth == 0
            && tok.enclosing_delim.is_none()
            && tok.token.kind == TokenKind::Ident
            && tok.token.text(source) == "let"
            && is_false_flag_decl_at(source, &tokens, idx)
            && false_flags.contains(tokens[idx + 1].token.text(source))
        {
            edits.push((tok.token.start, tok.token.end));
        }
    }
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits.into_iter().map(|(s, e)| (s, e, "const")))
}

/// Rewrites every top-level (`brace_depth == 0`, outside parenthesized `for (...)` headers)
/// `let` declaration in a lexical shim body to `var` so zero top-level lexical TDZ checks remain.
fn rewrite_top_level_let_to_var(source: &str) -> String {
    if !source.contains("let") {
        return source.to_owned();
    }
    let tokens = collect_mangle_tokens(source);
    let mut edits: Vec<(usize, usize)> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.brace_depth != 0
            || tok.enclosing_delim.is_some()
            || tok.token.kind != TokenKind::Ident
            || tok.token.text(source) != "let"
        {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(source));
        if matches!(
            prev,
            Some("." | "?." | "=" | "(" | "," | ":" | "?" | "return" | "throw")
        ) {
            continue;
        }
        let next_is_binding = tokens.get(idx + 1).is_some_and(|n| {
            n.token.kind == TokenKind::Ident
                || (n.token.kind == TokenKind::Punct && matches!(n.token.text(source), "[" | "{"))
        });
        if next_is_binding {
            edits.push((tok.token.start, tok.token.end));
        }
    }
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits.into_iter().map(|(s, e)| (s, e, "var")))
}

/// Prunes statically dead branches and expressions for runtime feature tables that are provably
/// `null` (`elided`) and capability flags that are provably `false` (`false_flags`).
fn prune_elided_branches(
    stmt: &str,
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
) -> String {
    let mut cur = stmt.to_owned();
    for _ in 0..16 {
        let tokens = scan_non_trivia_tokens(&cur);
        let edits = collect_pruned_branch_edits(&cur, &tokens, elided, false_flags);
        if edits.is_empty() {
            break;
        }
        cur = apply_span_edits(&cur, edits);
    }
    cur
}

fn collect_pruned_branch_edits(
    source: &str,
    tokens: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
) -> Vec<(usize, usize, String)> {
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut last_edit_end = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].kind == TokenKind::Ident
            && tokens[i].text(source) == "if"
            && i + 1 < tokens.len()
            && tokens[i + 1].text(source) == "("
        {
            // If an earlier dead `else if` on this pass just consumed the `else` immediately
            // preceding this `if`, defer pruning this `if` to the next fixpoint pass so it sees
            // the surviving leading `else` cleanly instead of leaving a dangling `else`.
            let preceded_by_consumed_else = i > 0
                && tokens[i - 1].start < last_edit_end
                && tokens[i - 1].kind == TokenKind::Ident
                && tokens[i - 1].text(source) == "else";
            if preceded_by_consumed_else {
                i += 1;
                continue;
            }
            if let Some(close_paren) = find_matching_delim(source, tokens, i + 1, "(", ")") {
                let cond_slice = &tokens[i + 2..close_paren];
                if cond_is_provably_false(source, cond_slice, elided, false_flags) {
                    if let Some(body_end) = find_if_then_end(source, tokens, close_paren + 1) {
                        let prev_is_else = i > 0
                            && tokens[i - 1].start >= last_edit_end
                            && tokens[i - 1].kind == TokenKind::Ident
                            && tokens[i - 1].text(source) == "else";
                        let next_is_else = body_end + 1 < tokens.len()
                            && tokens[body_end + 1].kind == TokenKind::Ident
                            && tokens[body_end + 1].text(source) == "else";

                        if next_is_else {
                            let rep = if prev_is_else { " " } else { "" };
                            let end = tokens[body_end + 1].end;
                            edits.push((tokens[i].start, end, rep.to_owned()));
                            last_edit_end = end;
                            i = body_end + 2;
                        } else if prev_is_else {
                            let end = tokens[body_end].end;
                            edits.push((tokens[i - 1].start, end, String::new()));
                            last_edit_end = end;
                            i = body_end + 1;
                        } else {
                            let needs_semi =
                                i > 0 && matches!(tokens[i - 1].text(source), ")" | "do" | ":");
                            let rep = if needs_semi { ";" } else { "" };
                            let end = tokens[body_end].end;
                            edits.push((tokens[i].start, end, rep.to_owned()));
                            last_edit_end = end;
                            i = body_end + 1;
                        }
                        continue;
                    }
                } else if cond_is_provably_true(source, cond_slice, elided, false_flags)
                    && i > 0
                    && matches!(tokens[i - 1].text(source), "{" | ";" | "}")
                {
                    // Always-true early return `if (<provably_true>) return <expr>;` directly
                    // inside a `{ ... }` block makes trailing non-hoisted statements dead.
                    if close_paren + 1 < tokens.len()
                        && tokens[close_paren + 1].kind == TokenKind::Ident
                        && tokens[close_paren + 1].text(source) == "return"
                    {
                        if let Some(stmt_end) = find_if_then_end(source, tokens, close_paren + 1) {
                            let next_is_else = stmt_end + 1 < tokens.len()
                                && tokens[stmt_end + 1].kind == TokenKind::Ident
                                && tokens[stmt_end + 1].text(source) == "else";
                            if !next_is_else {
                                if let Some(enclosing_close) =
                                    find_enclosing_block_close(source, tokens, stmt_end + 1)
                                {
                                    if !block_tail_has_label_or_hoisting(
                                        source,
                                        &tokens[stmt_end + 1..enclosing_close],
                                    ) {
                                        let ret_stmt = source
                                            [tokens[close_paren + 1].start..tokens[stmt_end].end]
                                            .to_owned();
                                        let end = tokens[enclosing_close].start;
                                        edits.push((tokens[i].start, end, ret_stmt));
                                        last_edit_end = end;
                                        i = enclosing_close;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fold `!(<provably_false>)` -> `true` (drops references in dead `&&` tails such as
        // `!(_has_boxed && globalThis.__rt._boxed.has(db))`).
        if tokens[i].kind == TokenKind::Punct
            && tokens[i].text(source) == "!"
            && i + 1 < tokens.len()
            && tokens[i + 1].kind == TokenKind::Punct
            && tokens[i + 1].text(source) == "("
        {
            if let Some(close_paren) = find_matching_delim(source, tokens, i + 1, "(", ")") {
                let followed_by_postfix = tokens.get(close_paren + 1).is_some_and(|n| {
                    matches!(n.kind, TokenKind::TemplateNoSub | TokenKind::TemplateHead)
                        || (n.kind == TokenKind::Punct
                            && matches!(n.text(source), "." | "?." | "[" | "("))
                });
                if !followed_by_postfix
                    && cond_is_provably_false(
                        source,
                        &tokens[i + 2..close_paren],
                        elided,
                        false_flags,
                    )
                {
                    let needs_space =
                        i > 0 && matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
                    let rep = if needs_space { " true" } else { "true" };
                    let end = tokens[close_paren].end;
                    edits.push((tokens[i].start, end, rep.to_owned()));
                    last_edit_end = end;
                    i = close_paren + 1;
                    continue;
                }
            }
        }

        // Fold `return <provably_boolean_false>;` -> `return false;`.
        if tokens[i].kind == TokenKind::Ident
            && tokens[i].text(source) == "return"
            && (i == 0 || !matches!(tokens[i - 1].text(source), "." | "?."))
            && i + 1 < tokens.len()
            && !jslex::contains_line_terminator(&source[tokens[i].end..tokens[i + 1].start])
        {
            if let Some(semi) = find_if_then_end(source, tokens, i + 1) {
                if semi > i + 1
                    && tokens[semi].kind == TokenKind::Punct
                    && tokens[semi].text(source) == ";"
                    && cond_is_provably_boolean_false(
                        source,
                        &tokens[i + 1..semi],
                        elided,
                        false_flags,
                    )
                {
                    let end = tokens[semi].start;
                    edits.push((tokens[i + 1].start, end, "false".to_owned()));
                    last_edit_end = end;
                    i = semi + 1;
                    continue;
                }
            }
        }

        if i > 0
            && matches!(
                tokens[i - 1].text(source),
                "=" | "(" | "," | ":" | "?" | "return" | "=>"
            )
        {
            if let Some(q_idx) = find_top_level_question(source, tokens, i) {
                if cond_is_provably_false(source, &tokens[i..q_idx], elided, false_flags) {
                    if let Some(colon_idx) = find_matching_ternary_colon(source, tokens, q_idx + 1)
                    {
                        let end = tokens[colon_idx].end;
                        edits.push((tokens[i].start, end, " ".to_owned()));
                        last_edit_end = end;
                        i = colon_idx + 1;
                        continue;
                    }
                }
            }
        }

        // Fold parenthesized `(<provably_boolean_false>)` -> `false` (e.g. `p.$pv !== undefined ||
        // (_has_prefix_views && globalThis.__rt._prefix_of.has(p.$b))`).
        if tokens[i].kind == TokenKind::Punct
            && tokens[i].text(source) == "("
            && i > 0
            && matches!(
                tokens[i - 1].text(source),
                "||" | "&&" | "??" | "?" | ":" | "=" | "," | "(" | "return" | "=>"
            )
        {
            if let Some(close_paren) = find_matching_delim(source, tokens, i, "(", ")") {
                let followed_by_postfix = tokens.get(close_paren + 1).is_some_and(|n| {
                    matches!(n.kind, TokenKind::TemplateNoSub | TokenKind::TemplateHead)
                        || (n.kind == TokenKind::Punct
                            && matches!(n.text(source), "." | "?." | "[" | "(" | "=>"))
                });
                if !followed_by_postfix
                    && cond_is_provably_boolean_false(
                        source,
                        &tokens[i + 1..close_paren],
                        elided,
                        false_flags,
                    )
                {
                    let needs_space =
                        matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
                    let rep = if needs_space { " false" } else { "false" };
                    let end = tokens[close_paren].end;
                    edits.push((tokens[i].start, end, rep.to_owned()));
                    last_edit_end = end;
                    i = close_paren + 1;
                    continue;
                }
            }
        }

        i += 1;
    }
    edits
}

fn find_enclosing_block_close(
    source: &str,
    tokens: &[jslex::Token],
    start: usize,
) -> Option<usize> {
    let mut brace_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        match tok.kind {
            TokenKind::TemplateHead => brace_depth += 1,
            TokenKind::TemplateTail => brace_depth = brace_depth.saturating_sub(1),
            TokenKind::Punct => match tok.text(source) {
                "{" => brace_depth += 1,
                "}" => {
                    if brace_depth == 0 {
                        return Some(idx);
                    }
                    brace_depth -= 1;
                }
                _ => {}
            },
            _ => {}
        }
    }
    None
}

fn block_tail_has_label_or_hoisting(source: &str, tail: &[jslex::Token]) -> bool {
    let mut brace_depth = 0usize;
    for tok in tail {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct {
            match text {
                "{" => brace_depth += 1,
                "}" => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            }
            continue;
        }
        if brace_depth == 0
            && tok.kind == TokenKind::Ident
            && matches!(text, "case" | "default" | "var" | "function")
        {
            return true;
        }
    }
    false
}

fn strip_enclosing_parens<'a>(source: &str, mut slice: &'a [jslex::Token]) -> &'a [jslex::Token] {
    while slice.len() >= 2
        && slice[0].text(source) == "("
        && slice[slice.len() - 1].text(source) == ")"
    {
        if find_matching_delim(source, slice, 0, "(", ")") == Some(slice.len() - 1) {
            slice = &slice[1..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

fn match_elided_null_cmp(
    source: &str,
    slice: &[jslex::Token],
    op: &str,
    elided: &BTreeSet<&str>,
) -> bool {
    let ident_idx = if slice.len() == 7
        && slice[0].text(source) == "globalThis"
        && slice[1].text(source) == "."
        && slice[2].text(source) == "__rt"
        && slice[3].text(source) == "."
    {
        4
    } else if slice.len() == 5 && slice[0].text(source) == "__rt" && slice[1].text(source) == "." {
        2
    } else {
        return false;
    };
    slice[ident_idx].kind == TokenKind::Ident
        && slice[ident_idx + 1].text(source) == op
        && slice[ident_idx + 2].text(source) == "null"
        && elided.contains(slice[ident_idx].text(source))
}

fn cond_is_provably_true(
    source: &str,
    conj: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    if !slice.is_empty()
        && slice[0].kind == TokenKind::Punct
        && slice[0].text(source) == "!"
        && is_false_flag_ident(source, &slice[1..], false_flags)
    {
        return true;
    }
    match_elided_null_cmp(source, slice, "===", elided)
}

fn find_matching_delim<T: HasToken>(
    source: &str,
    tokens: &[T],
    open_idx: usize,
    open: &str,
    close: &str,
) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, item) in tokens.iter().enumerate().skip(open_idx) {
        let tok = item.token();
        if tok.kind != TokenKind::Punct {
            continue;
        }
        let text = tok.text(source);
        if text == open {
            depth += 1;
        } else if text == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn find_if_then_end(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    if start >= tokens.len() {
        return None;
    }
    if tokens[start].kind == TokenKind::Punct && tokens[start].text(source) == "{" {
        return find_matching_delim(source, tokens, start, "{", "}");
    }
    let mut depth = DelimDepth::default();
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() {
            if tok.kind == TokenKind::Punct && text == ";" {
                return Some(idx);
            }
            if tok.kind == TokenKind::Ident
                && matches!(text, "if" | "for" | "while" | "switch" | "try" | "else")
            {
                return None;
            }
            if tok.kind == TokenKind::Punct && text == "}" {
                return None;
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn find_top_level_question(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    let mut depth = DelimDepth::default();
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "?" {
                return Some(idx);
            }
            if matches!(text, ";" | "," | ")" | "]" | "}" | ":" | "=" | "=>") {
                return None;
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn find_matching_ternary_colon(
    source: &str,
    tokens: &[jslex::Token],
    start: usize,
) -> Option<usize> {
    let mut depth = DelimDepth::default();
    let mut ternary_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "?" {
                ternary_depth += 1;
                continue;
            }
            if text == ":" {
                if ternary_depth == 0 {
                    return Some(idx);
                }
                ternary_depth -= 1;
                continue;
            }
            if matches!(text, ";" | ")" | "]" | "}") {
                return None;
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn cond_is_provably_false(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
) -> bool {
    cond_is_provably_false_inner(source, cond, elided, false_flags, false)
}

/// Like [`cond_is_provably_false`], but additionally guarantees the JS expression evaluates to
/// the exact boolean value `false` (never a non-boolean falsy value like `0`/`null`/`undefined`),
/// making it safe to fold in value positions (`return <expr>;`, `(<expr>)`).
fn cond_is_provably_boolean_false(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
) -> bool {
    cond_is_provably_false_inner(source, cond, elided, false_flags, true)
}

fn cond_is_provably_false_inner(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    require_boolean_result: bool,
) -> bool {
    let cond = strip_enclosing_parens(source, cond);
    if cond.is_empty() {
        return false;
    }
    let mut depth = DelimDepth::default();
    let mut splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "&&" {
                splits.push(idx);
            } else if matches!(text, "||" | "??" | "?" | ":" | "," | ";")
                || (is_assign_or_update_punct(text) && !matches!(text, "++" | "--"))
            {
                return false;
            }
        }
        depth.step(tok.kind, text);
    }

    let mut start = 0usize;
    let mut end_indices = splits;
    end_indices.push(cond.len());
    for end in end_indices {
        let conj = &cond[start..end];
        start = end + 1;
        if is_false_flag_ident(source, conj, false_flags)
            || is_elided_not_null_check(source, conj, elided)
        {
            return true;
        }
        if !conjunct_is_side_effect_free(source, conj) {
            return false;
        }
        if require_boolean_result && !conjunct_is_boolean_valued(source, conj) {
            return false;
        }
    }
    false
}

/// Conservatively checks whether a side-effect-free conjunct is guaranteed to evaluate to a JS
/// `boolean` (comparison, `!expr`, or boolean literal) so short-circuiting `lhs && false` cannot
/// return a non-boolean falsy value (`0`, `""`, `null`, `undefined`).
fn conjunct_is_boolean_valued(source: &str, conj: &[jslex::Token]) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    if slice.is_empty() {
        return false;
    }
    if slice.len() == 1
        && slice[0].kind == TokenKind::Ident
        && matches!(slice[0].text(source), "true" | "false")
    {
        return true;
    }
    if slice[0].kind == TokenKind::Punct && slice[0].text(source) == "!" {
        return true;
    }
    let mut depth = DelimDepth::default();
    for tok in slice {
        let text = tok.text(source);
        if depth.is_zero() {
            if tok.kind == TokenKind::Punct
                && matches!(text, "===" | "!==" | "==" | "!=" | "<" | "<=" | ">" | ">=")
            {
                return true;
            }
            if tok.kind == TokenKind::Ident && matches!(text, "instanceof" | "in") {
                return true;
            }
        }
        depth.step(tok.kind, text);
    }
    false
}

fn is_false_flag_ident(
    source: &str,
    conj: &[jslex::Token],
    false_flags: &BTreeSet<String>,
) -> bool {
    if false_flags.is_empty() {
        return false;
    }
    let slice = strip_enclosing_parens(source, conj);
    slice.len() == 1
        && slice[0].kind == TokenKind::Ident
        && false_flags.contains(slice[0].text(source))
}

fn is_elided_not_null_check(source: &str, conj: &[jslex::Token], elided: &BTreeSet<&str>) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    match_elided_null_cmp(source, slice, "!==", elided)
}

fn conjunct_is_side_effect_free(source: &str, conj: &[jslex::Token]) -> bool {
    if conj.is_empty() {
        return false;
    }
    for tok in conj {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct
            && (matches!(text, "(" | "=>") || is_assign_or_update_punct(text))
        {
            return false;
        }
        if tok.kind == TokenKind::Ident && matches!(text, "new" | "delete" | "await" | "yield") {
            return false;
        }
    }
    true
}

enum PreparedMember {
    Direct(String),
    Assignment { name: String, rhs: String },
    Verbatim(String),
}

fn render_shim(
    index: &ShimIndex,
    names: &[String],
    needed: &BTreeSet<String>,
    direct: &BTreeSet<String>,
    mode: ShimMode,
    pruned_stmts: Option<&BTreeMap<String, String>>,
) -> String {
    match mode {
        ShimMode::Script => render_script_shim(index, names),
        ShimMode::Lexical(format) => {
            render_lexical_shim(index, names, needed, direct, format, pruned_stmts)
        }
    }
}

fn render_script_shim(index: &ShimIndex, names: &[String]) -> String {
    let mut lines = Vec::with_capacity(names.len() + 3);
    lines.push("// The subset of runtime/shim.js this program reaches. Generated; do not edit.");
    lines.push("globalThis.__rt = globalThis.__rt || {};");
    for name in names {
        lines.push(index.members[name].as_str());
    }
    lines.push("");
    lines.join("\n")
}

fn render_lexical_shim(
    index: &ShimIndex,
    names: &[String],
    needed: &BTreeSet<String>,
    direct: &BTreeSet<String>,
    format: LexicalFormat,
    pruned_stmts: Option<&BTreeMap<String, String>>,
) -> String {
    let plan = ElisionPlan::from_needed(needed);
    let empty_false_flags = BTreeSet::new();
    let mut prepared = Vec::with_capacity(names.len());
    for name in names {
        let entry = if let Some(elided) = plan.replacement(name) {
            PreparedMember::Direct(elided.to_lexical_stmt(name))
        } else {
            let stmt = if let Some(map) = pruned_stmts {
                map.get(name).cloned().unwrap_or_else(|| {
                    prepare_member_stmt(index, name, &plan, &empty_false_flags, true)
                })
            } else {
                prepare_member_stmt(index, name, &plan, &empty_false_flags, false)
            };
            if let Some((decl_name, rhs)) = split_leading_assignment(&stmt) {
                PreparedMember::Assignment {
                    name: decl_name.to_owned(),
                    rhs: rewrite_rt_refs(rhs),
                }
            } else {
                PreparedMember::Verbatim(rewrite_rt_refs(&stmt))
            }
        };
        prepared.push(entry);
    }

    let mut reassigned: HashSet<String> = HashSet::new();
    for entry in &prepared {
        match entry {
            PreparedMember::Direct(src) | PreparedMember::Verbatim(src) => {
                collect_reassigned_rt_bindings(src, &mut reassigned);
            }
            PreparedMember::Assignment { rhs, .. } => {
                collect_reassigned_rt_bindings(rhs, &mut reassigned);
            }
        }
    }

    let mut statements = Vec::with_capacity(prepared.len());
    for entry in prepared {
        let rendered = match entry {
            PreparedMember::Direct(src) | PreparedMember::Verbatim(src) => src,
            PreparedMember::Assignment { name, rhs } => {
                if reassigned.contains(&name) {
                    format!("var $rt_{name} ={rhs}")
                } else if let Some(func_decl) = try_arrow_to_function(&name, &rhs) {
                    func_decl
                } else {
                    format!("const $rt_{name} ={rhs}")
                }
            }
        };
        statements.push(rendered);
    }

    let raw_body = statements.join("\n");
    let folded_body = if pruned_stmts.is_none() {
        let false_flags = collect_dead_false_flags(std::iter::once(raw_body.as_str()));
        if false_flags.is_empty() {
            raw_body
        } else {
            let empty_nulls = BTreeSet::new();
            let pruned = prune_elided_branches(&raw_body, &empty_nulls, &false_flags);
            rewrite_false_flag_decls_to_const(&pruned, &false_flags)
        }
    } else {
        raw_body
    };
    let var_body = rewrite_top_level_let_to_var(&folded_body);
    let (body, has_err_helper) = dedup_err_prefix(&var_body);

    let mut output = Vec::new();
    if format == LexicalFormat::EsmModule {
        output.push(
            "// The subset of runtime/shim.js this program reaches. Generated; do not edit."
                .to_owned(),
        );
    }
    if has_err_helper {
        output.push(
            "function $rt_err(m) { return new Error(\"rustc_codegen_js: \" + m); }".to_owned(),
        );
    }
    if !body.is_empty() {
        output.push(body);
    }

    match format {
        LexicalFormat::EsmModule => {
            if names.is_empty() {
                output.push("export {};".to_owned());
            } else {
                let exports: Vec<String> = names
                    .iter()
                    .map(|name| format!("  $rt_{name} as {name},"))
                    .collect();
                output.push(format!("export {{\n{}\n}};", exports.join("\n")));
            }
            output.push(String::new());
        }
        LexicalFormat::InlineNamespace => {
            let bindings: Vec<String> = names
                .iter()
                .filter(|name| direct.contains(*name))
                .map(|name| format!("{name}: $rt_{name}"))
                .collect();
            output.push(format!("const __rt = {{ {} }};", bindings.join(", ")));
            output.push(String::new());
        }
        LexicalFormat::InlineDirect => {
            output.push(String::new());
        }
    }

    output.join("\n")
}

/// Splits a leading `globalThis.__rt.<ident>\s*=<rhs>` into `(<ident>, <rhs>)`.
fn split_leading_assignment(stmt: &str) -> Option<(&str, &str)> {
    let rest = stmt.strip_prefix("globalThis.__rt.")?;
    let id_len = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(rest.len());
    let name = &rest[..id_len];
    if !jslex::is_ascii_ident(name) {
        return None;
    }
    let rhs = rest[id_len..]
        .trim_start_matches(|c: char| c.is_ascii_whitespace())
        .strip_prefix('=')?;
    Some((name, rhs))
}

fn is_assign_or_update_punct(punct: &str) -> bool {
    matches!(
        punct,
        "=" | "+="
            | "-="
            | "*="
            | "/="
            | "%="
            | "**="
            | "|="
            | "&="
            | "^="
            | "<<="
            | ">>="
            | ">>>="
            | "&&="
            | "||="
            | "??="
            | "++"
            | "--"
    )
}

/// Records every `<name>` whose `$rt_<name>` binding is reassigned or updated (`=`, compound
/// assignment, prefix/postfix `++`/`--`) anywhere in `source`.
fn collect_reassigned_rt_bindings(source: &str, reassigned: &mut HashSet<String>) {
    if !source.contains("$rt_") {
        return;
    }
    let tokens = scan_non_trivia_tokens(source);
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokenKind::Ident {
            continue;
        }
        let Some(member) = tok.text(source).strip_prefix("$rt_") else {
            continue;
        };
        if member.is_empty() {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| tokens[i]);
        if prev.is_some_and(|p| {
            (p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?."))
                || (p.kind == TokenKind::Ident
                    && matches!(p.text(source), "let" | "const" | "var" | "function"))
        }) {
            continue;
        }
        let prev_is_update = prev
            .is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "++" | "--"));
        let next_is_assign = tokens.get(idx + 1).is_some_and(|n| {
            n.kind == TokenKind::Punct && is_assign_or_update_punct(n.text(source))
        });
        if prev_is_update || next_is_assign {
            reassigned.insert(member.to_owned());
        }
    }
}

/// Converts a top-level arrow function RHS (`(params) => { ... }`, `param => { ... }`,
/// `(params) => expr`, or `param => expr`) into a hoisted `function $rt_<name>(<params>) { ... }`
/// declaration, preserving any trailing helper statements in the same member group.
///
/// Returns `None` if the RHS is not a plain top-level arrow function (e.g. an IIFE, `async` arrow,
/// or value expression) or if the arrow references `this`, `arguments`, `super`, or `new.target`.
fn try_arrow_to_function(name: &str, rhs: &str) -> Option<String> {
    let tokens = scan_non_trivia_tokens(rhs);
    if tokens.len() < 3 {
        return None;
    }

    let (params, arrow_idx) = if tokens[0].kind == TokenKind::Punct && tokens[0].text(rhs) == "(" {
        let close_paren = find_matching_delim(rhs, &tokens, 0, "(", ")")?;
        let arrow = close_paren + 1;
        if arrow + 1 >= tokens.len()
            || tokens[arrow].kind != TokenKind::Punct
            || tokens[arrow].text(rhs) != "=>"
        {
            return None;
        }
        (
            rhs[tokens[0].start..tokens[close_paren].end].to_owned(),
            arrow,
        )
    } else if tokens[0].kind == TokenKind::Ident
        && tokens[1].kind == TokenKind::Punct
        && tokens[1].text(rhs) == "=>"
    {
        (format!("({})", tokens[0].text(rhs)), 1)
    } else {
        return None;
    };

    let body_start = arrow_idx + 1;
    if tokens[body_start].kind == TokenKind::Punct && tokens[body_start].text(rhs) == "{" {
        let close_brace = find_matching_delim(rhs, &tokens, body_start, "{", "}")?;
        let trailing = if close_brace + 1 == tokens.len() {
            &rhs[tokens[close_brace].end..]
        } else if tokens[close_brace + 1].kind == TokenKind::Punct
            && tokens[close_brace + 1].text(rhs) == ";"
        {
            &rhs[tokens[close_brace + 1].end..]
        } else {
            return None;
        };
        if contains_lexical_arrow_only_ident(rhs, &tokens[..=close_brace]) {
            return None;
        }
        let body = &rhs[tokens[body_start].start..tokens[close_brace].end];
        return Some(format!("function $rt_{name}{params} {body}{trailing}"));
    }

    let mut depth = DelimDepth::default();
    let mut semi_idx = None;
    for (idx, tok) in tokens.iter().enumerate().skip(body_start) {
        let text = tok.text(rhs);
        if depth.is_zero() {
            if tok.kind == TokenKind::Punct {
                match text {
                    ";" => {
                        semi_idx = Some(idx);
                        break;
                    }
                    "," => return None,
                    _ => {}
                }
            } else if tok.kind == TokenKind::Ident {
                let prev_is_dot = idx > body_start
                    && tokens[idx - 1].kind == TokenKind::Punct
                    && matches!(tokens[idx - 1].text(rhs), "." | "?.");
                if !prev_is_dot
                    && matches!(
                        text,
                        "const"
                            | "let"
                            | "var"
                            | "function"
                            | "class"
                            | "do"
                            | "with"
                            | "debugger"
                            | "if"
                            | "for"
                            | "while"
                            | "switch"
                            | "try"
                            | "return"
                            | "throw"
                    )
                {
                    return None;
                }
            }
        }
        if !depth.try_step(tok.kind, text) {
            return None;
        }
    }
    if !depth.is_zero() {
        return None;
    }

    let (expr_end_idx, trailing) = match semi_idx {
        Some(semi) if semi > body_start => (semi - 1, &rhs[tokens[semi].end..]),
        Some(_) => return None,
        None => (tokens.len() - 1, ""),
    };
    if contains_lexical_arrow_only_ident(rhs, &tokens[..=expr_end_idx]) {
        return None;
    }
    let expr = &rhs[tokens[body_start].start..tokens[expr_end_idx].end];
    Some(format!(
        "function $rt_{name}{params} {{ return {expr}; }}{trailing}"
    ))
}

fn contains_lexical_arrow_only_ident(source: &str, tokens: &[jslex::Token]) -> bool {
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokenKind::Ident {
            continue;
        }
        let word = tok.text(source);
        if word == "target"
            && idx >= 2
            && tokens[idx - 1].kind == TokenKind::Punct
            && tokens[idx - 1].text(source) == "."
            && tokens[idx - 2].kind == TokenKind::Ident
            && tokens[idx - 2].text(source) == "new"
        {
            return true;
        }
        if !matches!(word, "this" | "arguments" | "super") {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| tokens[i]);
        let prev_is_dot = prev
            .is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?."));
        let next = tokens.get(idx + 1);
        let is_obj_key = prev
            .is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "{" | ","))
            && next.is_some_and(|n| n.kind == TokenKind::Punct && n.text(source) == ":");
        if !prev_is_dot && !is_obj_key {
            return true;
        }
    }
    false
}

/// Rewrites `(globalThis.)?__rt.<ident>` references outside string literals, static template text,
/// comments, and regular expression literals to `$rt_<ident>`, ignoring references embedded in a
/// larger identifier or property chain.
fn rewrite_rt_refs(source: &str) -> String {
    #[derive(Clone, Copy)]
    enum RtMatch {
        None,
        Dot,
        GlobalThis(usize),
        GlobalThisDot(usize),
        Rt(usize),
        RtDot(usize),
    }

    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    let mut state = RtMatch::None;

    jslex::for_each_non_trivia_token(source, |tok, text| match tok.kind {
        TokenKind::Ident => match state {
            RtMatch::RtDot(span_start) => {
                if jslex::is_ascii_ident(text) {
                    out.push_str(&source[cursor..span_start]);
                    out.push_str("$rt_");
                    out.push_str(text);
                    cursor = tok.end;
                }
                state = RtMatch::None;
            }
            RtMatch::GlobalThisDot(span_start) if text == "__rt" => {
                state = RtMatch::Rt(span_start);
            }
            RtMatch::Dot | RtMatch::GlobalThisDot(_) => {
                state = RtMatch::None;
            }
            RtMatch::None | RtMatch::GlobalThis(_) | RtMatch::Rt(_) => {
                state = match text {
                    "globalThis" => RtMatch::GlobalThis(tok.start),
                    "__rt" => RtMatch::Rt(tok.start),
                    _ => RtMatch::None,
                };
            }
        },
        TokenKind::Punct if text == "." => {
            state = match state {
                RtMatch::GlobalThis(start) => RtMatch::GlobalThisDot(start),
                RtMatch::Rt(start) => RtMatch::RtDot(start),
                _ => RtMatch::Dot,
            };
        }
        TokenKind::Punct if text == "?." => {
            state = RtMatch::Dot;
        }
        _ => {
            state = RtMatch::None;
        }
    });

    out.push_str(&source[cursor..]);
    out
}

/// Factors repeated `new Error(<ws>"rustc_codegen_js: ...)` prefixes into `$rt_err(<ws>"...)`
/// when at least two sites appear in `body`.
fn dedup_err_prefix(body: &str) -> (String, bool) {
    const NEEDLE: &str = "new Error(";
    const PREFIX: &str = "\"rustc_codegen_js: ";
    let mut matches = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = body[cursor..].find(NEEDLE) {
        let start = cursor + rel;
        let after_open = start + NEEDLE.len();
        let ws_len = body[after_open..]
            .bytes()
            .take_while(u8::is_ascii_whitespace)
            .count();
        let after_ws = after_open + ws_len;
        if body[after_ws..].starts_with(PREFIX) {
            let end = after_ws + PREFIX.len();
            matches.push((start, after_open, after_ws, end));
            cursor = end;
        } else {
            cursor = after_open;
        }
    }
    if matches.len() < 2 {
        return (body.to_owned(), false);
    }
    let mut out = String::with_capacity(body.len());
    let mut last = 0;
    for (start, after_open, after_ws, end) in matches {
        out.push_str(&body[last..start]);
        out.push_str("$rt_err(");
        out.push_str(&body[after_open..after_ws]);
        out.push('"');
        last = end;
    }
    out.push_str(&body[last..]);
    (out, true)
}

/// Removes `_put`'s `_boxes` registration branch when `_boxes` is elided.
///
/// Mirrors `scripts/minimal-shim.mjs`'s `_put` elision regex.
fn strip_put_boxes_block(stmt: &str) -> String {
    let Some((start, end)) = find_put_boxes_block(stmt) else {
        return stmt.to_owned();
    };
    let mut out = String::with_capacity(stmt.len() - (end - start));
    out.push_str(&stmt[..start]);
    out.push_str(&stmt[end..]);
    out
}

fn find_put_boxes_block(stmt: &str) -> Option<(usize, usize)> {
    let bytes = stmt.as_bytes();
    let mut search = 0;
    while let Some(rel) = stmt[search..].find('\n') {
        let nl = search + rel;
        search = nl + 1;
        let match_start = if nl > 0 && bytes[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let mut p = nl + 1;
        let header_ok = consume_ws_token(stmt, &mut p, "if")
            && consume_ws_token(stmt, &mut p, "(")
            && consume_ws_token(stmt, &mut p, "value")
            && consume_ws_token(stmt, &mut p, "!==")
            && consume_ws_token(stmt, &mut p, "null")
            && consume_ws_token(stmt, &mut p, "&&")
            && consume_ws_token(stmt, &mut p, "typeof value")
            && consume_ws_token(stmt, &mut p, "===")
            && consume_ws_token(stmt, &mut p, "\"object\"")
            && consume_ws_token(stmt, &mut p, "&&");
        if !header_ok {
            continue;
        }
        let Some(has_rel) = stmt[p..].find("_boxes.has(value)") else {
            continue;
        };
        p += has_rel + "_boxes.has(value)".len();
        if !consume_ws_token(stmt, &mut p, ")") || !consume_ws_token(stmt, &mut p, "{") {
            continue;
        }
        let Some(set_rel) = stmt[p..].find("_boxes.set(") else {
            continue;
        };
        if stmt[p..p + set_rel].contains('}') {
            continue;
        }
        p += set_rel + "_boxes.set(".len();
        let Some(semi_rel) = stmt[p..].find(';') else {
            continue;
        };
        if semi_rel == 0 || bytes[p + semi_rel - 1] != b')' {
            continue;
        }
        p += semi_rel + 1;
        if !consume_ws_token(stmt, &mut p, "}") {
            continue;
        }
        return Some((match_start, p));
    }
    None
}

fn consume_ws_token(source: &str, cursor: &mut usize, token: &str) -> bool {
    let bytes = source.as_bytes();
    while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }
    if source[*cursor..].starts_with(token) {
        *cursor += token.len();
        true
    } else {
        false
    }
}

/// Minifies generated JavaScript runtime shim source by stripping comments and unnecessary
/// whitespace while preserving strings, template literals, regex literals, and ASI boundaries.
pub fn minify_shim_js(source: &str) -> String {
    let mut minifier = JsMinifier::new(source);
    minifier.run();
    minifier.finish()
}

/// Scope mode controlling how [`mangle_shim_js`] picks collision-free internal identifiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MangleScope {
    /// Standalone ES module (`shim.mjs`): isolated lexical scope allowing 1-2 character names and
    /// a module-local `void 0` alias for repeated `undefined` literals.
    Module,
    /// Inline prelude sharing top-level scope with the compiled program: uses `$_`-prefixed names
    /// that cannot collide with program-generated `$<base62>` top-level symbols or `__rt`.
    InlinePrelude,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DelimKind {
    Brace,
    ExportBrace,
    Paren,
    Bracket,
    TemplateExpr,
}

#[derive(Clone, Copy)]
struct MangleTok {
    token: jslex::Token,
    brace_depth: usize,
    enclosing_delim: Option<DelimKind>,
}

struct MangledShim {
    source: String,
    renames: HashMap<String, String>,
}

/// Mangles internal top-level runtime helper bindings (`$rt_*` and `_*`) in a lexical runtime
/// shim while preserving every exported name in `export { ... as <name> }`, every `__rt` property
/// key in `const __rt = { <name>: ... }`, and every string, template literal, regex, and property
/// access.
fn mangle_shim_js(source: &str, scope: MangleScope) -> String {
    mangle_shim_js_with_options(source, scope, None, None).source
}

fn mangle_shim_js_with_options(
    source: &str,
    scope: MangleScope,
    extra_forbidden: Option<&HashSet<String>>,
    direct_boost: Option<&BTreeSet<String>>,
) -> MangledShim {
    let mut mangled = mangle_shim_top_level(source, scope, extra_forbidden, direct_boost);
    mangled.source = mangle_shim_function_locals(&mangled.source);
    mangled
}

fn mangle_shim_top_level(
    source: &str,
    scope: MangleScope,
    extra_forbidden: Option<&HashSet<String>>,
    direct_boost: Option<&BTreeSet<String>>,
) -> MangledShim {
    let tokens = collect_mangle_tokens(source);
    if tokens.is_empty() {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    let mut all_idents: HashSet<&str> =
        HashSet::with_capacity(tokens.len() / 3 + extra_forbidden.map_or(0, HashSet::len));
    let mut declared_top: BTreeSet<&str> = BTreeSet::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let word = tok.token.text(source);
        all_idents.insert(word);

        if tok.brace_depth == 0
            && word != "__rt"
            && (word.starts_with("$rt_") || word.starts_with('_'))
            && idx > 0
            && tokens[idx - 1].token.kind == TokenKind::Ident
            && matches!(
                tokens[idx - 1].token.text(source),
                "let" | "const" | "var" | "function"
            )
        {
            declared_top.insert(word);
        }
    }

    if let Some(forb) = extra_forbidden {
        all_idents.extend(forb.iter().map(String::as_str));
    }

    if declared_top.is_empty() {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    // Count reference frequencies and exclude any candidate ever used as an object shorthand key.
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unsafe_candidates: HashSet<&str> = HashSet::new();
    let mut safe_undefined_positions: Vec<usize> = Vec::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let word = tok.token.text(source);
        let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(source));
        let next = tokens.get(idx + 1).map(|t| t.token.text(source));
        let prev_is_dot = matches!(prev, Some("." | "?."));
        let in_export_as =
            tok.enclosing_delim == Some(DelimKind::ExportBrace) && prev == Some("as");
        let in_brace = tok.enclosing_delim == Some(DelimKind::Brace);
        let is_obj_key = in_brace && matches!(prev, Some("{" | ",")) && next == Some(":");
        let is_obj_shorthand =
            in_brace && matches!(prev, Some("{" | ",")) && matches!(next, Some("," | "}"));

        if word == "undefined" && scope == MangleScope::Module {
            let safe_undef = !prev_is_dot
                && !in_export_as
                && !is_obj_key
                && !is_obj_shorthand
                && !matches!(
                    prev,
                    Some("let" | "const" | "var" | "function" | "class" | "as" | "get" | "set")
                )
                && next != Some("=");
            if safe_undef {
                safe_undefined_positions.push(idx);
            }
            continue;
        }

        if !declared_top.contains(word) {
            continue;
        }
        if prev_is_dot || in_export_as || is_obj_key {
            continue;
        }
        if is_obj_shorthand {
            unsafe_candidates.insert(word);
            continue;
        }
        *counts.entry(word).or_insert(0) += 1;
    }

    for bad in unsafe_candidates {
        counts.remove(bad);
    }

    // Direct members are referenced from the compiled program even when `const __rt = { ... }` is
    // omitted, so boost their frequency ranking so hot direct members keep 3-char `$_a` names.
    if let Some(direct) = direct_boost {
        for (&word, count) in &mut counts {
            if word
                .strip_prefix("$rt_")
                .is_some_and(|member| direct.contains(member))
            {
                *count += 2;
            }
        }
    }

    let alias_undefined = scope == MangleScope::Module && safe_undefined_positions.len() >= 4;
    if counts.is_empty() && !alias_undefined {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    let ranked = rank_by_savings(counts);

    let mut name_gen = ShortNameGen::new(scope, &all_idents);
    let undef_alias: Option<String> = if alias_undefined {
        Some(name_gen.next_name())
    } else {
        None
    };

    let mut rename_map: HashMap<&str, String> = HashMap::with_capacity(ranked.len());
    for (orig, _count) in ranked {
        let short = name_gen.next_name();
        let must_rename = extra_forbidden.is_some_and(|forb| forb.contains(orig));
        if short.len() < orig.len() || must_rename {
            rename_map.insert(orig, short);
        }
    }

    if rename_map.is_empty() && undef_alias.is_none() {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    let undef_set: HashSet<usize> = if undef_alias.is_some() {
        safe_undefined_positions.into_iter().collect()
    } else {
        HashSet::new()
    };

    let mut out = String::with_capacity(source.len());
    if let Some(alias) = &undef_alias {
        out.push_str("const ");
        out.push_str(alias);
        out.push_str("=void 0;\n");
    }

    let mut cursor = 0;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let replacement: Option<&str> = if undef_set.contains(&idx) {
            undef_alias.as_deref()
        } else {
            let word = tok.token.text(source);
            if let Some(mangled) = rename_map.get(word) {
                let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(source));
                let next = tokens.get(idx + 1).map(|t| t.token.text(source));
                let prev_is_dot = matches!(prev, Some("." | "?."));
                let in_export_as =
                    tok.enclosing_delim == Some(DelimKind::ExportBrace) && prev == Some("as");
                let is_obj_key = tok.enclosing_delim == Some(DelimKind::Brace)
                    && matches!(prev, Some("{" | ","))
                    && next == Some(":");
                if prev_is_dot || in_export_as || is_obj_key {
                    None
                } else {
                    Some(mangled.as_str())
                }
            } else {
                None
            }
        };

        if let Some(rep) = replacement {
            out.push_str(&source[cursor..tok.token.start]);
            out.push_str(rep);
            cursor = tok.token.end;
        }
    }
    out.push_str(&source[cursor..]);
    let renames = rename_map
        .into_iter()
        .map(|(orig, mangled)| (orig.to_owned(), mangled))
        .collect();
    MangledShim {
        source: out,
        renames,
    }
}

#[derive(Clone, Copy)]
struct TopFnSpan {
    name_idx: usize,
    params_start: usize,
    params_end: usize,
    body_start: usize,
    body_end: usize,
}

struct FnDelimInfo {
    pair_close: HashMap<usize, usize>,
    innermost_brace: Vec<Option<usize>>,
}

struct FnMangleCtx<'a> {
    source: &'a str,
    tokens: &'a [MangleTok],
    delim: &'a FnDelimInfo,
    span: TopFnSpan,
}

struct FnBindingState<'a> {
    bindings: HashMap<&'a str, Vec<(usize, usize)>>,
    unsafe_names: HashSet<&'a str>,
}

/// Scope-safe local variable & parameter mangler for top-level `function <name>(<params>) { <body> }`
/// declarations in a minified runtime shim.
///
/// Only renames a parameter or local `const`/`let`/`var`/`catch` binding when:
/// * the function contains no `eval`, `with`, `class`, or `arguments`;
/// * the binding is never used as an object shorthand property (`{ x }`), destructuring target,
///   statement label (`lbl:` / `break lbl`), or nested function name;
/// * every variable-position occurrence of the identifier inside the function falls strictly within
///   one of its local binding spans (ruling out outer/global references and param-default captures);
/// * the chosen short name collides with no identifier referenced anywhere inside the function and
///   is strictly shorter than the original name.
fn mangle_shim_function_locals(source: &str) -> String {
    let tokens = collect_mangle_tokens(source);
    let spans = find_top_level_functions(source, &tokens);
    if spans.is_empty() {
        return source.to_owned();
    }

    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for span in spans {
        collect_local_edits_for_fn(source, &tokens, span, &mut edits);
    }
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits)
}

fn find_top_level_functions(source: &str, tokens: &[MangleTok]) -> Vec<TopFnSpan> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i + 4 < tokens.len() {
        let tok = &tokens[i];
        if tok.brace_depth == 0
            && tok.enclosing_delim.is_none()
            && tok.token.kind == TokenKind::Ident
            && tok.token.text(source) == "function"
            && (i == 0 || !matches!(tokens[i - 1].token.text(source), "." | "?."))
            && tokens[i + 1].token.kind == TokenKind::Ident
            && tokens[i + 2].token.kind == TokenKind::Punct
            && tokens[i + 2].token.text(source) == "("
        {
            if let Some(params_end) = find_matching_delim(source, tokens, i + 2, "(", ")") {
                let body_start = params_end + 1;
                if body_start < tokens.len()
                    && tokens[body_start].token.kind == TokenKind::Punct
                    && tokens[body_start].token.text(source) == "{"
                {
                    if let Some(body_end) =
                        find_matching_delim(source, tokens, body_start, "{", "}")
                    {
                        spans.push(TopFnSpan {
                            name_idx: i + 1,
                            params_start: i + 2,
                            params_end,
                            body_start,
                            body_end,
                        });
                        i = body_end + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    spans
}

fn build_fn_delim_info(
    source: &str,
    tokens: &[MangleTok],
    start: usize,
    end: usize,
) -> FnDelimInfo {
    let mut pair_close: HashMap<usize, usize> = HashMap::new();
    let mut innermost_brace: Vec<Option<usize>> = Vec::with_capacity(end - start + 1);
    let mut delim_stack: Vec<(u8, usize)> = Vec::new();
    let mut brace_stack: Vec<usize> = Vec::new();

    for (idx, tok) in tokens.iter().enumerate().take(end + 1).skip(start) {
        let text = tok.token.text(source);
        let close_kind = match (tok.token.kind, text) {
            (TokenKind::TemplateTail, _) => Some(b'T'),
            (TokenKind::Punct, "}") => Some(b'{'),
            (TokenKind::Punct, ")") => Some(b'('),
            (TokenKind::Punct, "]") => Some(b'['),
            _ => None,
        };
        if let Some(expected) = close_kind {
            if delim_stack.last().is_some_and(|&(k, _)| k == expected) {
                if let Some((_, open)) = delim_stack.pop() {
                    pair_close.insert(open, idx);
                }
                if expected == b'{' {
                    brace_stack.pop();
                }
            }
            innermost_brace.push(brace_stack.last().copied());
            continue;
        }
        innermost_brace.push(brace_stack.last().copied());
        match (tok.token.kind, text) {
            (TokenKind::TemplateHead, _) => delim_stack.push((b'T', idx)),
            (TokenKind::Punct, "{") => {
                delim_stack.push((b'{', idx));
                brace_stack.push(idx);
            }
            (TokenKind::Punct, "(") => delim_stack.push((b'(', idx)),
            (TokenKind::Punct, "[") => delim_stack.push((b'[', idx)),
            _ => {}
        }
    }

    FnDelimInfo {
        pair_close,
        innermost_brace,
    }
}

fn is_brace_object_literal(source: &str, tokens: &[MangleTok], open_brace: usize) -> bool {
    let Some(prev) = open_brace.checked_sub(1) else {
        return false;
    };
    let prev_tok = &tokens[prev].token;
    let prev_text = prev_tok.text(source);
    match prev_tok.kind {
        TokenKind::Punct => matches!(
            prev_text,
            "=" | "("
                | "["
                | ","
                | ":"
                | "?"
                | "&&"
                | "||"
                | "??"
                | "!"
                | "+"
                | "-"
                | "*"
                | "/"
                | "%"
                | "&"
                | "|"
                | "^"
                | "~"
                | "=="
                | "!="
                | "==="
                | "!=="
                | "+="
                | "-="
                | "&&="
                | "||="
                | "??="
                | "..."
        ),
        TokenKind::Ident => matches!(
            prev_text,
            "return" | "throw" | "yield" | "await" | "typeof" | "void" | "in" | "of" | "case"
        ),
        _ => false,
    }
}

fn is_object_method_name(ctx: &FnMangleCtx<'_>, idx: usize) -> bool {
    let source = ctx.source;
    let tokens = ctx.tokens;
    let body_end = ctx.span.body_end;
    if tokens[idx].token.kind != TokenKind::Ident
        || tokens[idx].enclosing_delim != Some(DelimKind::Brace)
    {
        return false;
    }
    let word = tokens[idx].token.text(source);
    if matches!(
        word,
        "if" | "for" | "while" | "switch" | "catch" | "with" | "function"
    ) {
        return false;
    }
    let prev_text = idx.checked_sub(1).map(|p| tokens[p].token.text(source));
    if !matches!(prev_text, Some("{" | "," | "async" | "*" | "get" | "set")) {
        return false;
    }
    let Some(open_brace) = ctx.delim.innermost_brace[idx - ctx.span.params_start] else {
        return false;
    };
    if !is_brace_object_literal(source, tokens, open_brace) {
        return false;
    }
    if idx + 1 > body_end
        || tokens[idx + 1].token.kind != TokenKind::Punct
        || tokens[idx + 1].token.text(source) != "("
    {
        return false;
    }
    ctx.delim.pair_close.get(&(idx + 1)).is_some_and(|&cp| {
        cp < body_end
            && tokens[cp + 1].token.kind == TokenKind::Punct
            && tokens[cp + 1].token.text(source) == "{"
    })
}

fn mark_idents_unsafe<'a>(
    source: &'a str,
    tokens: &[MangleTok],
    from: usize,
    to: usize,
    unsafe_names: &mut HashSet<&'a str>,
) {
    for idx in from..to {
        if tokens[idx].token.kind != TokenKind::Ident {
            continue;
        }
        let prev = idx.checked_sub(1).map(|p| tokens[p].token.text(source));
        if !matches!(prev, Some("." | "?.")) {
            unsafe_names.insert(tokens[idx].token.text(source));
        }
    }
}

fn collect_param_bindings<'a>(
    ctx: &FnMangleCtx<'a>,
    params_start: usize,
    params_end: usize,
    scope_end: usize,
    state: &mut FnBindingState<'a>,
) {
    let mut p = params_start + 1;
    while p < params_end {
        if ctx.tokens[p].token.kind == TokenKind::Punct
            && ctx.tokens[p].token.text(ctx.source) == "..."
        {
            p += 1;
        }
        if p >= params_end {
            break;
        }
        let tok = &ctx.tokens[p];
        let text = tok.token.text(ctx.source);
        if tok.token.kind == TokenKind::Ident {
            let next_ok = p + 1 == params_end
                || matches!(ctx.tokens[p + 1].token.text(ctx.source), "," | "=");
            if next_ok && !is_reserved_js_name(text) {
                state.bindings.entry(text).or_default().push((p, scope_end));
            }
        } else if tok.token.kind == TokenKind::Punct && matches!(text, "{" | "[") {
            if let Some(&close) = ctx.delim.pair_close.get(&p) {
                mark_idents_unsafe(
                    ctx.source,
                    ctx.tokens,
                    p + 1,
                    close,
                    &mut state.unsafe_names,
                );
            }
        }

        // Advance to the next depth-0 comma or `params_end`.
        let mut depth = 0usize;
        while p < params_end {
            let cur = &ctx.tokens[p];
            let cur_text = cur.token.text(ctx.source);
            if depth == 0 && cur.token.kind == TokenKind::Punct && cur_text == "," {
                p += 1;
                break;
            }
            step_flat_depth(&mut depth, cur.token.kind, cur_text);
            p += 1;
        }
    }
}

fn collect_fn_binding_spans<'a>(ctx: &FnMangleCtx<'a>, state: &mut FnBindingState<'a>) {
    let source = ctx.source;
    let tokens = ctx.tokens;
    let span = ctx.span;

    collect_param_bindings(
        ctx,
        span.params_start,
        span.params_end,
        span.body_end,
        state,
    );

    // Pre-scan nested function, object-method, and block-arrow headers so `active_fn_bodies`
    // accurately tracks the enclosing function body for any `var` declaration.
    let mut nested_fn_bodies: HashMap<usize, usize> = HashMap::new();
    for idx in (span.body_start + 1)..span.body_end {
        let tok = &tokens[idx];
        let text = tok.token.text(source);
        let prev_is_dot = matches!(tokens[idx - 1].token.text(source), "." | "?.");
        if tok.token.kind == TokenKind::Ident && !prev_is_dot {
            if text == "function" {
                let mut cursor = idx + 1;
                if cursor < span.body_end
                    && tokens[cursor].token.kind == TokenKind::Punct
                    && tokens[cursor].token.text(source) == "*"
                {
                    cursor += 1;
                }
                if cursor < span.body_end && tokens[cursor].token.kind == TokenKind::Ident {
                    cursor += 1;
                }
                let p_open = (cursor < span.body_end
                    && tokens[cursor].token.kind == TokenKind::Punct
                    && tokens[cursor].token.text(source) == "(")
                    .then_some(cursor);
                if let Some(po) = p_open {
                    if let Some(&pc) = ctx.delim.pair_close.get(&po) {
                        let b_open = pc + 1;
                        if b_open < span.body_end
                            && tokens[b_open].token.kind == TokenKind::Punct
                            && tokens[b_open].token.text(source) == "{"
                        {
                            if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                                collect_param_bindings(ctx, po, pc, b_close, state);
                                nested_fn_bodies.insert(b_open, b_close);
                            }
                        }
                    }
                }
            } else if is_object_method_name(ctx, idx) {
                let po = idx + 1;
                if let Some(&pc) = ctx.delim.pair_close.get(&po) {
                    let b_open = pc + 1;
                    if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                        collect_param_bindings(ctx, po, pc, b_close, state);
                        nested_fn_bodies.insert(b_open, b_close);
                    }
                }
            } else if idx + 2 < span.body_end
                && tokens[idx + 1].token.kind == TokenKind::Punct
                && tokens[idx + 1].token.text(source) == "=>"
                && tokens[idx + 2].token.kind == TokenKind::Punct
                && tokens[idx + 2].token.text(source) == "{"
            {
                if let Some(&b_close) = ctx.delim.pair_close.get(&(idx + 2)) {
                    if !is_reserved_js_name(text) {
                        state.bindings.entry(text).or_default().push((idx, b_close));
                    }
                    nested_fn_bodies.insert(idx + 2, b_close);
                }
            }
        } else if tok.token.kind == TokenKind::Punct && text == "(" {
            if let Some(&pc) = ctx.delim.pair_close.get(&idx) {
                if pc + 1 < span.body_end
                    && tokens[pc + 1].token.kind == TokenKind::Punct
                    && tokens[pc + 1].token.text(source) == "=>"
                {
                    let b_open = pc + 2;
                    if b_open < span.body_end
                        && tokens[b_open].token.kind == TokenKind::Punct
                        && tokens[b_open].token.text(source) == "{"
                    {
                        if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                            collect_param_bindings(ctx, idx, pc, b_close, state);
                            nested_fn_bodies.insert(b_open, b_close);
                        }
                    } else {
                        // Expression-body arrow: blacklist any destructured parameter identifiers.
                        for k in (idx + 1)..pc {
                            if tokens[k].token.kind == TokenKind::Punct
                                && matches!(tokens[k].token.text(source), "{" | "[")
                            {
                                if let Some(&close) = ctx.delim.pair_close.get(&k) {
                                    mark_idents_unsafe(
                                        source,
                                        tokens,
                                        k + 1,
                                        close.min(pc),
                                        &mut state.unsafe_names,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Main pass: collect `catch` and `const`/`let`/`var` bindings with exact lexical spans.
    let mut active_fn_bodies: Vec<(usize, usize)> = vec![(span.body_start, span.body_end)];
    for idx in (span.body_start + 1)..span.body_end {
        let tok = &tokens[idx];
        let text = tok.token.text(source);
        if tok.token.kind == TokenKind::Punct {
            if text == "{" {
                if let Some(&close) = nested_fn_bodies.get(&idx) {
                    active_fn_bodies.push((idx, close));
                }
            } else if text == "}" && active_fn_bodies.last().is_some_and(|&(_, e)| e == idx) {
                active_fn_bodies.pop();
            }
            continue;
        }
        if tok.token.kind != TokenKind::Ident
            || matches!(tokens[idx - 1].token.text(source), "." | "?.")
        {
            continue;
        }
        if text == "catch"
            && idx + 3 < span.body_end
            && tokens[idx + 1].token.kind == TokenKind::Punct
            && tokens[idx + 1].token.text(source) == "("
        {
            if let Some(&pc) = ctx.delim.pair_close.get(&(idx + 1)) {
                let b_open = pc + 1;
                if b_open < span.body_end
                    && tokens[b_open].token.kind == TokenKind::Punct
                    && tokens[b_open].token.text(source) == "{"
                {
                    if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                        if pc == idx + 3 && tokens[idx + 2].token.kind == TokenKind::Ident {
                            let name = tokens[idx + 2].token.text(source);
                            if !is_reserved_js_name(name) {
                                state
                                    .bindings
                                    .entry(name)
                                    .or_default()
                                    .push((idx + 2, b_close));
                            }
                        } else {
                            mark_idents_unsafe(
                                source,
                                tokens,
                                idx + 2,
                                pc,
                                &mut state.unsafe_names,
                            );
                        }
                    }
                }
            }
            continue;
        }
        if matches!(text, "const" | "let" | "var") {
            let is_var = text == "var";
            let is_for_head = idx >= span.body_start + 2
                && tokens[idx - 1].token.kind == TokenKind::Punct
                && tokens[idx - 1].token.text(source) == "("
                && (tokens[idx - 2].token.text(source) == "for"
                    || (idx >= span.body_start + 3
                        && tokens[idx - 2].token.text(source) == "await"
                        && tokens[idx - 3].token.text(source) == "for"));
            let scope = if is_var {
                active_fn_bodies.last().copied()
            } else if is_for_head {
                ctx.delim
                    .pair_close
                    .get(&(idx - 1))
                    .and_then(|&pc| find_stmt_end(ctx, pc + 1, 0))
                    .map(|end| (idx, end))
            } else {
                ctx.delim.innermost_brace[idx - span.params_start]
                    .and_then(|open| ctx.delim.pair_close.get(&open).map(|&close| (open, close)))
            };
            if let Some(scope_span) = scope {
                collect_var_decl_bindings(ctx, idx, scope_span, state);
            }
        }
    }
}

fn collect_var_decl_bindings<'a>(
    ctx: &FnMangleCtx<'a>,
    decl_idx: usize,
    scope: (usize, usize),
    state: &mut FnBindingState<'a>,
) {
    let source = ctx.source;
    let tokens = ctx.tokens;
    let limit = ctx.span.body_end;

    let mut p = decl_idx + 1;
    let mut depth = 0usize;
    let mut expect_binding = true;
    while p <= limit {
        let tok = &tokens[p];
        let text = tok.token.text(source);
        if expect_binding {
            if tok.token.kind == TokenKind::Ident {
                if !is_reserved_js_name(text) {
                    state.bindings.entry(text).or_default().push(scope);
                }
                expect_binding = false;
                p += 1;
                continue;
            }
            if tok.token.kind == TokenKind::Punct && matches!(text, "{" | "[") {
                if let Some(&close) = ctx.delim.pair_close.get(&p) {
                    mark_idents_unsafe(source, tokens, p + 1, close, &mut state.unsafe_names);
                    p = close + 1;
                    expect_binding = false;
                    continue;
                }
            }
            break;
        }
        if depth == 0 {
            if tok.token.kind == TokenKind::Punct {
                match text {
                    "," => {
                        expect_binding = true;
                        p += 1;
                        continue;
                    }
                    ";" | ")" | "}" => break,
                    _ => {}
                }
            } else if tok.token.kind == TokenKind::Ident {
                let prev_is_dot =
                    p > decl_idx + 1 && matches!(tokens[p - 1].token.text(source), "." | "?.");
                if !prev_is_dot
                    && matches!(
                        text,
                        "in" | "of"
                            | "const"
                            | "let"
                            | "var"
                            | "function"
                            | "return"
                            | "if"
                            | "for"
                            | "while"
                            | "switch"
                            | "try"
                            | "throw"
                            | "break"
                            | "continue"
                            | "else"
                            | "do"
                    )
                {
                    break;
                }
            }
            if p > decl_idx + 1 && is_asi_boundary(source, &tokens[p - 1].token, &tok.token) {
                break;
            }
        }
        step_flat_depth(&mut depth, tok.token.kind, text);
        p += 1;
    }
}

fn find_stmt_end(ctx: &FnMangleCtx<'_>, start: usize, depth: usize) -> Option<usize> {
    if depth > 32 || start > ctx.span.body_end {
        return None;
    }
    let source = ctx.source;
    let tokens = ctx.tokens;
    let limit = ctx.span.body_end;
    let first = &tokens[start];
    let text = first.token.text(source);
    if first.token.kind == TokenKind::Punct && text == "{" {
        return ctx
            .delim
            .pair_close
            .get(&start)
            .copied()
            .filter(|&e| e <= limit);
    }
    if first.token.kind == TokenKind::Ident {
        match text {
            "if" => {
                if start < limit && tokens[start + 1].token.text(source) == "(" {
                    let cp = *ctx.delim.pair_close.get(&(start + 1))?;
                    let then_end = find_stmt_end(ctx, cp + 1, depth + 1)?;
                    if then_end < limit
                        && tokens[then_end + 1].token.kind == TokenKind::Ident
                        && tokens[then_end + 1].token.text(source) == "else"
                    {
                        return find_stmt_end(ctx, then_end + 2, depth + 1);
                    }
                    return Some(then_end);
                }
                return None;
            }
            "for" | "while" | "with" => {
                let mut p_idx = start + 1;
                if text == "for"
                    && p_idx <= limit
                    && tokens[p_idx].token.kind == TokenKind::Ident
                    && tokens[p_idx].token.text(source) == "await"
                {
                    p_idx += 1;
                }
                if p_idx <= limit && tokens[p_idx].token.text(source) == "(" {
                    let cp = *ctx.delim.pair_close.get(&p_idx)?;
                    return find_stmt_end(ctx, cp + 1, depth + 1);
                }
                return None;
            }
            "do" => {
                let body_end = find_stmt_end(ctx, start + 1, depth + 1)?;
                if body_end + 2 <= limit
                    && tokens[body_end + 1].token.text(source) == "while"
                    && tokens[body_end + 2].token.text(source) == "("
                {
                    let cp = *ctx.delim.pair_close.get(&(body_end + 2))?;
                    if cp < limit && tokens[cp + 1].token.text(source) == ";" {
                        return Some(cp + 1);
                    }
                    return Some(cp);
                }
                return None;
            }
            "switch" => {
                if start < limit && tokens[start + 1].token.text(source) == "(" {
                    let cp = *ctx.delim.pair_close.get(&(start + 1))?;
                    if cp < limit && tokens[cp + 1].token.text(source) == "{" {
                        return ctx.delim.pair_close.get(&(cp + 1)).copied();
                    }
                }
                return None;
            }
            "try" => {
                if start < limit && tokens[start + 1].token.text(source) == "{" {
                    let mut end = *ctx.delim.pair_close.get(&(start + 1))?;
                    while end < limit && tokens[end + 1].token.kind == TokenKind::Ident {
                        match tokens[end + 1].token.text(source) {
                            "catch" => {
                                let mut b = end + 2;
                                if b <= limit && tokens[b].token.text(source) == "(" {
                                    b = *ctx.delim.pair_close.get(&b)? + 1;
                                }
                                if b <= limit && tokens[b].token.text(source) == "{" {
                                    end = *ctx.delim.pair_close.get(&b)?;
                                } else {
                                    return None;
                                }
                            }
                            "finally" => {
                                if end + 2 <= limit && tokens[end + 2].token.text(source) == "{" {
                                    end = *ctx.delim.pair_close.get(&(end + 2))?;
                                } else {
                                    return None;
                                }
                            }
                            _ => break,
                        }
                    }
                    return Some(end);
                }
                return None;
            }
            _ => {}
        }
    }

    let mut d = 0usize;
    for (idx, tok) in tokens.iter().enumerate().take(limit + 1).skip(start) {
        let t = tok.token.text(source);
        if d == 0 {
            if tok.token.kind == TokenKind::Punct {
                if t == ";" {
                    return Some(idx);
                }
                if t == "}" {
                    return (idx > start).then_some(idx - 1);
                }
            }
            if idx > start && is_asi_boundary(source, &tokens[idx - 1].token, &tok.token) {
                return None;
            }
        }
        step_flat_depth(&mut d, tok.token.kind, t);
    }
    None
}

fn is_asi_boundary(source: &str, prev: &jslex::Token, next: &jslex::Token) -> bool {
    if !jslex::contains_line_terminator(&source[prev.end..next.start]) {
        return false;
    }
    let prev_ends_expr = match prev.kind {
        TokenKind::Number
        | TokenKind::String
        | TokenKind::Regex
        | TokenKind::TemplateNoSub
        | TokenKind::TemplateTail => true,
        TokenKind::Punct => matches!(prev.text(source), ")" | "]" | "}" | "++" | "--"),
        TokenKind::Ident => !matches!(
            prev.text(source),
            "new"
                | "typeof"
                | "void"
                | "delete"
                | "await"
                | "yield"
                | "in"
                | "instanceof"
                | "of"
                | "async"
                | "return"
                | "throw"
                | "case"
                | "else"
                | "do"
        ),
        _ => false,
    };
    let next_starts_expr = matches!(
        next.kind,
        TokenKind::Ident
            | TokenKind::Number
            | TokenKind::String
            | TokenKind::TemplateNoSub
            | TokenKind::TemplateHead
    );
    prev_ends_expr && next_starts_expr
}

fn collect_local_edits_for_fn(
    source: &str,
    tokens: &[MangleTok],
    span: TopFnSpan,
    edits: &mut Vec<(usize, usize, String)>,
) {
    let delim = build_fn_delim_info(source, tokens, span.params_start, span.body_end);
    let ctx = FnMangleCtx {
        source,
        tokens,
        delim: &delim,
        span,
    };
    let mut state = FnBindingState {
        bindings: HashMap::new(),
        unsafe_names: HashSet::new(),
    };
    let mut all_var_idents: HashSet<&str> = HashSet::new();
    let mut var_occurrences: Vec<(usize, &str)> = Vec::new();

    for idx in span.params_start..=span.body_end {
        let tok = &tokens[idx];
        let text = tok.token.text(source);
        // Destructuring patterns (`{ a = 1 } = obj`, `[{ a = 1 }] = xs`, `for ({ a = 1 } of xs)`):
        // mark inner idents unsafe so shorthand keys and defaults are never renamed.
        if tok.token.kind == TokenKind::Punct && matches!(text, "{" | "[") {
            if let Some(&close) = delim.pair_close.get(&idx) {
                let followed_by_destr = close < span.body_end
                    && ((tokens[close + 1].token.kind == TokenKind::Punct
                        && tokens[close + 1].token.text(source) == "=")
                        || (tokens[close + 1].token.kind == TokenKind::Ident
                            && matches!(tokens[close + 1].token.text(source), "of" | "in")));
                if followed_by_destr {
                    mark_idents_unsafe(source, tokens, idx + 1, close, &mut state.unsafe_names);
                }
            }
            continue;
        }
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let prev_text = (idx > span.params_start).then(|| tokens[idx - 1].token.text(source));
        let next_tok = (idx < span.body_end).then_some(&tokens[idx + 1]);
        let next_text = next_tok.map(|t| t.token.text(source));
        let in_brace = tok.enclosing_delim == Some(DelimKind::Brace);

        let prev_is_dot = matches!(prev_text, Some("." | "?."));
        let is_obj_key = in_brace && matches!(prev_text, Some("{" | ",")) && next_text == Some(":");
        let is_method = is_object_method_name(&ctx, idx);
        let is_prop_mod = in_brace
            && matches!(prev_text, Some("{" | ","))
            && matches!(text, "get" | "set" | "async")
            && next_tok.is_some_and(|n| {
                matches!(
                    n.token.kind,
                    TokenKind::Ident | TokenKind::String | TokenKind::Number
                ) || (n.token.kind == TokenKind::Punct && matches!(n.token.text(source), "[" | "*"))
            });
        if prev_is_dot || is_obj_key || is_method || is_prop_mod {
            continue;
        }

        if matches!(text, "eval" | "with" | "class" | "arguments") {
            return;
        }
        all_var_idents.insert(text);

        let is_shorthand = in_brace
            && matches!(prev_text, Some("{" | ","))
            && matches!(next_text, Some("," | "}"));
        let is_label = next_text == Some(":")
            && matches!(prev_text, Some(";" | "}" | ")" | "else" | "do" | ":"));
        if is_shorthand || is_label || matches!(prev_text, Some("break" | "continue" | "function"))
        {
            state.unsafe_names.insert(text);
        }
        var_occurrences.push((idx, text));
    }

    collect_fn_binding_spans(&ctx, &mut state);
    if state.bindings.is_empty() {
        return;
    }

    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &(idx, word) in &var_occurrences {
        if let Some(spans) = state.bindings.get(word) {
            if spans.iter().any(|&(s, e)| idx >= s && idx <= e) {
                *counts.entry(word).or_insert(0) += 1;
            } else {
                state.unsafe_names.insert(word);
            }
        }
    }
    for bad in state.unsafe_names {
        counts.remove(bad);
    }
    counts.retain(|word, _| word.len() > 1);
    if counts.is_empty() {
        return;
    }

    all_var_idents.insert(tokens[span.name_idx].token.text(source));
    let ranked = rank_by_savings(counts);

    let mut name_gen = ShortNameGen::new(MangleScope::Module, &all_var_idents);
    let mut local_renames: HashMap<&str, String> = HashMap::with_capacity(ranked.len());
    for (orig, _count) in ranked {
        let short = name_gen.next_name();
        if short.len() < orig.len() {
            local_renames.insert(orig, short);
        }
    }
    if local_renames.is_empty() {
        return;
    }

    for &(idx, word) in &var_occurrences {
        if let Some(short) = local_renames.get(word) {
            edits.push((
                tokens[idx].token.start,
                tokens[idx].token.end,
                short.clone(),
            ));
        }
    }
}

fn rank_by_savings<'a>(counts: BTreeMap<&'a str, usize>) -> Vec<(&'a str, usize)> {
    let mut ranked: Vec<(&'a str, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| {
        let score_a = a.1 * a.0.len().saturating_sub(1);
        let score_b = b.1 * b.0.len().saturating_sub(1);
        score_b.cmp(&score_a).then_with(|| a.0.cmp(b.0))
    });
    ranked
}

struct ShortNameGen<'a> {
    scope: MangleScope,
    forbidden: &'a HashSet<&'a str>,
    next_index: usize,
}

impl<'a> ShortNameGen<'a> {
    fn new(scope: MangleScope, forbidden: &'a HashSet<&'a str>) -> Self {
        Self {
            scope,
            forbidden,
            next_index: 0,
        }
    }

    fn next_name(&mut self) -> String {
        const IDENT_FIRST: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$";
        const IDENT_REST: &[u8] =
            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";
        const BASE62: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

        loop {
            let candidate = match self.scope {
                MangleScope::Module => encode_ident("", IDENT_FIRST, IDENT_REST, self.next_index),
                MangleScope::InlinePrelude => encode_ident("$_", BASE62, BASE62, self.next_index),
            };
            self.next_index += 1;
            if !is_reserved_js_name(&candidate) && !self.forbidden.contains(candidate.as_str()) {
                return candidate;
            }
        }
    }
}

fn encode_ident(prefix: &str, first: &[u8], rest: &[u8], mut n: usize) -> String {
    let mut out = String::from(prefix);
    if n < first.len() {
        out.push(first[n] as char);
        return out;
    }
    n -= first.len();
    out.push(first[n % first.len()] as char);
    n /= first.len();
    loop {
        out.push(rest[n % rest.len()] as char);
        n /= rest.len();
        if n == 0 {
            break;
        }
        n -= 1;
    }
    out
}

fn is_reserved_js_name(word: &str) -> bool {
    ident::is_reserved(word)
        || matches!(
            word,
            "as" | "async"
                | "eval"
                | "from"
                | "get"
                | "of"
                | "set"
                | "undefined"
                | "NaN"
                | "Infinity"
                | "arguments"
                | "__rt"
        )
}

/// Collects non-trivia tokens with brace depth and delimiter stack context using
/// [`rcgjs_object::jslex::Lexer`].
fn collect_mangle_tokens(source: &str) -> Vec<MangleTok> {
    let mut tokens: Vec<MangleTok> = Vec::with_capacity(source.len() / 6);
    let mut brace_depth = 0usize;
    let mut delim_stack: Vec<DelimKind> = Vec::new();

    jslex::for_each_non_trivia_token(source, |token, text| {
        let enclosing_delim = delim_stack.last().copied();
        let mut tok_depth = brace_depth;
        let mut post_brace_inc = false;
        match (token.kind, text) {
            (TokenKind::TemplateHead, _) => {
                post_brace_inc = true;
                delim_stack.push(DelimKind::TemplateExpr);
            }
            (TokenKind::TemplateMiddle, _) => {
                tok_depth = brace_depth.saturating_sub(1);
            }
            (TokenKind::TemplateTail, _) => {
                brace_depth = brace_depth.saturating_sub(1);
                tok_depth = brace_depth;
                if delim_stack.last() == Some(&DelimKind::TemplateExpr) {
                    delim_stack.pop();
                }
            }
            (TokenKind::Punct, "{") => {
                let is_export = tokens.last().is_some_and(|t| {
                    t.token.kind == TokenKind::Ident && t.token.text(source) == "export"
                });
                post_brace_inc = true;
                delim_stack.push(if is_export {
                    DelimKind::ExportBrace
                } else {
                    DelimKind::Brace
                });
            }
            (TokenKind::Punct, "}") => {
                brace_depth = brace_depth.saturating_sub(1);
                tok_depth = brace_depth;
                if matches!(
                    delim_stack.last(),
                    Some(DelimKind::Brace | DelimKind::ExportBrace)
                ) {
                    delim_stack.pop();
                }
            }
            (TokenKind::Punct, "(") => delim_stack.push(DelimKind::Paren),
            (TokenKind::Punct, ")") if delim_stack.last() == Some(&DelimKind::Paren) => {
                delim_stack.pop();
            }
            (TokenKind::Punct, "[") => delim_stack.push(DelimKind::Bracket),
            (TokenKind::Punct, "]") if delim_stack.last() == Some(&DelimKind::Bracket) => {
                delim_stack.pop();
            }
            _ => {}
        }
        tokens.push(MangleTok {
            token,
            brace_depth: tok_depth,
            enclosing_delim,
        });
        if post_brace_inc {
            brace_depth += 1;
        }
    });

    tokens
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrevToken {
    Start,
    RegexKeyword,
    IdentOrNum,
    CloseDelim,
    CloseBrace,
    StringOrRe,
    Plus,
    Minus,
    IncDec,
    Slash,
}

impl PrevToken {
    const fn may_end_stmt(self) -> bool {
        matches!(
            self,
            Self::IdentOrNum
                | Self::RegexKeyword
                | Self::CloseDelim
                | Self::CloseBrace
                | Self::StringOrRe
                | Self::IncDec
        )
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum NextSep {
    Other,
    Word,
    Regex,
}

struct JsMinifier<'a> {
    source: &'a str,
    out: String,
    prev: PrevToken,
    prev_restricted_nl: bool,
    prev_ended_word: bool,
    prev_ended_digit: bool,
    prev_was_dot: bool,
    pending_space: bool,
    pending_newline: bool,
}

impl<'a> JsMinifier<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            out: String::with_capacity(source.len() / 2),
            prev: PrevToken::Start,
            prev_restricted_nl: false,
            prev_ended_word: false,
            prev_ended_digit: false,
            prev_was_dot: false,
            pending_space: false,
            pending_newline: false,
        }
    }

    fn finish(mut self) -> String {
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        self.out
    }

    fn emit_separator(&mut self, next_ch: u8, next: NextSep) {
        if self.out.is_empty() {
            self.pending_space = false;
            self.pending_newline = false;
            return;
        }
        let keep_newline = self.pending_newline
            && (self.prev_restricted_nl
                || (self.prev.may_end_stmt()
                    && !matches!(
                        next_ch,
                        b';' | b',' | b')' | b']' | b'}' | b'.' | b':' | b'?'
                    )));
        if keep_newline {
            self.out.push('\n');
        } else if self.pending_space || self.pending_newline {
            let need_space = (self.prev_ended_word && next == NextSep::Word)
                || (self.prev == PrevToken::Plus && next_ch == b'+')
                || (self.prev == PrevToken::Minus && next_ch == b'-')
                || (self.prev == PrevToken::IncDec && matches!(next_ch, b'+' | b'-'))
                || (self.prev == PrevToken::Slash && matches!(next_ch, b'/' | b'*'))
                || (self.prev == PrevToken::RegexKeyword && next == NextSep::Regex)
                || (self.prev_ended_digit && next_ch == b'.');
            if need_space {
                self.out.push(' ');
            }
        }
        self.pending_space = false;
        self.pending_newline = false;
    }

    fn reset_prev(&mut self, prev: PrevToken) {
        self.prev = prev;
        self.prev_restricted_nl = false;
        self.prev_ended_word = false;
        self.prev_ended_digit = false;
        self.prev_was_dot = false;
    }

    fn run(&mut self) {
        for tok in jslex::Lexer::new(self.source) {
            let text = tok.text(self.source);
            match tok.kind {
                TokenKind::Newline => {
                    self.pending_newline = true;
                    self.pending_space = true;
                }
                TokenKind::Whitespace | TokenKind::LineComment => {
                    self.pending_space = true;
                }
                TokenKind::BlockComment => {
                    if jslex::contains_line_terminator(text) {
                        self.pending_newline = true;
                    }
                    self.pending_space = true;
                }
                TokenKind::String | TokenKind::TemplateNoSub => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Other);
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::StringOrRe);
                }
                TokenKind::TemplateHead => {
                    self.emit_separator(b'`', NextSep::Other);
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::Start);
                }
                TokenKind::TemplateMiddle => {
                    self.pending_space = false;
                    self.pending_newline = false;
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::Start);
                }
                TokenKind::TemplateTail => {
                    self.pending_space = false;
                    self.pending_newline = false;
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::StringOrRe);
                }
                TokenKind::Regex => {
                    self.emit_separator(b'/', NextSep::Regex);
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::StringOrRe);
                }
                TokenKind::Number => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Word);
                    self.out.push_str(text);
                    self.prev = PrevToken::IdentOrNum;
                    self.prev_restricted_nl = false;
                    self.prev_ended_word = true;
                    self.prev_ended_digit = text.as_bytes().last().is_some_and(u8::is_ascii_digit);
                    self.prev_was_dot = false;
                }
                TokenKind::Ident => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Word);
                    self.out.push_str(text);
                    self.prev_restricted_nl = !self.prev_was_dot
                        && matches!(text, "return" | "throw" | "break" | "continue" | "yield");
                    self.prev = if !self.prev_was_dot && jslex::is_regex_preceding_keyword(text) {
                        PrevToken::RegexKeyword
                    } else {
                        PrevToken::IdentOrNum
                    };
                    self.prev_ended_word = true;
                    self.prev_ended_digit = false;
                    self.prev_was_dot = false;
                }
                TokenKind::Punct => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Other);
                    self.out.push_str(text);
                    let next_prev = match text {
                        "}" => PrevToken::CloseBrace,
                        ")" | "]" => PrevToken::CloseDelim,
                        "+" => PrevToken::Plus,
                        "-" => PrevToken::Minus,
                        "++" | "--" => PrevToken::IncDec,
                        "/" => PrevToken::Slash,
                        _ => PrevToken::Start,
                    };
                    self.reset_prev(next_prev);
                    self.prev_was_dot = matches!(text, "." | "?.");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_jsast::artifact::{Entry, EntryRole, RuntimeRequirement, ARTIFACT_SCHEMA};
    use rcgjs_object::item::FORMAT_VERSION;
    use rcgjs_object::jir::JIR_SCHEMA;

    use super::*;

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-runtime-emit-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn script_mode_emits_transitive_closure_in_declaration_order() {
        let out = emit_minimal_shim(
            &set(&["js_catch_unwind", "js_panic_error"]),
            RuntimeFormat::Script,
        )
        .expect("emit script");
        assert!(out.starts_with(
            "// The subset of runtime/shim.js this program reaches. Generated; do not edit.\n\
             globalThis.__rt = globalThis.__rt || {};\n"
        ));
        assert!(out.ends_with('\n'));
        // js_catch_unwind transitively pulls is_abort -> _abort_errors; js_panic_error does not
        // pull abort_error (so panics are caught while compiler aborts propagate).
        let pos_abort_errors = out
            .find("globalThis.__rt._abort_errors =")
            .expect("_abort_errors");
        let pos_is_abort = out.find("globalThis.__rt.is_abort =").expect("is_abort");
        let pos_panic = out
            .find("globalThis.__rt.js_panic_error =")
            .expect("js_panic_error");
        let pos_catch = out
            .find("globalThis.__rt.js_catch_unwind =")
            .expect("js_catch_unwind");
        assert!(pos_abort_errors < pos_is_abort);
        assert!(pos_is_abort < pos_panic);
        assert!(pos_panic < pos_catch);
        assert!(!out.contains("globalThis.__rt.abort_error ="));
        assert!(!out.contains("globalThis.__rt.js_abort ="));
    }

    #[test]
    fn esm_module_mode_applies_lexical_transform_and_elisions() {
        let out = emit_minimal_shim(
            &set(&["_put", "tail_slice", "slice_from_parts"]),
            RuntimeFormat::EsmModule,
        )
        .expect("emit esm");
        // No global mutation of __rt.
        assert!(!out.contains("globalThis.__rt."));
        // Dead-feature elisions kick in when triggers (box/retype_rc/_bv_enable/_element_view/_register) are absent.
        assert!(out.contains("const $rt__boxes = null;"), "{out}");
        assert!(out.contains("const $rt__bv = null;"), "{out}");
        assert!(out.contains("const $rt__element_view_of = null;"), "{out}");
        assert!(!out.contains("$rt__flatten_view"), "{out}");
        assert!(out.contains("const $rt__blocks = null;"), "{out}");
        assert!(
            out.contains("function $rt__blk_get() { return undefined; }"),
            "{out}"
        );
        assert!(
            out.contains(
                "function $rt_tail_slice(record, key, len) { return { $b: record !== null && typeof record === \"object\" ? record[key] : record, $o: 0, $l: len }; }"
            ),
            "{out}"
        );
        // `_put`'s `_boxes.set` branch was stripped.
        assert!(!out.contains("$rt__boxes.set("), "{out}");
        // Repeated `new Error("rustc_codegen_js: ...)` sites factored into `$rt_err`.
        assert!(
            out.contains("function $rt_err(m) { return new Error(\"rustc_codegen_js: \" + m); }"),
            "{out}"
        );
        assert!(out.contains("$rt_err("), "{out}");
        assert!(out.contains("export {\n"), "{out}");
        assert!(out.contains("  $rt_tail_slice as tail_slice,\n"), "{out}");
        assert!(
            out.contains("  $rt_slice_from_parts as slice_from_parts,\n"),
            "{out}"
        );

        // Empty ESM module emits `export {};`.
        let empty =
            emit_minimal_shim(&BTreeSet::new(), RuntimeFormat::EsmModule).expect("empty esm");
        assert!(empty.ends_with("export {};\n"), "{empty}");
    }

    #[test]
    fn esm_module_mode_keeps_features_when_triggers_are_reachable() {
        let out = emit_minimal_shim(
            &set(&[
                "box",
                "_bv_enable",
                "_element_view",
                "_register",
                "retype_rc",
                "_put",
            ]),
            RuntimeFormat::EsmModule,
        )
        .expect("emit full-featured esm");
        assert!(!out.contains("const $rt__boxes = null;"));
        assert!(!out.contains("const $rt__bv = null;"));
        assert!(!out.contains("const $rt__element_view_of = null;"));
        assert!(!out.contains("const $rt__blocks = null;"));
        assert!(!out.contains("function $rt__blk_get() { return undefined; }"));
        assert!(out.contains("$rt__boxes.set("));
    }

    #[test]
    fn inline_prelude_binds_only_direct_members_and_empty_is_empty() {
        let empty = emit_minimal_shim(&BTreeSet::new(), RuntimeFormat::InlinePrelude)
            .expect("empty inline");
        assert!(empty.is_empty());

        let out = emit_minimal_shim(
            &set(&["js_catch_unwind", "js_now_ms"]),
            RuntimeFormat::InlinePrelude,
        )
        .expect("inline prelude");
        assert!(out.ends_with('\n'));
        assert!(!out.contains("export "));
        assert!(!out.contains("globalThis.__rt."));
        // Transitive dependencies exist lexically as `$rt_*`...
        assert!(out.contains("function $rt__abort_errors()"), "{out}");
        assert!(out.contains("function $rt_is_abort(error)"), "{out}");
        assert!(out.contains("$rt_is_abort(e)"), "{out}");
        // ...while `const __rt` binds ONLY the directly requested members.
        let last_line = out.lines().last().expect("const __rt line");
        assert_eq!(
            last_line,
            "const __rt = { js_now_ms: $rt_js_now_ms, js_catch_unwind: $rt_js_catch_unwind };"
        );
    }

    #[test]
    fn rewrite_rt_refs_skips_strings_comments_and_non_boundaries() {
        let input = r#"
const a = "__rt.in_double";
const b = 'globalThis.__rt.in_single';
const c = "escaped \" __rt.still_double \" end";
const d = 'escaped \' globalThis.__rt.still_single \' end';
// __rt.in_line_comment globalThis.__rt.also_line
/* __rt.in_block_comment
   globalThis.__rt.also_block */
const tpl = `__rt.in_tpl ${__rt.in_tpl_expr} globalThis.__rt.also_tpl`;
const re = /__rt.in_regex/;
const e = foo__rt.nope + obj.__rt.nope2 + obj.globalThis.__rt.nope3 + obj?.__rt.nope4;
const f = __rt.yes1(globalThis.__rt.yes2, (__rt.yes3), [...__rt.yes4]);
"#;
        let rewritten = rewrite_rt_refs(input);
        assert!(rewritten.contains("\"__rt.in_double\""));
        assert!(rewritten.contains("'globalThis.__rt.in_single'"));
        assert!(rewritten.contains("\"escaped \\\" __rt.still_double \\\" end\""));
        assert!(rewritten.contains("'escaped \\' globalThis.__rt.still_single \\' end'"));
        assert!(rewritten.contains("// __rt.in_line_comment globalThis.__rt.also_line"));
        assert!(rewritten.contains("/* __rt.in_block_comment\n   globalThis.__rt.also_block */"));
        assert!(
            rewritten.contains("`__rt.in_tpl ${$rt_in_tpl_expr} globalThis.__rt.also_tpl`"),
            "{rewritten}"
        );
        assert!(
            rewritten.contains("const re = /__rt.in_regex/;"),
            "{rewritten}"
        );
        assert!(
            rewritten.contains(
                "foo__rt.nope + obj.__rt.nope2 + obj.globalThis.__rt.nope3 + obj?.__rt.nope4"
            ),
            "{rewritten}"
        );
        assert!(
            rewritten.contains("const f = $rt_yes1($rt_yes2, ($rt_yes3), [...$rt_yes4]);"),
            "{rewritten}"
        );
    }

    #[test]
    fn missing_member_reports_clear_error() {
        let err = emit_minimal_shim(
            &set(&["no_such_helper", "js_log_i32"]),
            RuntimeFormat::EsmModule,
        )
        .expect_err("must fail");
        assert!(err.contains("no_such_helper"), "{err}");
    }

    #[test]
    fn emit_full_shim_includes_new_std_helpers() {
        let script = emit_full_shim(false);
        let esm = emit_full_shim(true);
        for helper in [
            "js_eprint_str",
            "js_panic_error",
            "js_throw_error",
            "js_now_ms",
            "js_epoch_ms",
            "js_catch_unwind",
        ] {
            assert!(
                script.contains(&format!("globalThis.__rt.{helper} =")),
                "missing {helper} in script full shim"
            );
            assert!(
                esm.contains(&format!("  $rt_{helper} as {helper},")),
                "missing {helper} export in ESM full shim"
            );
        }
    }

    #[test]
    fn emit_runtime_from_manifest_round_trips_and_verifies() {
        for (module, full) in [(true, false), (false, false), (true, true)] {
            let dir = temp_dir(if module { "esm" } else { "script" });
            let program_name = "prog.js";
            let program_js = if module {
                "import * as __rt from \"./shim.js\";\nexport function main() { __rt.js_catch_unwind(() => __rt.js_panic_error(\"boom\"), 0); }\n"
            } else {
                "function main() { __rt.js_catch_unwind(() => __rt.js_panic_error(\"boom\"), 0); }\n"
            };
            fs::write(dir.join(program_name), program_js.as_bytes()).expect("write program");

            let direct = set(&["js_catch_unwind", "js_panic_error"]);
            let closure = runtime_shim::helper_closure(&direct);
            let mut program_artifact = Artifact::new(ArtifactKind::Program, program_js.as_bytes());
            program_artifact.items.insert("export:main".to_owned());
            program_artifact.exports.insert("main".to_owned());
            if module {
                program_artifact
                    .imports
                    .insert("./shim.js".to_owned(), None);
            }
            program_artifact.runtime = Some(RuntimeRequirement {
                module: module.then(|| "./shim.js".to_owned()),
                source_sha256: runtime_shim::runtime_source_sha256(),
                direct,
                closure,
                external: BTreeSet::new(),
                artifact: None,
            });

            let manifest = ArtifactManifest {
                schema: ARTIFACT_SCHEMA,
                object_format: FORMAT_VERSION,
                jir_schema: JIR_SCHEMA,
                semantic_policy: "faithful".to_owned(),
                syntax_ceiling: "latest".to_owned(),
                entries: BTreeMap::from([(
                    "program".to_owned(),
                    Entry {
                        role: EntryRole::Main,
                        program: program_name.to_owned(),
                        roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                    },
                )]),
                artifacts: BTreeMap::from([(program_name.to_owned(), program_artifact)]),
            };
            let manifest_path = dir.join("prog.js.artifacts.json");
            manifest.write(&manifest_path).expect("write manifest");

            let out_path = dir.join("shim.js");
            emit_runtime_from_manifest(&manifest_path, &out_path, module, full)
                .expect("emit_runtime_from_manifest");

            let reloaded = VerifiedManifest::read_and_verify(&manifest_path, &dir)
                .expect("read and verify updated manifest");

            let prog = &reloaded.manifest().artifacts[program_name];
            let rt = prog.runtime.as_ref().expect("program runtime requirement");
            assert_eq!(rt.artifact.as_deref(), Some("shim.js"));
            if module {
                assert_eq!(
                    prog.imports.get("./shim.js").and_then(Option::as_deref),
                    Some("shim.js")
                );
            }
            let rt_artifact = &reloaded.manifest().artifacts["shim.js"];
            assert_eq!(rt_artifact.kind, ArtifactKind::Runtime);
            if module {
                assert!(rt_artifact.exports.contains("js_catch_unwind"));
                assert!(rt_artifact.exports.contains("js_panic_error"));
                assert!(rt_artifact.exports.contains("is_abort"));
                assert!(rt_artifact.exports.contains("_abort_errors"));
                if full {
                    assert!(rt_artifact.exports.contains("js_now_ms"));
                } else {
                    assert!(!rt_artifact.exports.contains("js_now_ms"));
                }
            } else {
                assert!(rt_artifact.exports.is_empty());
            }

            // Mismatched module mode must fail cleanly.
            let mismatch = emit_runtime_from_manifest(&manifest_path, &out_path, !module, false);
            assert!(mismatch.is_err(), "module mode mismatch must fail");

            // Output colliding with the program artifact or escaping the package must fail cleanly.
            let collision =
                emit_runtime_from_manifest(&manifest_path, &dir.join(program_name), module, false);
            assert!(collision
                .expect_err("collision must fail")
                .contains("collides with a compiler artifact"));
            let outside = emit_runtime_from_manifest(
                &manifest_path,
                &dir.parent().expect("temp parent").join("outside-shim.js"),
                module,
                false,
            );
            assert!(outside
                .expect_err("escape must fail")
                .contains("inside the artifact package"));

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn minify_shim_js_preserves_strings_templates_regexes_and_asi() {
        let src = r#"
// Header comment that should vanish.
const re = /^[1-9]\d*$/;
/* multi-line
   block comment */
function demo(x, y) {
  const s = "a // not a comment /* nope */";
  const t = `nested ${`inner ${x + +y}`} end`;
  return re.test(s) ? x - -y : t.replace(/\//g, "_");
}
const a = 1
const b = 2
export { demo as demo, a as a, b as b, };
"#;
        let min = minify_shim_js(src);
        assert!(!min.contains("Header comment"), "{min}");
        assert!(!min.contains("block comment"), "{min}");
        assert!(min.contains("\"a // not a comment /* nope */\""), "{min}");
        assert!(min.contains("`nested ${`inner ${x+ +y}`} end`"), "{min}");
        assert!(min.contains("/^[1-9]\\d*$/"), "{min}");
        assert!(min.contains(".replace(/\\//g,\"_\")"), "{min}");
        assert!(min.contains("x- -y"), "{min}");
        assert!(min.contains("const a=1\nconst b=2"), "{min}");
        assert!(
            min.contains("export{demo as demo,a as a,b as b,};"),
            "{min}"
        );
    }

    #[test]
    fn minified_full_shim_parses_and_exports_match_unminified_in_node() {
        let dir = temp_dir("minified-full");
        let full_esm = emit_full_shim_from(runtime_shim::shim(), true, false);
        let min_esm = emit_full_shim_from(runtime_shim::shim(), true, true);
        let min_script = emit_full_shim_from(runtime_shim::shim(), false, true);

        assert!(
            min_esm.source.len() * 100 < full_esm.source.len() * 62,
            "expected minified+mangled ESM shim to shrink by >38%: raw={} min={}",
            full_esm.source.len(),
            min_esm.source.len()
        );
        assert!(
            !min_esm.source.contains("$rt__element_view_of"),
            "internal $rt_* identifiers should be mangled in release ESM shim"
        );
        assert!(
            !min_esm.source.contains("_bstr_sub_propagate"),
            "internal _* top-level helper names should be mangled in release ESM shim"
        );
        assert_eq!(min_esm.names, full_esm.names);

        let full_path = dir.join("full.mjs");
        let min_path = dir.join("min.mjs");
        let script_path = dir.join("min.js");
        fs::write(&full_path, &full_esm.source).expect("write full.mjs");
        fs::write(&min_path, &min_esm.source).expect("write min.mjs");
        fs::write(&script_path, &min_script.source).expect("write min.js");

        let check = format!(
            "import * as full from {full:?};\n\
             import * as min from {min:?};\n\
             const fk = Object.keys(full).sort();\n\
             const mk = Object.keys(min).sort();\n\
             if (JSON.stringify(fk) !== JSON.stringify(mk)) throw new Error('export mismatch');\n\
             let caught = null;\n\
             try {{ min.js_panic_error('boom'); }} catch (e) {{ caught = e; }}\n\
             if (!caught || !String(caught.message).includes('boom')) throw new Error('panic helper failed');\n",
            full = format!("file://{}", full_path.display()),
            min = format!("file://{}", min_path.display()),
        );
        let check_path = dir.join("check.mjs");
        fs::write(&check_path, check).expect("write check.mjs");

        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node for ESM shim check");
        assert!(
            status.success(),
            "minified ESM shim failed node import check"
        );

        let script_status = std::process::Command::new("node")
            .arg("--check")
            .arg(&script_path)
            .status()
            .expect("spawn node --check for script shim");
        assert!(
            script_status.success(),
            "minified script shim failed node --check"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn emit_runtime_from_manifest_minified_round_trips_and_verifies() {
        let dir = temp_dir("manifest-min");
        let program_name = "prog.mjs";
        let program_js = "import * as __rt from \"./shim.mjs\";\nexport function main() { return __rt.bstr_bytes(\"hi\"); }\n";
        fs::write(dir.join(program_name), program_js.as_bytes()).expect("write prog.mjs");

        let direct = set(&["bstr_bytes"]);
        let closure = runtime_shim::helper_closure(&direct);
        let mut program_artifact = Artifact::new(ArtifactKind::Program, program_js.as_bytes());
        program_artifact.items.insert("export:main".to_owned());
        program_artifact.exports.insert("main".to_owned());
        program_artifact
            .imports
            .insert("./shim.mjs".to_owned(), None);
        program_artifact.runtime = Some(RuntimeRequirement {
            module: Some("./shim.mjs".to_owned()),
            source_sha256: runtime_shim::runtime_source_sha256(),
            direct,
            closure,
            external: BTreeSet::new(),
            artifact: None,
        });
        let manifest = ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: FORMAT_VERSION,
            jir_schema: JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::from([(
                "program".to_owned(),
                Entry {
                    role: EntryRole::Main,
                    program: program_name.to_owned(),
                    roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                },
            )]),
            artifacts: BTreeMap::from([(program_name.to_owned(), program_artifact)]),
        };
        let manifest_path = dir.join("prog.mjs.artifacts.json");
        manifest.write(&manifest_path).expect("write manifest");

        let out_path = dir.join("shim.mjs");
        emit_runtime_from_manifest_with_options(
            &manifest_path,
            &out_path,
            EmitRuntimeOptions {
                module: true,
                full: false,
                minify: true,
            },
        )
        .expect("emit minified runtime from manifest");

        let minified_text = fs::read_to_string(&out_path).expect("read shim.mjs");
        let unminified_text =
            emit_minimal_shim(&set(&["bstr_bytes"]), RuntimeFormat::EsmModule).unwrap();
        assert!(
            minified_text.len() < unminified_text.len(),
            "expected minified manifest shim to be smaller than unminified"
        );
        assert!(!minified_text.contains("// The subset of runtime/shim.js"));

        VerifiedManifest::read_and_verify(&manifest_path, &dir)
            .expect("verify manifest with minified shim");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mangled_inline_prelude_and_esm_helpers_execute_in_node() {
        let dir = temp_dir("mangled-exec");
        let direct = set(&[
            "alloc",
            "dealloc",
            "bstr_in",
            "bstr_out",
            "bstr_bytes",
            "box",
        ]);
        let inline = emit_minimal_shim_with_minify(&direct, RuntimeFormat::InlinePrelude, true)
            .expect("emit minified inline prelude");
        assert!(
            !inline.contains("$rt_alloc"),
            "expected InlinePrelude internal $rt_* bindings to be mangled: {inline}"
        );
        assert!(
            inline.contains("const __rt={"),
            "expected InlinePrelude __rt binding object: {inline}"
        );

        let check_inline = format!(
            "{inline}\n\
             const bs = __rt.bstr_in('héllo mires 🌍');\n\
             const roundtrip = __rt.bstr_out(bs);\n\
             if (roundtrip !== 'héllo mires 🌍') throw new Error('bstr roundtrip failed: ' + roundtrip);\n\
             const bytes = __rt.bstr_bytes(bs);\n\
             if (bytes.$l !== 17) throw new Error('bstr_bytes len failed: ' + bytes.$l);\n\
             const ptr = __rt.alloc(16, 4);\n\
             __rt.dealloc(ptr, 16, 4);\n\
             const obj = {{ x: 42 }};\n\
             const b = __rt.box(obj);\n\
             if (b.$b[b.$o] !== obj) throw new Error('box failed');\n"
        );
        let inline_path = dir.join("inline.mjs");
        fs::write(&inline_path, check_inline).expect("write inline.mjs");

        let status = std::process::Command::new("node")
            .arg(&inline_path)
            .status()
            .expect("spawn node for inline prelude check");
        assert!(status.success(), "mangled inline prelude failed in node");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nv_box_track_slot_without_box_keeps_boxes_sound_in_node() {
        let dir = temp_dir("nv-boxes-sound");
        let direct = set(&["nv_box_track_slot", "_put_tracked"]);
        for minify in [false, true] {
            let shim = emit_minimal_shim_with_minify(&direct, RuntimeFormat::EsmModule, minify)
                .expect("emit nv_box_track_slot shim");
            assert!(
                !shim.contains("const $rt__boxes = null;"),
                "nv_box_track_slot must not elide _boxes to null (minify={minify})"
            );
            let shim_path = dir.join(format!("shim_{minify}.mjs"));
            fs::write(&shim_path, &shim).expect("write shim");
            let check_path = dir.join(format!("check_{minify}.mjs"));
            fs::write(
                &check_path,
                format!(
                    "import * as __rt from {url:?};\n\
                     const buf = [null];\n\
                     const obj = {{ v: 7 }};\n\
                     __rt.nv_box_track_slot(buf, 0, obj);\n\
                     if (buf[0] !== obj) throw new Error('slot write failed');\n\
                     __rt._put_tracked(buf, 0, {{ v: 9 }});\n\
                     if (buf[0].v !== 9) throw new Error('_put_tracked failed');\n",
                    url = format!("file://{}", shim_path.display()),
                ),
            )
            .expect("write check");
            let status = std::process::Command::new("node")
                .arg(&check_path)
                .status()
                .expect("spawn node");
            assert!(
                status.success(),
                "nv_box_track_slot failed in node (minify={minify})"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn minified_minimal_shim_prunes_dead_feature_branches_and_unreachable_tables() {
        let dir = temp_dir("prune-dead-features");
        let direct = set(&["ptr_eq", "copy", "unwindow"]);
        let unmin = emit_minimal_shim_from(
            runtime_shim::shim(),
            &direct,
            RuntimeFormat::EsmModule,
            false,
        )
        .expect("emit unminified shim");
        let emitted = emit_minimal_shim_from(
            runtime_shim::shim(),
            &direct,
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("emit pruned minimal shim");

        // Dead feature tables whose writers are absent must be pruned from exports.
        for dead in [
            "_chunk_view_of",
            "_field_view_of",
            "_fm_of",
            "_live_addrs",
            "_offset0_of",
            "_pod_elem_view_of",
            "_pod_unbyte_of",
            "_pod_unelem_of",
            "_pod_view_of",
            "_sign_view_of",
            "_split_of",
            "_split_init",
            "_unbyte_elem_of",
            "_unelem_elem_of",
            "_blocks",
        ] {
            assert!(
                !emitted.names.iter().any(|n| n == dead),
                "expected dead feature helper `{dead}` to be pruned from minified shim exports: {:?}",
                emitted.names
            );
        }
        assert!(
            emitted.source.len() < unmin.source.len() / 2,
            "expected pruned+minified shim to shrink by >50%: unmin={} min={}",
            unmin.source.len(),
            emitted.source.len()
        );

        // Verify the pruned shim parses and executes ptr_eq / copy / unwindow cleanly in Node.
        let shim_path = dir.join("pruned.mjs");
        fs::write(&shim_path, &emitted.source).expect("write pruned.mjs");
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "import * as __rt from {url:?};\n\
                 const arr = [1, 2, 3, 4];\n\
                 const p0 = {{ $b: arr, $o: 0 }};\n\
                 const p2 = {{ $b: arr, $o: 2 }};\n\
                 if (!__rt.ptr_eq(p0, {{ $b: arr, $o: 0 }})) throw new Error('ptr_eq eq failed');\n\
                 if (__rt.ptr_eq(p0, p2)) throw new Error('ptr_eq neq failed');\n\
                 __rt.copy(p2, p0, 2);\n\
                 if (arr[2] !== 1 || arr[3] !== 2) throw new Error('copy failed: ' + arr);\n",
                url = format!("file://{}", shim_path.display()),
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "pruned minimal shim failed in node");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pruned_inline_prelude_preserves_lexical_helper_owners_like_arm_str_memo() {
        let dir = temp_dir("pruned_lexical_owner");
        let direct = set(&["str_bytes", "bytes_str", "ptr_eq"]);
        let emitted = emit_minimal_shim_from(
            runtime_shim::shim(),
            &direct,
            RuntimeFormat::InlinePrelude,
            true,
        )
        .expect("emit pruned inline prelude");
        assert!(
            emitted.names.iter().any(|n| n == "_str_memo_clear"),
            "pruning must retain `_str_memo_clear` (owner of `_arm_str_memo`): {:?}",
            emitted.names
        );
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "{}\n\
                 const rec = __rt.str_bytes('hello world');\n\
                 if (rec.$l !== 11) throw new Error('bad len: ' + rec.$l);\n\
                 const back = __rt.bytes_str(rec.$b, 0, rec.$l);\n\
                 if (back !== 'hello world') throw new Error('bad roundtrip: ' + back);\n",
                emitted.source,
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "pruned inline prelude failed in node");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v6_track_1a_addr_diff_bstr_bytes_const_and_bsub_prop_pruning() {
        let dir = temp_dir("v6_track_1a");
        // 1. Minified `bstr_sub` without `bstr_bytes` must prune `_bsub_prop`.
        let sub_only = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["bstr_sub", "bstr_sub_from"]),
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("emit minified bstr_sub shim");
        assert!(
            !sub_only.names.iter().any(|n| n == "_bsub_prop"),
            "expected `_bsub_prop` to be pruned when `bstr_bytes` is absent: {:?}",
            sub_only.names
        );

        // 2. `addr_diff` and `bstr_bytes_const` minify and execute cleanly in Node.
        let emitted = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["addr_diff", "bstr_bytes_const", "detach_str_memo"]),
            RuntimeFormat::InlinePrelude,
            true,
        )
        .expect("emit minified v6 helpers");
        assert!(
            !emitted.names.iter().any(|n| n == "_bstr_memo"),
            "`bstr_bytes_const` must not pull `_bstr_memo`: {:?}",
            emitted.names
        );
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "{}\n\
                 const buf = new Uint8Array(16);\n\
                 if (__rt.addr_diff({{ $b: buf, $o: 12 }}, {{ $b: buf, $o: 3 }}) !== 9) throw new Error('addr_diff failed');\n\
                 const arr = [{{}}, {{}}, {{}}, {{}}, {{}}];\n\
                 if (__rt.addr_diff({{ $b: arr, $o: 4 }}, {{ $b: arr, $o: 1 }}, 12) !== 36) throw new Error('addr_diff es failed');\n\
                 const c = __rt.bstr_bytes_const('hello');\n\
                 if (c.$l !== 5 || c.$b[0] !== 104) throw new Error('bstr_bytes_const failed');\n\
                 const det = __rt.detach_str_memo(c);\n\
                 if (det.$b === c.$b) throw new Error('detach_str_memo failed');\n",
                emitted.source,
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(
            status.success(),
            "v6 track 1a inline prelude failed in node"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v6_track_2c_tail_ref_elision_and_typed_blk_helpers_execute_in_node() {
        let dir = temp_dir("v6_track_2c");

        // 1. `tail_ref` without any `_boxes` readers elides `_boxes.set` and `_boxes`.
        let tail_only = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["tail_ref", "tail_slice"]),
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("emit tail_ref without _boxes readers");
        assert!(
            !tail_only.names.iter().any(|n| n == "_boxes"),
            "expected `_boxes` to be pruned for tail_ref without readers: {:?}",
            tail_only.names
        );
        assert!(
            !tail_only.source.contains(".set("),
            "expected specialized tail_ref to omit WeakMap.set:\n{}",
            tail_only.source
        );

        // 2. `tail_ref` WITH a `_boxes` reader (`ptr_eq` or `retype_rc`) keeps `_boxes` alive.
        let tail_with_rc = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["retype_rc", "tail_ref", "tail_slice"]),
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("emit tail_ref with retype_rc");
        assert!(
            tail_with_rc.names.iter().any(|n| n == "_boxes"),
            "expected `_boxes` to stay live when retype_rc is present"
        );
        assert!(
            !tail_with_rc.source.contains("const $rt__boxes = null;"),
            "expected `_boxes` not to be nulled when retype_rc is present"
        );

        // 3. `t_box_new_blk` / `t_alloc_ta_blk` / `t_alloc_arr_blk` keep `_blocks` alive
        //    while allowing `_boxes` to elide, and `dealloc` prunes unused `_scalar_view_of`.
        let blk_untracked = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&[
                "t_box_new_blk",
                "t_alloc_ta_blk",
                "t_alloc_arr_blk",
                "t_realloc_ta_checked",
                "t_dealloc_maybe",
                "dealloc",
            ]),
            RuntimeFormat::InlinePrelude,
            true,
        )
        .expect("emit untracked t_*_blk helpers");
        assert!(
            blk_untracked.names.iter().any(|n| n == "_blocks"),
            "t_*_blk helpers must keep `_blocks` alive"
        );
        assert!(
            !blk_untracked.source.contains("const $rt__blocks = null;"),
            "t_*_blk helpers must not null `_blocks`"
        );
        assert!(
            !blk_untracked.names.iter().any(|n| n == "_boxes"),
            "untracked t_*_blk helpers must not retain `_boxes`: {:?}",
            blk_untracked.names
        );
        assert!(
            !blk_untracked.names.iter().any(|n| n == "_scalar_view_of"),
            "dealloc/t_dealloc_maybe without `_scalar_view` must prune `_scalar_view_of`: {:?}",
            blk_untracked.names
        );

        // 4. `t_box_new_blk_tracked` keeps BOTH `_blocks` and `_boxes` alive and runs in Node.
        let blk_tracked = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&[
                "t_box_new_blk",
                "t_box_new_blk_tracked",
                "t_alloc_ta_blk",
                "t_alloc_arr_blk",
                "t_realloc_ta_checked",
                "t_dealloc_maybe",
                "dealloc",
                "ptr_eq",
            ]),
            RuntimeFormat::InlinePrelude,
            true,
        )
        .expect("emit tracked t_*_blk helpers");
        assert!(
            blk_tracked.names.iter().any(|n| n == "_boxes"),
            "t_box_new_blk_tracked must retain `_boxes`"
        );
        assert!(
            !blk_tracked.source.contains("const $rt__boxes = null;"),
            "t_box_new_blk_tracked must not null `_boxes`"
        );
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "{}\n\
                 const b1 = __rt.t_box_new_blk(42, 4, 'u32');\n\
                 if (b1.$b[0] !== 42) throw new Error('t_box_new_blk value');\n\
                 __rt.t_dealloc_maybe(b1);\n\
                 const obj = {{ a: 7 }};\n\
                 const b2 = __rt.t_box_new_blk_tracked(obj, 8);\n\
                 if (!__rt.ptr_eq(b2, obj)) throw new Error('t_box_new_blk_tracked ptr_eq');\n\
                 __rt.dealloc(b2, 8, 8);\n\
                 const ta = __rt.t_alloc_ta_blk(4, 4, 'u32');\n\
                 ta.$b[0] = 99;\n\
                 const grown = __rt.t_realloc_ta_checked(ta, 4, 8, 4);\n\
                 if (grown.$b[0] !== 99 || grown.$b.length !== 8) throw new Error('t_realloc_ta_checked');\n\
                 __rt.dealloc(grown, 32, 4);\n\
                 const arr = __rt.t_alloc_arr_blk(2, 1, 1, undefined, true);\n\
                 __rt.t_dealloc_maybe(arr);\n",
                blk_tracked.source,
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(
            status.success(),
            "v6 track 2c inline prelude failed in node"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_shim_emits_function_var_const_without_let_rt_bindings() {
        // Reassigned bindings (`_bv`, `_addrNext`, `_live_addrs`, `_bsub_prop`) become `var`,
        // constant tables/values (`_boxes`, `_typed_array`) become `const`, and non-reassigned
        // arrows (`bstr_bytes_const`, `sfp`, `is_abort`, `_put`) become hoisted `function`s.
        let out = emit_minimal_shim(
            &set(&[
                "box",
                "_bv_enable",
                "resolve_addr",
                "bstr_bytes",
                "bstr_bytes_const",
                "sfp",
                "is_abort",
                "_put",
                "host_future_async",
                "_typed_array",
            ]),
            RuntimeFormat::EsmModule,
        )
        .expect("emit esm");

        assert!(
            !out.contains("let $rt_"),
            "no emitted `$rt_*` member should remain a TDZ `let` binding:\n{out}"
        );
        assert!(out.contains("var $rt__bv = null;"), "{out}");
        assert!(out.contains("var $rt__addrNext = 4096;"), "{out}");
        assert!(out.contains("var $rt__live_addrs = null;"), "{out}");
        assert!(out.contains("var $rt__bsub_prop = null;"), "{out}");
        assert!(out.contains("const $rt__boxes = (() => {"), "{out}");
        assert!(out.contains("const $rt__typed_array ="), "{out}");
        assert!(out.contains("const $rt_host_future_async = async"), "{out}");
        assert!(out.contains("function $rt_bstr_bytes_const(s) {"), "{out}");
        assert!(
            out.contains("function $rt_sfp(p, len) { return p &&"),
            "{out}"
        );
        assert!(
            out.contains("function $rt_is_abort(error) { return $rt__abort_errors().has(error); }"),
            "{out}"
        );
        assert!(
            out.contains("function $rt__put(buf, off, value, heap) {"),
            "{out}"
        );
    }

    #[test]
    fn try_arrow_to_function_and_reassignment_edge_cases() {
        // Single-ident param (block + expr), default/nested-arrow params, destructuring, multiline
        // expression body (no `return\n` ASI bug), and trailing statements.
        assert_eq!(
            try_arrow_to_function("id", " x => x + 1;").as_deref(),
            Some("function $rt_id(x) { return x + 1; }")
        );
        assert_eq!(
            try_arrow_to_function("blk", " x => { return x * 2; };\nconst _h = 1;").as_deref(),
            Some("function $rt_blk(x) { return x * 2; }\nconst _h = 1;")
        );
        assert_eq!(
            try_arrow_to_function("nest", " (a = (b) => b + 1, { c }) =>\n  (d) => a(c) + d;")
                .as_deref(),
            Some("function $rt_nest(a = (b) => b + 1, { c }) { return (d) => a(c) + d; }")
        );
        assert_eq!(
            try_arrow_to_function("cmt", " (/* => */ x) => /* } */ ({ a: x });").as_deref(),
            Some("function $rt_cmt(/* => */ x) { return ({ a: x }); }")
        );
        // Reject IIFE, async arrow, and lexical `this`/`arguments`/`super`/`new.target`.
        assert!(try_arrow_to_function("iife", " ((x) => x)(1);").is_none());
        assert!(try_arrow_to_function("asfn", " async (x) => x;").is_none());
        assert!(try_arrow_to_function("uses_this", " (x) => this.y + x;").is_none());
        assert!(try_arrow_to_function("uses_args", " () => arguments.length;").is_none());
        assert!(try_arrow_to_function("uses_super", " () => super.foo();").is_none());
        assert!(try_arrow_to_function("uses_nt", " () => new.target;").is_none());
        // `this` in string/comment/property access is safe.
        assert!(try_arrow_to_function("str_this", " (o) => o.this + \"arguments\";").is_some());

        // Reassignment detection distinguishes assignments/updates from comparisons/properties.
        let mut reassigned = HashSet::new();
        collect_reassigned_rt_bindings(
            r#"
            const $rt_init = 0;
            if ($rt_eq == 1 || $rt_eq === 2 || $rt_neq != 3 || $rt_neq !== 4) {}
            const f = ($rt_arrow) => $rt_arrow;
            $rt_prop.x = 1;
            obj.$rt_not_me = 2;
            $rt_a = 1;
            $rt_b += 2;
            $rt_c++;
            --$rt_d;
            $rt_e ??= 3;
            "#,
            &mut reassigned,
        );
        for hit in ["a", "b", "c", "d", "e"] {
            assert!(reassigned.contains(hit), "expected `{hit}` reassigned");
        }
        for miss in ["init", "eq", "neq", "arrow", "prop", "not_me"] {
            assert!(!reassigned.contains(miss), "unexpected `{miss}` reassigned");
        }
    }

    #[test]
    fn emit_inline_direct_prelude_omits_rt_object_avoids_forbidden_and_runs_in_node() {
        let dir = temp_dir("inline-direct");
        let direct = set(&[
            "bstr_bytes_const",
            "bstr_in",
            "bstr_out",
            "alloc",
            "dealloc",
        ]);
        let forbidden: HashSet<String> = ["$_a", "$_b", "$_c", "_bconst_empty"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let prelude =
            emit_inline_direct_prelude(&direct, &forbidden).expect("emit direct inline prelude");

        assert!(
            !prelude.source.contains("const __rt="),
            "direct prelude must omit `const __rt = {{ ... }}`:\n{}",
            prelude.source
        );
        assert!(
            !prelude.source.contains("let $rt_"),
            "direct prelude must not leave unmangled `let $rt_`:\n{}",
            prelude.source
        );
        assert_eq!(prelude.member_idents.len(), direct.len());
        for (member, ident) in &prelude.member_idents {
            assert!(
                !forbidden.contains(ident),
                "direct ident for `{member}` collided with forbidden set: `{ident}`"
            );
            assert!(
                ident.starts_with("$_"),
                "expected mangled `$_*` ident for `{member}`, got `{ident}`"
            );
        }
        assert!(
            !prelude.source.contains("_bconst_empty"),
            "forbidden helper name `_bconst_empty` must be mangled away:\n{}",
            prelude.source
        );

        let bstr_in = &prelude.member_idents["bstr_in"];
        let bstr_out = &prelude.member_idents["bstr_out"];
        let bstr_bytes_const = &prelude.member_idents["bstr_bytes_const"];
        let alloc = &prelude.member_idents["alloc"];
        let dealloc = &prelude.member_idents["dealloc"];
        let check_path = dir.join("check_direct.mjs");
        fs::write(
            &check_path,
            format!(
                "{}\n\
                 const $_a = 'user_a', $_b = 'user_b', $_c = 'user_c', _bconst_empty = 99;\n\
                 const bs = {bstr_in}('hello direct 🚀');\n\
                 if ({bstr_out}(bs) !== 'hello direct 🚀') throw new Error('roundtrip');\n\
                 const c = {bstr_bytes_const}('abc');\n\
                 if (c.$l !== 3 || c.$b[0] !== 97) throw new Error('bstr_bytes_const');\n\
                 const p = {alloc}(16, 4);\n\
                 {dealloc}(p, 16, 4);\n\
                 if ($_a !== 'user_a' || _bconst_empty !== 99) throw new Error('collision');\n",
                prelude.source,
            ),
        )
        .expect("write check_direct.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "direct inline prelude failed in node");
        let _ = fs::remove_dir_all(&dir);
    }

    fn count_top_level_lets(source: &str) -> usize {
        let tokens = collect_mangle_tokens(source);
        tokens
            .iter()
            .filter(|tok| {
                tok.brace_depth == 0
                    && tok.enclosing_delim.is_none()
                    && tok.token.kind == TokenKind::Ident
                    && tok.token.text(source) == "let"
            })
            .count()
    }

    #[test]
    fn top_level_let_elimination_and_dead_capability_flag_folding() {
        let dir = temp_dir("zero-let-dead-flags");

        // 1. Zero top-level `let` declarations across full ESM, minimal ESM, InlinePrelude, and
        //    DirectInlinePrelude (both unminified and minified).
        let full_esm = emit_full_shim(true);
        let full_esm_min = emit_full_shim_from(runtime_shim::shim(), true, true).source;
        assert_eq!(
            count_top_level_lets(&full_esm),
            0,
            "unminified full ESM shim must have zero top-level `let` declarations"
        );
        assert_eq!(
            count_top_level_lets(&full_esm_min),
            0,
            "minified full ESM shim must have zero top-level `let` declarations"
        );
        let inline_min = emit_minimal_shim_with_minify(
            &set(&[
                "alloc",
                "dealloc",
                "bstr_bytes",
                "bstr_bytes_const",
                "nstr_ascii_lower",
            ]),
            RuntimeFormat::InlinePrelude,
            true,
        )
        .expect("emit minified inline prelude");
        assert_eq!(
            count_top_level_lets(&inline_min),
            0,
            "minified InlinePrelude must have zero top-level `let` declarations"
        );
        let direct_prelude = emit_inline_direct_prelude(
            &set(&[
                "alloc",
                "dealloc",
                "bstr_bytes",
                "bstr_bytes_const",
                "nstr_ascii_lower",
            ]),
            &HashSet::new(),
        )
        .expect("emit direct prelude");
        assert_eq!(
            count_top_level_lets(&direct_prelude.source),
            0,
            "DirectInlinePrelude must have zero top-level `let` declarations"
        );

        // 2. Dead `_has_boxed` without `box`: folded to `const` in unminified ESM and pruned along
        //    with `_boxed` in minified ESM.
        let copy_unmin =
            emit_minimal_shim(&set(&["copy"]), RuntimeFormat::EsmModule).expect("copy unmin");
        assert_eq!(count_top_level_lets(&copy_unmin), 0);
        assert!(
            copy_unmin.contains("const _has_boxed = false;"),
            "dead `_has_boxed` should become `const _has_boxed = false;`:\n{copy_unmin}"
        );
        assert!(
            !copy_unmin.contains("_has_boxed &&"),
            "dead `_has_boxed && _boxed.has(...)` guard should be folded away:\n{copy_unmin}"
        );

        let copy_min = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["copy"]),
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("copy min");
        assert!(
            !copy_min.names.iter().any(|n| n == "_boxed"),
            "minified `copy` without `box` should prune `_boxed`: {:?}",
            copy_min.names
        );

        // 3. Dead `_has_minted_addrs` without `_addr_mint`: `alloc`/`dealloc`/`realloc` prune
        //    `_addr_release`, `_addrHeap`, and `_addrGone` completely.
        let heap_only = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["alloc", "dealloc", "realloc"]),
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("heap only min");
        for dead in ["_addr_release", "_addrHeap", "_addrGone"] {
            assert!(
                !heap_only.names.iter().any(|n| n == dead),
                "minified alloc/dealloc/realloc without `_addr_mint` should prune `{dead}`: {:?}",
                heap_only.names
            );
        }

        // 4. Live `_has_minted_addrs` WITH `addr` stays sound and executes in Node.
        let heap_with_addr = emit_minimal_shim_from(
            runtime_shim::shim(),
            &set(&["alloc", "dealloc", "addr"]),
            RuntimeFormat::EsmModule,
            true,
        )
        .expect("heap with addr min");
        assert!(
            heap_with_addr.names.iter().any(|n| n == "_addr_release"),
            "live `_addr_mint` must keep `_addr_release`"
        );
        let shim_path = dir.join("heap_addr.mjs");
        fs::write(&shim_path, &heap_with_addr.source).expect("write heap_addr.mjs");
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "import * as __rt from {url:?};\n\
                 const p = __rt.alloc(16, 4);\n\
                 const a = __rt.addr(p, 1);\n\
                 if (a < 4096) throw new Error('expected minted addr >= 4096: ' + a);\n\
                 __rt.dealloc(p, 16, 4);\n",
                url = format!("file://{}", shim_path.display()),
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "live `_addr_mint` shim failed in node");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mangle_shim_function_locals_edge_cases_and_soundness() {
        let dir = temp_dir("local-mangle-edges");
        let src = r#"
const outerVal = 100;
function $rt_demo(target, offset, count) {
  let total = 0;
  for (let idx = 0; idx < count; idx++) total += target[offset + idx];
  try {
    if (total < 0) throw new Error("neg");
  } catch (err) {
    total = err.message.length;
  }
  const obj = {
    offset: offset,
    target,
    get(innerTarget, propName) {
      return innerTarget[propName];
    },
    get prop() {
      return total;
    },
  };
  return `${obj.get(obj, "offset")}:${obj.target.length}:${obj.prop}:target`;
}
function $rt_shadow_outer(arg = outerVal) {
  const outerVal = 5;
  return arg + outerVal;
}
function $rt_block_outer() {
  const before = outerVal;
  {
    const outerVal = 7;
    if (outerVal !== 7) return -1;
  }
  return before;
}
function $rt_labeled(limit) {
  let acc = 0;
  outerLoop: for (let step = 0; step < limit; step++) {
    if (step === 2) break outerLoop;
    acc += step;
  }
  return acc;
}
function $rt_destruct(rec) {
  const { alpha, beta: renamedBeta } = rec;
  let gamma = 0;
  ({ gamma = 3 } = rec);
  return alpha + renamedBeta + gamma;
}
function $rt_uses_args(firstParam) {
  return firstParam + arguments.length;
}
"#;
        let mangled = mangle_shim_function_locals(src);
        // Shorthand `target` is preserved, non-shorthand `offset`/`count`/`total`/`idx`/`err` are mangled.
        assert!(mangled.contains("function $rt_demo(target,"), "{mangled}");
        assert!(mangled.contains("target,"), "{mangled}");
        assert!(mangled.contains("offset:"), "{mangled}");
        assert!(mangled.contains("get("), "{mangled}");
        assert!(mangled.contains("get prop()"), "{mangled}");
        assert!(mangled.contains(":target`"), "{mangled}");
        assert!(!mangled.contains("innerTarget"), "{mangled}");
        assert!(!mangled.contains("propName"), "{mangled}");
        // Outer captures, labels, destructuring, and `arguments` functions stay sound.
        assert!(
            mangled.contains("arg = outerVal") || mangled.contains("a = outerVal"),
            "{mangled}"
        );
        assert!(mangled.contains("const outerVal = 5"), "{mangled}");
        assert!(mangled.contains("const outerVal = 7"), "{mangled}");
        assert!(mangled.contains("outerLoop:"), "{mangled}");
        assert!(mangled.contains("break outerLoop"), "{mangled}");
        assert!(
            mangled.contains("{ alpha, beta: renamedBeta }"),
            "{mangled}"
        );
        assert!(mangled.contains("({ gamma = 3 } = "), "{mangled}");
        assert!(
            mangled.contains("function $rt_uses_args(firstParam)"),
            "{mangled}"
        );

        // Execute both original and mangled versions in Node and verify identical outputs.
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "function runOrig() {{\n{src}\nreturn [\n\
                 $rt_demo([10, 20, 30], 1, 2),\n\
                 $rt_shadow_outer(),\n\
                 $rt_block_outer(),\n\
                 $rt_labeled(5),\n\
                 $rt_destruct({{ alpha: 1, beta: 2 }}),\n\
                 $rt_uses_args(10, 99),\n\
                 ]; }}\n\
                 function runMangled() {{\n{mangled}\nreturn [\n\
                 $rt_demo([10, 20, 30], 1, 2),\n\
                 $rt_shadow_outer(),\n\
                 $rt_block_outer(),\n\
                 $rt_labeled(5),\n\
                 $rt_destruct({{ alpha: 1, beta: 2 }}),\n\
                 $rt_uses_args(10, 99),\n\
                 ]; }}\n\
                 const a = JSON.stringify(runOrig());\n\
                 const b = JSON.stringify(runMangled());\n\
                 if (a !== b) throw new Error('mismatch: ' + a + ' vs ' + b);\n",
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "local mangler edge cases failed in node");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mangle_shim_function_locals_shrinks_full_shim_and_executes_in_node() {
        let dir = temp_dir("local-mangle-full");
        let full_esm = emit_full_shim_from(runtime_shim::shim(), true, false);
        let top_only = minify_shim_js(
            &mangle_shim_top_level(&full_esm.source, MangleScope::Module, None, None).source,
        );
        let full_min = emit_full_shim_from(runtime_shim::shim(), true, true);
        assert!(
            full_min.source.len() * 100 < top_only.len() * 86,
            "expected local mangling to shrink minified top-mangled ESM shim by >14%: top_only={} with_locals={}",
            top_only.len(),
            full_min.source.len()
        );
        let min_path = dir.join("full_min.mjs");
        fs::write(&min_path, &full_min.source).expect("write full_min.mjs");
        let check_path = dir.join("check.mjs");
        fs::write(
            &check_path,
            format!(
                "import * as rt from {url:?};\n\
                 const p = rt.alloc(16, 4);\n\
                 const r = rt.retype(p, 4, 4, 'u32');\n\
                 r.$b[0] = 42; r.$b[1] = 7;\n\
                 rt.dealloc(r, 16, 4);\n\
                 const s = rt.bstr_in('Hello 🌍');\n\
                 if (rt.bstr_out(s) !== 'Hello 🌍') throw new Error('bstr');\n\
                 const lo = rt.nstr_ascii_lower('HeLLo\\xC3\\x80');\n\
                 if (lo.s !== 'hello\\xC3\\x80') throw new Error('nstr_ascii_lower');\n\
                 const hi = rt.nstr_ascii_upper('heLLo\\xC3\\xA0');\n\
                 if (hi.s !== 'HELLO\\xC3\\xA0') throw new Error('nstr_ascii_upper');\n\
                 const vals = new Int32Array([5, 1, 4, 2, 3]);\n\
                 rt.slice_sort_val(vals, 0, 5, null, (_il, a, b) => a.$b[a.$o] < b.$b[b.$o]);\n\
                 if (vals.join(',') !== '1,2,3,4,5') throw new Error('slice_sort_val');\n\
                 const inds = [{{ k: 3, i: 0 }}, {{ k: 1, i: 1 }}, {{ k: 3, i: 2 }}];\n\
                 rt.slice_sort_ind(inds, 0, 3, null, (_il, a, b) => a.k < b.k);\n\
                 if (inds[0].k !== 1 || inds[1].i !== 0 || inds[2].i !== 2) throw new Error('slice_sort_ind');\n\
                 const ss = ['delta', 'alpha', 'charlie', 'bravo'];\n\
                 rt.slice_sort_str(ss, 0, 4, false);\n\
                 if (ss.join(',') !== 'alpha,bravo,charlie,delta') throw new Error('slice_sort_str');\n\
                 const ns = [{{ s: 'b', cap: 1 }}, {{ s: 'a', cap: 2 }}, {{ s: 'b', cap: 3 }}];\n\
                 rt.slice_sort_str(ns, 0, 3, true);\n\
                 if (ns[0].s !== 'a' || ns[1].cap !== 1 || ns[2].cap !== 3) throw new Error('slice_sort_str nstr');\n",
                url = format!("file://{}", min_path.display()),
            ),
        )
        .expect("write check.mjs");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(
            status.success(),
            "full minified+locally-mangled ESM shim failed runtime checks in node"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_elided_branches_chained_else_if_and_non_boolean_and() {
        let mut flags = BTreeSet::new();
        flags.insert("_has_a".to_owned());
        flags.insert("_has_b".to_owned());
        let elided = BTreeSet::new();

        // Consecutive dead `else if` links must not leave a dangling `else`.
        let chained = "function f(x) { if (x) { return 1; } else if (_has_a) { return 2; } else if (_has_b) { return 3; } return 4; }";
        let pruned = prune_elided_branches(chained, &elided, &flags);
        assert!(
            !pruned.contains("else"),
            "dangling else left behind: {pruned}"
        );
        assert!(
            !pruned.contains("_has_a") && !pruned.contains("_has_b"),
            "{pruned}"
        );

        // Value-position `x && _has_a` must NOT fold to `false` when `x` may be non-boolean falsy,
        // while `_has_a && x` and `x !== null && _has_a` DO fold safely.
        let val_pos = "function g(x) { const a = (x && _has_a) ?? 42; const b = (_has_a && x) || 7; const c = (x !== null && _has_a) || 9; if (x && _has_b) { return 99; } return x && _has_a; }";
        let pruned_val = prune_elided_branches(val_pos, &elided, &flags);
        assert!(
            pruned_val.contains("(x && _has_a) ?? 42"),
            "unsound fold in ??: {pruned_val}"
        );
        assert!(
            pruned_val.contains("return x && _has_a;"),
            "unsound fold in return: {pruned_val}"
        );
        assert!(
            pruned_val.contains("const b = false || 7;"),
            "missed boolean fold: {pruned_val}"
        );
        assert!(
            pruned_val.contains("const c = false || 9;"),
            "missed cmp&&flag fold: {pruned_val}"
        );
        assert!(
            !pruned_val.contains("_has_b"),
            "if-condition should still prune: {pruned_val}"
        );

        // `foo(x)\n{ ... }` call before standalone block & nested destructuring defaults.
        let tricky = "\
function $rt_tricky(helperFn, items) {\n\
  let acc = 0;\n\
  helperFn(1)\n\
  { acc += 2; }\n\
  const [{ alpha = 10 }] = items;\n\
  for (const { beta = 20 } of items) { acc += beta; }\n\
  return acc + alpha;\n\
}\n";
        let mangled = mangle_shim_function_locals(tricky);
        assert!(
            mangled.contains("alpha = 10"),
            "mangled destructuring default: {mangled}"
        );
        assert!(
            mangled.contains("beta = 20"),
            "mangled for-of destructuring default: {mangled}"
        );
        // `helperFn` must be mangled consistently at both param and call site.
        assert!(
            !mangled.contains("helperFn"),
            "call before block left helperFn unmangled: {mangled}"
        );
    }

    #[test]
    fn elidable_tables_and_specializations_match_runtime_shim() {
        let shim = runtime_shim::shim();
        let mut seen_tables = BTreeSet::new();

        for table in ELIDABLE_TABLES {
            assert!(
                seen_tables.insert(table.table_member),
                "duplicate table_member `{}` in ELIDABLE_TABLES",
                table.table_member
            );
            let stmt = shim.members.get(table.table_member).unwrap_or_else(|| {
                panic!(
                    "ELIDABLE_TABLES table_member `{}` is missing from runtime/shim.js",
                    table.table_member
                )
            });
            assert!(
                !table.kept_by.is_empty(),
                "ELIDABLE_TABLES `{}` must list at least one kept_by trigger",
                table.table_member
            );
            for &trigger in table.kept_by {
                assert!(
                    shim.members.contains_key(trigger),
                    "ELIDABLE_TABLES `{}` kept_by trigger `{trigger}` is missing from runtime/shim.js",
                    table.table_member
                );
            }
            if !table.replace_with_null {
                let expected_null_decl = format!("globalThis.__rt.{} = null;", table.table_member);
                assert_eq!(
                    stmt.trim(),
                    expected_null_decl,
                    "ELIDABLE_TABLES `{}` has replace_with_null=false, so runtime/shim.js must initialize it to `null`",
                    table.table_member
                );
            }
        }

        // `_blocks` must precede any `BlocksAndAnyPresent` rule (such as `_split_of`).
        let blocks_pos = ELIDABLE_TABLES
            .iter()
            .position(|t| t.table_member == "_blocks")
            .expect("_blocks in ELIDABLE_TABLES");
        for (idx, table) in ELIDABLE_TABLES.iter().enumerate() {
            if table.rule == TableKeepRule::BlocksAndAnyPresent {
                assert!(
                    idx > blocks_pos,
                    "`{}` uses BlocksAndAnyPresent and must appear after `_blocks` in ELIDABLE_TABLES",
                    table.table_member
                );
            }
        }

        for &reader in TAIL_REF_BOXES_READERS {
            assert!(
                shim.members.contains_key(reader),
                "TAIL_REF_BOXES_READERS member `{reader}` is missing from runtime/shim.js"
            );
        }

        for spec in ELIDED_SPECIALIZATIONS {
            assert!(
                shim.members.contains_key(spec.member),
                "ELIDED_SPECIALIZATIONS member `{}` is missing from runtime/shim.js",
                spec.member
            );
        }
    }

    #[test]
    fn strip_put_boxes_block_matches_real_put_in_runtime_shim() {
        let put_stmt = runtime_shim::shim()
            .members
            .get("_put")
            .expect("_put must exist in runtime/shim.js");
        let span = find_put_boxes_block(put_stmt)
            .expect("strip_put_boxes_block must match the _boxes block in runtime/shim.js::_put");
        assert!(span.1 > span.0);
        let stripped = strip_put_boxes_block(put_stmt);
        assert!(
            stripped.len() < put_stmt.len(),
            "strip_put_boxes_block must strictly shrink `_put`"
        );
        assert!(
            !stripped.contains("_boxes.set(") && !stripped.contains("_boxes.has("),
            "stripped `_put` must not retain `_boxes` registration:\n{stripped}"
        );
        assert!(
            stripped.contains("globalThis.__rt._put ="),
            "stripped `_put` must preserve its declaration header:\n{stripped}"
        );
    }

    #[test]
    fn runtime_emit_error_and_shim_mode_conversions() {
        assert_eq!(ShimMode::from(RuntimeFormat::Script), ShimMode::Script);
        assert_eq!(
            ShimMode::from(RuntimeFormat::EsmModule),
            ShimMode::Lexical(LexicalFormat::EsmModule)
        );
        assert_eq!(
            ShimMode::from(RuntimeFormat::InlinePrelude),
            ShimMode::Lexical(LexicalFormat::InlineNamespace)
        );

        let err = try_emit_minimal_shim(
            &set(&["no_such_helper", "js_log_i32"]),
            RuntimeFormat::EsmModule,
            false,
        )
        .expect_err("must fail with typed MissingMembers error");
        match &err {
            RuntimeEmitError::MissingMembers(missing) => {
                assert_eq!(missing, &vec!["no_such_helper".to_owned()]);
            }
            other => panic!("expected MissingMembers, got {other:?}"),
        }
        assert!(err.to_string().contains("no_such_helper"));
    }
}
