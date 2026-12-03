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
use std::fs;
use std::path::{Component, Path, PathBuf};

use rcgjs_object::artifact::{Artifact, ArtifactKind, ArtifactManifest};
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
    emit_minimal_shim_from(runtime_shim::shim(), direct, format, minify)
        .map(|emitted| emitted.source)
}

/// Emits a minified inline prelude with direct lexical runtime bindings (omitting
/// `const __rt = { ... };`) and returns the mapping from each direct helper name to its final
/// collision-free identifier avoiding every name in `forbidden_idents`.
pub fn emit_inline_direct_prelude(
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
) -> Result<DirectInlinePrelude, String> {
    emit_inline_direct_prelude_from(runtime_shim::shim(), direct, forbidden_idents)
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
    let EmitRuntimeOptions {
        module,
        full,
        minify,
    } = options;
    let mut manifest = ArtifactManifest::read(manifest_path).map_err(|err| err.to_string())?;
    let manifest_dir = manifest_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    manifest
        .verify(manifest_dir)
        .map_err(|err| err.to_string())?;
    let directory = fs::canonicalize(manifest_dir).map_err(|err| err.to_string())?;

    let (output_identity, provider_name) =
        resolve_provider_output(&directory, out_path, &manifest)?;

    let mut resources = BTreeSet::new();
    for entry_name in manifest.entries.keys() {
        let reachable = manifest
            .reachable(entry_name)
            .map_err(|err| err.to_string())?;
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
        fs::create_dir_all(parent)
            .map_err(|err| format!("error creating `{}`: {err}", parent.display()))?;
    }
    fs::write(out_path, emitted.source.as_bytes())
        .map_err(|err| format!("error writing `{}`: {err}", out_path.display()))?;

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

    manifest
        .write(manifest_path)
        .map_err(|err| format!("error writing `{}`: {err}", manifest_path.display()))?;
    ArtifactManifest::read(manifest_path)
        .and_then(|reloaded| reloaded.verify(manifest_dir))
        .map_err(|err| format!("artifact verification after runtime emission failed: {err}"))?;
    Ok(())
}

fn resolve_provider_output(
    directory: &Path,
    out_path: &Path,
    manifest: &ArtifactManifest,
) -> Result<(PathBuf, String), String> {
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|err| format!("error creating `{}`: {err}", parent.display()))?;
    }
    let output_identity = if out_path.exists() {
        fs::canonicalize(out_path).map_err(|err| err.to_string())?
    } else {
        let out_parent = out_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = out_path
            .file_name()
            .ok_or_else(|| "runtime output must name a file".to_owned())?;
        fs::canonicalize(out_parent)
            .map_err(|err| err.to_string())?
            .join(file_name)
    };

    let rel = output_identity
        .strip_prefix(directory)
        .map_err(|_| "runtime output must be inside the artifact package".to_owned())?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                let text = part
                    .to_str()
                    .ok_or_else(|| "runtime output path must be valid UTF-8".to_owned())?;
                if text.is_empty() || text.contains('\\') {
                    return Err("runtime output must be inside the artifact package".to_owned());
                }
                parts.push(text);
            }
            _ => return Err("runtime output must be inside the artifact package".to_owned()),
        }
    }
    if parts.is_empty() {
        return Err("runtime output must be inside the artifact package".to_owned());
    }
    let provider_name = parts.join("/");

    if manifest
        .artifacts
        .get(&provider_name)
        .is_some_and(|existing| existing.kind != ArtifactKind::Runtime)
    {
        return Err("runtime output collides with a compiler artifact".to_owned());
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
) -> Result<(BTreeSet<String>, Vec<String>), String> {
    let mut direct = BTreeSet::new();
    let mut requirements = Vec::new();

    for name in resources {
        let Some(artifact) = manifest.artifacts.get(name) else {
            continue;
        };
        if artifact.kind != ArtifactKind::Program {
            continue;
        }
        let program_text = fs::read_to_string(directory.join(name))
            .map_err(|err| format!("{name}: error reading program artifact: {err}"))?;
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
            return Err(format!(
                "{name}: runtime members disagree with linker manifest"
            ));
        }
        let Some(runtime) = &artifact.runtime else {
            continue;
        };
        if runtime.source_sha256 != canonical_sha256 {
            return Err("canonical runtime source differs from compiler manifest".to_owned());
        }
        if module != runtime.module.is_some() {
            return Err(format!(
                "{name}: runtime module mode disagrees with manifest"
            ));
        }
        if module && !runtime.external.is_empty() {
            let ext: Vec<&str> = runtime.external.iter().map(String::as_str).collect();
            return Err(format!(
                "{name}: canonical runtime cannot supply external host members ({}); \
                 use an application provider with shim(false)",
                ext.join(", ")
            ));
        }
        if runtime
            .external
            .iter()
            .any(|member| index.members.contains_key(member))
        {
            return Err(format!(
                "{name}: canonical runtime helper declared as external"
            ));
        }
        if let Some(mod_spec) = &runtime.module {
            if !mod_spec.starts_with("./")
                || lexical_join(directory, Path::new(mod_spec)) != output_identity
            {
                return Err(format!(
                    "{name}: output does not supply declared runtime {mod_spec}"
                ));
            }
        }
        let closed = index.closure(&runtime.direct);
        let missing: Vec<&str> = closed
            .iter()
            .filter(|member| !index.members.contains_key(member.as_str()))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "the program reaches missing runtime members: {}",
                missing.join(", ")
            ));
        }
        if closed != runtime.closure {
            return Err(format!("{name}: runtime closure differs from manifest"));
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

#[derive(Clone, Copy, Eq, PartialEq)]
enum RenderKind {
    Script,
    EsmModule,
    InlineNamespace,
    InlineDirect,
}

fn resolve_minimal_subset(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    prune_dead_branches: bool,
) -> Result<(Vec<String>, BTreeSet<String>, BTreeMap<String, String>), String> {
    let mut needed = index.closure(direct);
    let missing: Vec<&str> = needed
        .iter()
        .filter(|name| !index.members.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "the program reaches missing runtime members: {}",
            missing.join(", ")
        ));
    }

    let mut pruned_stmts: BTreeMap<String, String> = BTreeMap::new();
    if prune_dead_branches {
        for _ in 0..4 {
            let flags = ShimElisionFlags::from_needed(&needed);
            pruned_stmts.clear();
            for name in &needed {
                let raw = prepare_member_stmt(index, name, &flags, true);
                pruned_stmts.insert(name.clone(), raw);
            }
            let reachable = reachable_after_pruning(index, direct, &pruned_stmts);
            if reachable.len() >= needed.len() {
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
) -> Result<EmittedShim, String> {
    if format == RuntimeFormat::InlinePrelude && direct.is_empty() {
        return Ok(EmittedShim {
            names: Vec::new(),
            source: String::new(),
        });
    }

    let prune_dead_branches = minify && format != RuntimeFormat::Script;
    let (names, needed, pruned_stmts) = resolve_minimal_subset(index, direct, prune_dead_branches)?;
    let kind = match format {
        RuntimeFormat::Script => RenderKind::Script,
        RuntimeFormat::EsmModule => RenderKind::EsmModule,
        RuntimeFormat::InlinePrelude => RenderKind::InlineNamespace,
    };
    let raw_source = render_shim(
        index,
        &names,
        &needed,
        direct,
        kind,
        if prune_dead_branches {
            Some(&pruned_stmts)
        } else {
            None
        },
    );
    let source = if minify {
        let mangled = match format {
            RuntimeFormat::EsmModule => mangle_shim_js(&raw_source, MangleScope::Module),
            RuntimeFormat::InlinePrelude => mangle_shim_js(&raw_source, MangleScope::InlinePrelude),
            RuntimeFormat::Script => raw_source,
        };
        minify_shim_js(&mangled)
    } else {
        raw_source
    };
    Ok(EmittedShim { names, source })
}

fn emit_inline_direct_prelude_from(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    forbidden_idents: &HashSet<String>,
) -> Result<DirectInlinePrelude, String> {
    if direct.is_empty() {
        return Ok(DirectInlinePrelude {
            source: String::new(),
            member_idents: BTreeMap::new(),
        });
    }

    let (names, needed, pruned_stmts) = resolve_minimal_subset(index, direct, true)?;
    let raw_source = render_shim(
        index,
        &names,
        &needed,
        direct,
        RenderKind::InlineDirect,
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
    let kind = if module {
        RenderKind::EsmModule
    } else {
        RenderKind::Script
    };
    let raw_source = render_shim(index, &names, &needed, &needed, kind, None);
    let source = if minify {
        let mangled = match kind {
            RenderKind::EsmModule => mangle_shim_js(&raw_source, MangleScope::Module),
            RenderKind::InlineNamespace | RenderKind::InlineDirect => {
                mangle_shim_js(&raw_source, MangleScope::InlinePrelude)
            }
            RenderKind::Script => raw_source,
        };
        minify_shim_js(&mangled)
    } else {
        raw_source
    };
    EmittedShim { names, source }
}

struct ShimElisionFlags {
    elide_rc: bool,
    elide_tail_ref_boxes: bool,
    elide_boxes: bool,
    elide_blocks: bool,
    null_flags: BTreeSet<&'static str>,
}

impl ShimElisionFlags {
    fn from_needed(needed: &BTreeSet<String>) -> Self {
        let has = |name: &str| needed.contains(name);
        let elide_rc = !has("retype_rc");
        let elide_tail_ref_boxes = elide_rc
            && !has("box")
            && !has("_addr_resolve")
            && !has("resolve_addr")
            && !has("ptr_eq")
            && !has("dyn_from_raw")
            && !has("erase_indirect")
            && !has("erase_array")
            && !has("_bv_enable")
            && !has("_extract_field_back")
            && !has("unproject_field")
            && !has("unproject_field_or");
        let elide_boxes = !has("box")
            && !has("erase_indirect")
            && !has("erase_array")
            && (!has("tail_ref") || elide_tail_ref_boxes)
            && !has("field_ptr")
            && !has("nv_box_track_slot")
            && !has("nv_box_track_arr")
            && !has("nv_zeroed_arr_fn_tracked")
            && !has("nv_zeroed_arr_fn_tracked_p")
            && !has("t_box_new_tracked")
            && !has("t_box_new_blk_tracked")
            && !has("t_alloc_arr")
            && !has("t_alloc_z")
            && !has("_put_tracked")
            && (!has("tail_slice") || elide_rc);
        let elide_blocks = !has("_register")
            && !has("t_box_new_blk")
            && !has("t_box_new_blk_tracked")
            && !has("t_alloc_ta_blk")
            && !has("t_alloc_arr_blk");

        let mut null_flags = BTreeSet::new();
        if elide_boxes {
            null_flags.insert("_boxes");
        }
        if !has("_bv_enable") {
            null_flags.insert("_bv");
        }
        if !has("_element_view") && !has("chunk_slice") {
            null_flags.insert("_element_view_of");
        }
        if !has("_flatten_view") {
            null_flags.insert("_flatten_view_of");
        }
        if !has("chunk_slice") {
            null_flags.insert("_chunk_view_of");
        }
        if !has("_field_view") {
            null_flags.insert("_field_view_of");
        }
        if !has("scale") {
            null_flags.insert("_fm_of");
        }
        if !has("_addr_mint") {
            null_flags.insert("_live_addrs");
        }
        if !has("note_prefix") {
            null_flags.insert("_offset0_of");
        }
        if !has("_pod_elem_view") {
            null_flags.insert("_pod_elem_view_of");
        }
        if !has("pod_unbyte_view") {
            null_flags.insert("_pod_unbyte_of");
            null_flags.insert("_unbyte_elem_of");
        }
        if !has("pod_unelem_view") {
            null_flags.insert("_pod_unelem_of");
            null_flags.insert("_unelem_elem_of");
        }
        if !has("pod_view")
            && !has("pod_stride_view")
            && !has("pod_byte_array_view")
            && !has("pod_elem_array_view")
        {
            null_flags.insert("_pod_view_of");
        }
        if !has("byte_sign") {
            null_flags.insert("_sign_view_of");
        }
        if !has("_scalar_view") {
            null_flags.insert("_scalar_view_of");
        }
        if elide_blocks || !has("_split_init") {
            null_flags.insert("_split_of");
        }
        if !has("bstr_bytes") {
            null_flags.insert("_bsub_prop");
        }

        Self {
            elide_rc,
            elide_tail_ref_boxes,
            elide_boxes,
            elide_blocks,
            null_flags,
        }
    }
}

fn prepare_member_stmt(
    index: &ShimIndex,
    name: &str,
    flags: &ShimElisionFlags,
    prune_branches: bool,
) -> String {
    match name {
        "_boxes" if flags.elide_boxes => "globalThis.__rt._boxes = null;".to_owned(),
        "_bv" if flags.null_flags.contains("_bv") => "globalThis.__rt._bv = null;".to_owned(),
        "_element_view_of" if flags.null_flags.contains("_element_view_of") => {
            "globalThis.__rt._element_view_of = null;".to_owned()
        }
        "_flatten_view_of" if flags.null_flags.contains("_flatten_view_of") => {
            "globalThis.__rt._flatten_view_of = null;".to_owned()
        }
        "tail_ref" if flags.elide_tail_ref_boxes => {
            "globalThis.__rt.tail_ref = (p) => { const slot = p.$p; if (slot === null || typeof slot !== \"object\") return { $p: slot, $m: p.$m }; let record = slot.$b[slot.$o]; if (record === undefined) { record = {}; slot.$b[slot.$o] = record; } return { $p: record, $m: p.$m }; };"
                .to_owned()
        }
        "tail_slice" if flags.elide_rc => {
            "globalThis.__rt.tail_slice = (record, key, len) => ({ $b: record !== null && typeof record === \"object\" ? record[key] : record, $o: 0, $l: len });"
                .to_owned()
        }
        "tail_slice_raw" if flags.elide_rc => {
            "globalThis.__rt.tail_slice_raw = (p, key) => { const s = p.$p, r = s !== null && typeof s === \"object\" ? s.$b[s.$o] : s; return { $b: r !== null && typeof r === \"object\" ? r[key] : r, $o: 0, $l: p.$m }; };"
                .to_owned()
        }
        "_blocks" if flags.elide_blocks => "globalThis.__rt._blocks = null;".to_owned(),
        "_blk_get" if flags.elide_blocks => "globalThis.__rt._blk_get = () => undefined;".to_owned(),
        _ => {
            let mut stmt = index.members[name].clone();
            if flags.elide_boxes && name == "_put" {
                stmt = strip_put_boxes_block(&stmt);
            }
            if prune_branches && !flags.null_flags.is_empty() {
                stmt = prune_elided_null_branches(&stmt, &flags.null_flags);
            }
            stmt
        }
    }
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

fn scan_non_trivia_tokens(source: &str) -> Vec<jslex::Token> {
    let mut tokens = Vec::with_capacity(source.len() / 6);
    jslex::for_each_non_trivia_token(source, |token, _| {
        tokens.push(token);
    });
    tokens
}

/// Prunes statically dead `if (<elided_flag> !== null)` branches and `<elided_flag> !== null ? a : b`
/// ternary expressions for runtime feature tables that are provably `null` in this build.
fn prune_elided_null_branches(stmt: &str, elided: &BTreeSet<&str>) -> String {
    let mut cur = stmt.to_owned();
    for _ in 0..8 {
        let tokens = scan_non_trivia_tokens(&cur);
        let edits = collect_null_branch_edits(&cur, &tokens, elided);
        if edits.is_empty() {
            break;
        }
        let mut next = String::with_capacity(cur.len());
        let mut pos = 0usize;
        for (start, end, replacement) in edits {
            next.push_str(&cur[pos..start]);
            next.push_str(&replacement);
            pos = end;
        }
        next.push_str(&cur[pos..]);
        cur = next;
    }
    cur
}

fn collect_null_branch_edits(
    source: &str,
    tokens: &[jslex::Token],
    elided: &BTreeSet<&str>,
) -> Vec<(usize, usize, String)> {
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].kind == TokenKind::Ident
            && tokens[i].text(source) == "if"
            && i + 1 < tokens.len()
            && tokens[i + 1].text(source) == "("
        {
            if let Some(close_paren) = find_matching_delim(source, tokens, i + 1, "(", ")") {
                let cond_slice = &tokens[i + 2..close_paren];
                if cond_is_provably_false(source, cond_slice, elided) {
                    if let Some(body_end) = find_if_then_end(source, tokens, close_paren + 1) {
                        let prev_is_else = i > 0
                            && tokens[i - 1].kind == TokenKind::Ident
                            && tokens[i - 1].text(source) == "else";
                        let next_is_else = body_end + 1 < tokens.len()
                            && tokens[body_end + 1].kind == TokenKind::Ident
                            && tokens[body_end + 1].text(source) == "else";

                        if next_is_else {
                            let rep = if prev_is_else { " " } else { "" };
                            edits.push((tokens[i].start, tokens[body_end + 1].end, rep.to_owned()));
                            i = body_end + 2;
                        } else if prev_is_else {
                            edits.push((tokens[i - 1].start, tokens[body_end].end, String::new()));
                            i = body_end + 1;
                        } else {
                            let needs_semi =
                                i > 0 && matches!(tokens[i - 1].text(source), ")" | "do" | ":");
                            let rep = if needs_semi { ";" } else { "" };
                            edits.push((tokens[i].start, tokens[body_end].end, rep.to_owned()));
                            i = body_end + 1;
                        }
                        continue;
                    }
                } else if is_elided_is_null_check(source, cond_slice, elided)
                    && i > 0
                    && matches!(tokens[i - 1].text(source), "{" | ";" | "}")
                {
                    // Always-true early return `if (globalThis.__rt.<FLAG> === null) return <expr>;`
                    // directly inside a `{ ... }` block makes trailing non-hoisted statements dead.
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
                                        edits.push((
                                            tokens[i].start,
                                            tokens[enclosing_close].start,
                                            ret_stmt,
                                        ));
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

        if i > 0
            && matches!(
                tokens[i - 1].text(source),
                "=" | "(" | "," | ":" | "?" | "return" | "=>"
            )
        {
            if let Some(q_idx) = find_top_level_question(source, tokens, i) {
                if cond_is_provably_false(source, &tokens[i..q_idx], elided) {
                    if let Some(colon_idx) = find_matching_ternary_colon(source, tokens, q_idx + 1)
                    {
                        edits.push((tokens[i].start, tokens[colon_idx].end, " ".to_owned()));
                        i = colon_idx + 1;
                        continue;
                    }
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
        if tok.kind != TokenKind::Punct {
            continue;
        }
        match tok.text(source) {
            "{" => brace_depth += 1,
            "}" => {
                if brace_depth == 0 {
                    return Some(idx);
                }
                brace_depth -= 1;
            }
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

fn is_elided_is_null_check(source: &str, conj: &[jslex::Token], elided: &BTreeSet<&str>) -> bool {
    let mut slice = conj;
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
    if slice.len() == 7
        && slice[0].text(source) == "globalThis"
        && slice[1].text(source) == "."
        && slice[2].text(source) == "__rt"
        && slice[3].text(source) == "."
        && slice[4].kind == TokenKind::Ident
        && slice[5].text(source) == "==="
        && slice[6].text(source) == "null"
    {
        return elided.contains(slice[4].text(source));
    }
    if slice.len() == 5
        && slice[0].text(source) == "__rt"
        && slice[1].text(source) == "."
        && slice[2].kind == TokenKind::Ident
        && slice[3].text(source) == "==="
        && slice[4].text(source) == "null"
    {
        return elided.contains(slice[2].text(source));
    }
    false
}

fn find_matching_delim(
    source: &str,
    tokens: &[jslex::Token],
    open_idx: usize,
    open: &str,
    close: &str,
) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(open_idx) {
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
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if paren == 0 && bracket == 0 && brace == 0 {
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
        if tok.kind == TokenKind::Punct {
            match text {
                "(" => paren += 1,
                ")" => paren = paren.saturating_sub(1),
                "[" => bracket += 1,
                "]" => bracket = bracket.saturating_sub(1),
                "{" => brace += 1,
                "}" => brace = brace.saturating_sub(1),
                _ => {}
            }
        }
    }
    None
}

fn find_top_level_question(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        if tok.kind != TokenKind::Punct {
            continue;
        }
        let text = tok.text(source);
        if paren == 0 && bracket == 0 && brace == 0 {
            if text == "?" {
                return Some(idx);
            }
            if matches!(text, ";" | "," | ")" | "]" | "}" | ":" | "=" | "=>") {
                return None;
            }
        }
        match text {
            "(" => paren += 1,
            ")" => paren = paren.saturating_sub(1),
            "[" => bracket += 1,
            "]" => bracket = bracket.saturating_sub(1),
            "{" => brace += 1,
            "}" => brace = brace.saturating_sub(1),
            _ => {}
        }
    }
    None
}

fn find_matching_ternary_colon(
    source: &str,
    tokens: &[jslex::Token],
    start: usize,
) -> Option<usize> {
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut ternary_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        if tok.kind != TokenKind::Punct {
            continue;
        }
        let text = tok.text(source);
        if paren == 0 && bracket == 0 && brace == 0 {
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
        match text {
            "(" => paren += 1,
            ")" => paren = paren.saturating_sub(1),
            "[" => bracket += 1,
            "]" => bracket = bracket.saturating_sub(1),
            "{" => brace += 1,
            "}" => brace = brace.saturating_sub(1),
            _ => {}
        }
    }
    None
}

fn cond_is_provably_false(source: &str, cond: &[jslex::Token], elided: &BTreeSet<&str>) -> bool {
    if cond.is_empty() {
        return false;
    }
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        if tok.kind != TokenKind::Punct {
            continue;
        }
        let text = tok.text(source);
        if paren == 0 && bracket == 0 && brace == 0 {
            if text == "||" || text == "??" {
                return false;
            }
            if text == "&&" {
                splits.push(idx);
            }
        }
        match text {
            "(" => paren += 1,
            ")" => paren = paren.saturating_sub(1),
            "[" => bracket += 1,
            "]" => bracket = bracket.saturating_sub(1),
            "{" => brace += 1,
            "}" => brace = brace.saturating_sub(1),
            _ => {}
        }
    }

    let mut start = 0usize;
    let mut end_indices = splits;
    end_indices.push(cond.len());
    for end in end_indices {
        let conj = &cond[start..end];
        start = end + 1;
        if is_elided_not_null_check(source, conj, elided) {
            return true;
        }
        if !conjunct_is_side_effect_free(source, conj) {
            return false;
        }
    }
    false
}

fn is_elided_not_null_check(source: &str, conj: &[jslex::Token], elided: &BTreeSet<&str>) -> bool {
    // Strip optional enclosing parentheses.
    let mut slice = conj;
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
    if slice.len() == 7
        && slice[0].text(source) == "globalThis"
        && slice[1].text(source) == "."
        && slice[2].text(source) == "__rt"
        && slice[3].text(source) == "."
        && slice[4].kind == TokenKind::Ident
        && slice[5].text(source) == "!=="
        && slice[6].text(source) == "null"
    {
        return elided.contains(slice[4].text(source));
    }
    if slice.len() == 5
        && slice[0].text(source) == "__rt"
        && slice[1].text(source) == "."
        && slice[2].kind == TokenKind::Ident
        && slice[3].text(source) == "!=="
        && slice[4].text(source) == "null"
    {
        return elided.contains(slice[2].text(source));
    }
    false
}

fn conjunct_is_side_effect_free(source: &str, conj: &[jslex::Token]) -> bool {
    if conj.is_empty() {
        return false;
    }
    for tok in conj {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct
            && matches!(
                text,
                "(" | "="
                    | "+="
                    | "-="
                    | "*="
                    | "/="
                    | "%="
                    | "**="
                    | "<<="
                    | ">>="
                    | ">>>="
                    | "&="
                    | "|="
                    | "^="
                    | "&&="
                    | "||="
                    | "??="
                    | "++"
                    | "--"
                    | "=>"
            )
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
    kind: RenderKind,
    pruned_stmts: Option<&BTreeMap<String, String>>,
) -> String {
    if kind == RenderKind::Script {
        let mut lines = Vec::with_capacity(names.len() + 3);
        lines
            .push("// The subset of runtime/shim.js this program reaches. Generated; do not edit.");
        lines.push("globalThis.__rt = globalThis.__rt || {};");
        for name in names {
            lines.push(index.members[name].as_str());
        }
        lines.push("");
        return lines.join("\n");
    }

    let flags = ShimElisionFlags::from_needed(needed);
    let mut prepared = Vec::with_capacity(names.len());
    for name in names {
        let entry = match name.as_str() {
            "_boxes" if flags.elide_boxes => {
                PreparedMember::Direct("const $rt__boxes = null;".to_owned())
            }
            "_bv" if flags.null_flags.contains("_bv") => {
                PreparedMember::Direct("const $rt__bv = null;".to_owned())
            }
            "_element_view_of" if flags.null_flags.contains("_element_view_of") => {
                PreparedMember::Direct("const $rt__element_view_of = null;".to_owned())
            }
            "_flatten_view_of" if flags.null_flags.contains("_flatten_view_of") => {
                PreparedMember::Direct("const $rt__flatten_view_of = null;".to_owned())
            }
            "tail_ref" if flags.elide_tail_ref_boxes => PreparedMember::Direct(
                "function $rt_tail_ref(p) { const slot = p.$p; if (slot === null || typeof slot !== \"object\") return { $p: slot, $m: p.$m }; let record = slot.$b[slot.$o]; if (record === undefined) { record = {}; slot.$b[slot.$o] = record; } return { $p: record, $m: p.$m }; }"
                    .to_owned(),
            ),
            "tail_slice" if flags.elide_rc => PreparedMember::Direct(
                "function $rt_tail_slice(record, key, len) { return { $b: record !== null && typeof record === \"object\" ? record[key] : record, $o: 0, $l: len }; }"
                    .to_owned(),
            ),
            "tail_slice_raw" if flags.elide_rc => PreparedMember::Direct(
                "function $rt_tail_slice_raw(p, key) { const s = p.$p, r = s !== null && typeof s === \"object\" ? s.$b[s.$o] : s; return { $b: r !== null && typeof r === \"object\" ? r[key] : r, $o: 0, $l: p.$m }; }"
                    .to_owned(),
            ),
            "_blocks" if flags.elide_blocks => {
                PreparedMember::Direct("const $rt__blocks = null;".to_owned())
            }
            "_blk_get" if flags.elide_blocks => {
                PreparedMember::Direct("function $rt__blk_get() { return undefined; }".to_owned())
            }
            _ => {
                let stmt = if let Some(map) = pruned_stmts {
                    map.get(name)
                        .cloned()
                        .unwrap_or_else(|| prepare_member_stmt(index, name, &flags, true))
                } else {
                    prepare_member_stmt(index, name, &flags, false)
                };
                if let Some((decl_name, rhs)) = split_leading_assignment(&stmt) {
                    PreparedMember::Assignment {
                        name: decl_name.to_owned(),
                        rhs: rewrite_rt_refs(rhs),
                    }
                } else {
                    PreparedMember::Verbatim(rewrite_rt_refs(&stmt))
                }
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
    let (body, has_err_helper) = dedup_err_prefix(&raw_body);

    let mut output = Vec::new();
    if kind == RenderKind::EsmModule {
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

    match kind {
        RenderKind::EsmModule => {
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
        RenderKind::InlineNamespace => {
            let bindings: Vec<String> = names
                .iter()
                .filter(|name| direct.contains(*name))
                .map(|name| format!("{name}: $rt_{name}"))
                .collect();
            output.push(format!("const __rt = {{ {} }};", bindings.join(", ")));
            output.push(String::new());
        }
        RenderKind::InlineDirect => {
            output.push(String::new());
        }
        RenderKind::Script => unreachable!(),
    }

    output.join("\n")
}

/// Splits a leading `globalThis.__rt.<ident>\s*=<rhs>` into `(<ident>, <rhs>)`.
fn split_leading_assignment(stmt: &str) -> Option<(&str, &str)> {
    let rest = stmt.strip_prefix("globalThis.__rt.")?;
    let id_len = ident_prefix_len(rest);
    if id_len == 0 {
        return None;
    }
    let name = &rest[..id_len];
    let after_name = &rest[id_len..];
    let trimmed = after_name.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let rhs = trimmed.strip_prefix('=')?;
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

    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut semi_idx = None;
    for (idx, tok) in tokens.iter().enumerate().skip(body_start) {
        match tok.kind {
            TokenKind::TemplateHead => brace += 1,
            TokenKind::TemplateTail => {
                if brace == 0 {
                    return None;
                }
                brace -= 1;
            }
            TokenKind::Punct => match tok.text(rhs) {
                "(" => paren += 1,
                ")" => {
                    if paren == 0 {
                        return None;
                    }
                    paren -= 1;
                }
                "[" => bracket += 1,
                "]" => {
                    if bracket == 0 {
                        return None;
                    }
                    bracket -= 1;
                }
                "{" => brace += 1,
                "}" => {
                    if brace == 0 {
                        return None;
                    }
                    brace -= 1;
                }
                ";" if paren == 0 && bracket == 0 && brace == 0 => {
                    semi_idx = Some(idx);
                    break;
                }
                "," if paren == 0 && bracket == 0 && brace == 0 => return None,
                _ => {}
            },
            TokenKind::Ident if paren == 0 && bracket == 0 && brace == 0 => {
                let prev_is_dot = idx > body_start
                    && tokens[idx - 1].kind == TokenKind::Punct
                    && matches!(tokens[idx - 1].text(rhs), "." | "?.");
                if !prev_is_dot
                    && matches!(
                        tok.text(rhs),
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
            _ => {}
        }
    }
    if paren != 0 || bracket != 0 || brace != 0 {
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

fn ident_prefix_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let Some(&first) = bytes.first() else {
        return 0;
    };
    if !(first.is_ascii_alphabetic() || first == b'_' || first == b'$') {
        return 0;
    }
    1 + bytes[1..]
        .iter()
        .take_while(|&&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
        .count()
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

    let mut ranked: Vec<(&str, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| {
        let score_a = a.1 * a.0.len().saturating_sub(1);
        let score_b = b.1 * b.0.len().saturating_sub(1);
        score_b.cmp(&score_a).then_with(|| a.0.cmp(b.0))
    });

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
        loop {
            let candidate = match self.scope {
                MangleScope::Module => encode_short_ident(self.next_index),
                MangleScope::InlinePrelude => format!("$_{}", encode_base62(self.next_index)),
            };
            self.next_index += 1;
            if !is_reserved_js_name(&candidate) && !self.forbidden.contains(candidate.as_str()) {
                return candidate;
            }
        }
    }
}

fn encode_short_ident(mut n: usize) -> String {
    const FIRST: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$";
    const REST: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";
    if n < FIRST.len() {
        return (FIRST[n] as char).to_string();
    }
    n -= FIRST.len();
    let mut out = String::new();
    let mut rem = n;
    let first_idx = rem % FIRST.len();
    rem /= FIRST.len();
    out.push(FIRST[first_idx] as char);
    loop {
        out.push(REST[rem % REST.len()] as char);
        rem /= REST.len();
        if rem == 0 {
            break;
        }
        rem -= 1;
    }
    out
}

fn encode_base62(mut n: usize) -> String {
    const DIGITS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut chars = Vec::new();
    loop {
        chars.push(DIGITS[n % DIGITS.len()] as char);
        n /= DIGITS.len();
        if n == 0 {
            break;
        }
    }
    chars.into_iter().rev().collect()
}

fn is_reserved_js_name(word: &str) -> bool {
    matches!(
        word,
        "as" | "async"
            | "await"
            | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "eval"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "from"
            | "function"
            | "get"
            | "if"
            | "implements"
            | "import"
            | "in"
            | "instanceof"
            | "interface"
            | "let"
            | "new"
            | "null"
            | "of"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "set"
            | "static"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "undefined"
            | "var"
            | "void"
            | "while"
            | "with"
            | "yield"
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
        match (token.kind, text) {
            (TokenKind::TemplateHead, _) => {
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
                brace_depth += 1;
                delim_stack.push(DelimKind::TemplateExpr);
            }
            (TokenKind::TemplateMiddle, _) => {
                tokens.push(MangleTok {
                    token,
                    brace_depth: brace_depth.saturating_sub(1),
                    enclosing_delim,
                });
            }
            (TokenKind::TemplateTail, _) => {
                brace_depth = brace_depth.saturating_sub(1);
                if delim_stack.last() == Some(&DelimKind::TemplateExpr) {
                    delim_stack.pop();
                }
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
            (TokenKind::Punct, "{") => {
                let is_export = tokens.last().is_some_and(|t| {
                    t.token.kind == TokenKind::Ident && t.token.text(source) == "export"
                });
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
                brace_depth += 1;
                delim_stack.push(if is_export {
                    DelimKind::ExportBrace
                } else {
                    DelimKind::Brace
                });
            }
            (TokenKind::Punct, "}") => {
                brace_depth = brace_depth.saturating_sub(1);
                if matches!(
                    delim_stack.last(),
                    Some(DelimKind::Brace | DelimKind::ExportBrace)
                ) {
                    delim_stack.pop();
                }
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
            (TokenKind::Punct, "(") => {
                delim_stack.push(DelimKind::Paren);
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
            (TokenKind::Punct, ")") => {
                if delim_stack.last() == Some(&DelimKind::Paren) {
                    delim_stack.pop();
                }
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
            (TokenKind::Punct, "[") => {
                delim_stack.push(DelimKind::Bracket);
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
            (TokenKind::Punct, "]") => {
                if delim_stack.last() == Some(&DelimKind::Bracket) {
                    delim_stack.pop();
                }
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
            _ => {
                tokens.push(MangleTok {
                    token,
                    brace_depth,
                    enclosing_delim,
                });
            }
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

    use rcgjs_object::artifact::{Entry, EntryRole, RuntimeRequirement, ARTIFACT_SCHEMA};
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

            let reloaded = ArtifactManifest::read(&manifest_path).expect("read updated manifest");
            reloaded.verify(&dir).expect("verify updated manifest");

            let prog = &reloaded.artifacts[program_name];
            let rt = prog.runtime.as_ref().expect("program runtime requirement");
            assert_eq!(rt.artifact.as_deref(), Some("shim.js"));
            if module {
                assert_eq!(
                    prog.imports.get("./shim.js").and_then(Option::as_deref),
                    Some("shim.js")
                );
            }
            let rt_artifact = &reloaded.artifacts["shim.js"];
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

        let reloaded = ArtifactManifest::read(&manifest_path).expect("read manifest");
        reloaded
            .verify(&dir)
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
        assert!(out.contains("const $rt__boxes = new WeakMap();"), "{out}");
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
}
